from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from pydantic import BaseModel, Field


class EvalLabel(BaseModel):
    bookmark_id: str
    grade: int = Field(ge=0, le=3)
    note: str | None = None


class EvalQuery(BaseModel):
    query_id: str
    query: str
    category: str = "general"
    notes: str | None = None
    labels: list[EvalLabel] = Field(default_factory=list)


class EvalDataset(BaseModel):
    schema_version: int = 1
    name: str = "bookmark-search-eval"
    description: str | None = None
    queries: list[EvalQuery] = Field(default_factory=list)


def load_eval_dataset(path: Path) -> EvalDataset:
    payload = json.loads(path.read_text(encoding="utf-8"))
    dataset = EvalDataset.model_validate(payload)
    _validate_dataset(dataset)
    return dataset


def write_eval_template(path: Path, force: bool = False) -> Path:
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "name": "bookmark-search-eval",
        "description": "Fill in real queries and graded relevance labels from your bookmark corpus.",
        "instructions": [
            "Use grade 3 for ideal matches, 2 for clearly relevant, 1 for somewhat relevant, and 0 for known distractors.",
            "Keep categories stable so per-category metrics stay meaningful.",
            "Prefer multiple graded labels per query instead of only one golden answer.",
        ],
        "example_query": {
            "query_id": "css-thinking-indicator",
            "query": "css doodle thinking indicator animation",
            "category": "visual",
            "notes": "Replace bookmark IDs with real IDs from your DB.",
            "labels": [
                {"bookmark_id": "TODO_BOOKMARK_ID_1", "grade": 3, "note": "Ideal hit."},
                {"bookmark_id": "TODO_BOOKMARK_ID_2", "grade": 2, "note": "Clearly relevant alternative."},
            ],
        },
        "queries": [],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def evaluate_ranked_ids(
    ranked_bookmark_ids: list[str],
    labels: list[EvalLabel],
    *,
    top_k: int,
) -> dict:
    labels_by_id = {label.bookmark_id: label.grade for label in labels}
    top_ids = ranked_bookmark_ids[:top_k]
    top_grades = [labels_by_id.get(bookmark_id, 0) for bookmark_id in top_ids]

    any_total = sum(1 for label in labels if label.grade >= 1)
    strong_total = sum(1 for label in labels if label.grade >= 2)
    ideal_total = sum(1 for label in labels if label.grade >= 3)

    any_retrieved = sum(1 for grade in top_grades if grade >= 1)
    strong_retrieved = sum(1 for grade in top_grades if grade >= 2)
    ideal_retrieved = sum(1 for grade in top_grades if grade >= 3)

    first_relevant_rank = _first_rank_with_grade(top_grades, minimum_grade=1)
    first_strong_rank = _first_rank_with_grade(top_grades, minimum_grade=2)
    first_ideal_rank = _first_rank_with_grade(top_grades, minimum_grade=3)

    dcg = _dcg(top_grades)
    ideal_grades = sorted((label.grade for label in labels if label.grade > 0), reverse=True)[:top_k]
    idcg = _dcg(ideal_grades)

    return {
        "top_k": top_k,
        "label_count": len(labels),
        "grade_counts": {
            "0": sum(1 for label in labels if label.grade == 0),
            "1": sum(1 for label in labels if label.grade == 1),
            "2": sum(1 for label in labels if label.grade == 2),
            "3": sum(1 for label in labels if label.grade == 3),
        },
        "hit_rate_at_k": 1.0 if any_retrieved > 0 else 0.0,
        "strong_hit_rate_at_k": 1.0 if strong_retrieved > 0 else 0.0,
        "ideal_hit_rate_at_k": 1.0 if ideal_retrieved > 0 else 0.0,
        "recall_at_k": _ratio(any_retrieved, any_total),
        "strong_recall_at_k": _ratio(strong_retrieved, strong_total),
        "ideal_recall_at_k": _ratio(ideal_retrieved, ideal_total),
        "mrr_at_k": 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank,
        "strong_mrr_at_k": 0.0 if first_strong_rank is None else 1.0 / first_strong_rank,
        "ndcg_at_k": 0.0 if idcg == 0.0 else dcg / idcg,
        "first_relevant_rank": first_relevant_rank,
        "first_strong_rank": first_strong_rank,
        "first_ideal_rank": first_ideal_rank,
        "top_hit_grade": top_grades[0] if top_grades else 0,
        "relevant_ids_at_k": [
            {"bookmark_id": bookmark_id, "grade": labels_by_id[bookmark_id]}
            for bookmark_id in top_ids
            if labels_by_id.get(bookmark_id, 0) > 0
        ],
    }


def aggregate_mode_metrics(query_results: list[dict]) -> dict:
    metrics = {
        "query_count": len(query_results),
        "hit_rate_at_k": _mean_metric(query_results, "hit_rate_at_k"),
        "strong_hit_rate_at_k": _mean_metric(query_results, "strong_hit_rate_at_k"),
        "ideal_hit_rate_at_k": _mean_metric(query_results, "ideal_hit_rate_at_k"),
        "recall_at_k": _mean_metric(query_results, "recall_at_k"),
        "strong_recall_at_k": _mean_metric(query_results, "strong_recall_at_k"),
        "ideal_recall_at_k": _mean_metric(query_results, "ideal_recall_at_k"),
        "mrr_at_k": _mean_metric(query_results, "mrr_at_k"),
        "strong_mrr_at_k": _mean_metric(query_results, "strong_mrr_at_k"),
        "ndcg_at_k": _mean_metric(query_results, "ndcg_at_k"),
        "avg_top_hit_grade": _mean_metric(query_results, "top_hit_grade"),
    }
    return metrics


def group_mode_metrics_by_category(query_results: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for result in query_results:
        grouped[result["category"]].append(result["metrics"])
    return {category: aggregate_mode_metrics(rows) for category, rows in sorted(grouped.items())}


def collect_failures(query_results: list[dict]) -> list[dict]:
    failures: list[dict] = []
    for result in query_results:
        metrics = result["metrics"]
        if metrics["first_strong_rank"] is not None and metrics["first_strong_rank"] <= 3:
            continue
        failures.append(
            {
                "query_id": result["query_id"],
                "query": result["query"],
                "category": result["category"],
                "first_relevant_rank": metrics["first_relevant_rank"],
                "first_strong_rank": metrics["first_strong_rank"],
                "top_hit_grade": metrics["top_hit_grade"],
                "top_results": result["top_results"],
            }
        )
    return failures


def build_eval_report(
    *,
    dataset: EvalDataset,
    modes: list[str],
    per_query_modes: dict[str, list[dict]],
    startup_timings_ms: dict | None,
    warnings: list[str],
) -> dict:
    summary: dict[str, dict] = {}
    per_category: dict[str, dict] = {}
    failures: dict[str, list[dict]] = {}
    for mode in modes:
        query_results = per_query_modes.get(mode, [])
        summary[mode] = aggregate_mode_metrics(query_results)
        per_category[mode] = group_mode_metrics_by_category(query_results)
        failures[mode] = collect_failures(query_results)
    return {
        "dataset": {
            "name": dataset.name,
            "description": dataset.description,
            "query_count": len(dataset.queries),
        },
        "modes": modes,
        "startup_timings_ms": startup_timings_ms,
        "warnings": warnings,
        "summary": summary,
        "per_category": per_category,
        "failures": failures,
        "queries": [
            {
                "query_id": query.query_id,
                "query": query.query,
                "category": query.category,
                "notes": query.notes,
                "labels": [label.model_dump(mode="json") for label in query.labels],
                "modes": {
                    mode: _find_query_result(per_query_modes.get(mode, []), query.query_id)
                    for mode in modes
                },
            }
            for query in dataset.queries
        ],
    }


def validate_dataset_against_bookmarks(dataset: EvalDataset, bookmark_ids: set[str]) -> list[str]:
    warnings: list[str] = []
    for query in dataset.queries:
        seen_ids: set[str] = set()
        missing_ids: list[str] = []
        for label in query.labels:
            if label.bookmark_id in seen_ids:
                warnings.append(
                    f"Query `{query.query_id}` has duplicate label for bookmark `{label.bookmark_id}`; later label overwrites earlier one."
                )
            seen_ids.add(label.bookmark_id)
            if label.bookmark_id not in bookmark_ids:
                missing_ids.append(label.bookmark_id)
        if missing_ids:
            warnings.append(
                f"Query `{query.query_id}` references {len(missing_ids)} bookmark IDs not present in the current DB."
            )
    return warnings


def _validate_dataset(dataset: EvalDataset) -> None:
    if not dataset.queries:
        raise ValueError("Eval dataset has no queries. Fill in `queries` and retry.")
    seen_query_ids: set[str] = set()
    for query in dataset.queries:
        if query.query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id in eval dataset: {query.query_id}")
        seen_query_ids.add(query.query_id)
        if not query.labels:
            raise ValueError(f"Eval query `{query.query_id}` has no labels.")


def _find_query_result(query_results: list[dict], query_id: str) -> dict | None:
    for result in query_results:
        if result["query_id"] == query_id:
            return result
    return None


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _first_rank_with_grade(grades: list[int], minimum_grade: int) -> int | None:
    for index, grade in enumerate(grades, start=1):
        if grade >= minimum_grade:
            return index
    return None


def _dcg(grades: list[int]) -> float:
    total = 0.0
    for index, grade in enumerate(grades, start=1):
        if grade <= 0:
            continue
        total += ((2**grade) - 1) / math.log2(index + 1)
    return total


def _mean_metric(query_results: list[dict], metric_name: str) -> float | None:
    values: list[float] = []
    for result in query_results:
        value = result.get(metric_name)
        if value is None and "metrics" in result:
            value = result["metrics"].get(metric_name)
        if value is None:
            continue
        values.append(float(value))
    if not values:
        return None
    return fmean(values)
