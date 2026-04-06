from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import typer

from .config import AppPaths, discover_paths
from .db import (
    count_bookmarks,
    count_embedding_documents,
    count_embedding_vectors,
    count_image_embedding_items,
    count_image_embedding_vectors,
    delete_bookmarks_not_in,
    delete_embedding_documents_not_in,
    delete_embedding_vectors_not_in,
    delete_image_embedding_items_not_in,
    delete_image_embedding_vectors_not_in,
    finish_import,
    get_embedding_document,
    get_embedding_vector_state,
    get_image_embedding_vector_state,
    init_db,
    list_bookmark_ids,
    list_embedding_documents,
    list_image_embedding_items,
    list_image_embedding_vector_models,
    list_embedding_vector_models,
    list_bookmarks,
    load_scraper_state,
    rotate_db_backup,
    save_scraper_state,
    start_import,
    upsert_embedding_vector,
    upsert_embedding_document,
    upsert_image_embedding_item,
    upsert_image_embedding_vector,
    upsert_bookmarks,
)
from .embedding_docs import build_embedding_document
from .image_embedding_items import build_image_embedding_items
from .embeddings import DEFAULT_EMBED_MODEL, MlxEmbeddingProvider
from .evals import (
    build_eval_report,
    evaluate_ranked_ids,
    load_eval_dataset,
    validate_dataset_against_bookmarks,
    write_eval_template,
)
from .media_cache import cache_remote_image
from .search import (
    exact_image_search,
    exact_search,
    fuse_bookmark_hits,
    load_image_search_index,
    load_search_index,
)
from .x_client import XHttpClient, XSessionAuth
from .x_bookmarks import XBookmarkScraper
from .x_session import resolve_http_session

app = typer.Typer(help="Local search and ingestion for X bookmarks.")
scrape_app = typer.Typer(help="Scrapers for X bookmark ingestion.")
embed_app = typer.Typer(help="Embedding document preparation and local indexing helpers.")
eval_app = typer.Typer(help="Benchmark and relevance-eval helpers.")
app.add_typer(scrape_app, name="scrape")
app.add_typer(embed_app, name="embed")
app.add_typer(eval_app, name="eval")


def _build_http_scraper(
    *,
    paths: AppPaths,
    chrome_user_data_dir: str | None = None,
    chrome_profile_directory: str | None = None,
    browser_name: str | None = None,
) -> tuple[XBookmarkScraper, XSessionAuth]:
    session = resolve_http_session(
        paths=paths,
        chrome_user_data_dir=chrome_user_data_dir,
        chrome_profile_directory=chrome_profile_directory,
        browser_name=browser_name,
    )
    return XBookmarkScraper(client=XHttpClient(session)), session


def _confidence_label(score: float | None, threshold: float) -> str:
    if score is None:
        return "none"
    if score >= threshold + 0.1:
        return "high"
    if score >= threshold:
        return "medium"
    return "low"


def _default_eval_path() -> Path:
    paths = discover_paths()
    return paths.data_dir / "eval" / "benchmark.json"


def _mixed_model_name(model_name: str) -> str:
    return f"{model_name}::mixed"


def _normalize_eval_modes(mode: list[str]) -> list[str]:
    ordered_modes: list[str] = []
    seen_modes: set[str] = set()
    for item in mode:
        if item not in {"text_only", "fused", "mixed", "adaptive"}:
            raise typer.BadParameter(
                "Unsupported eval mode "
                f"`{item}`. Use `text_only`, `fused`, `mixed`, and/or `adaptive`."
            )
        if item in seen_modes:
            continue
        seen_modes.add(item)
        ordered_modes.append(item)
    return ordered_modes


def _truncate_and_normalize_embeddings(
    vectors: np.ndarray,
    dimensions: int | None,
) -> np.ndarray:
    if dimensions is None or vectors.size == 0:
        return vectors
    if vectors.ndim == 1:
        dims = min(dimensions, vectors.shape[0])
        if dims == vectors.shape[0]:
            return vectors
        truncated = np.asarray(vectors[:dims], dtype=np.float32)
        norm = float(np.linalg.norm(truncated))
        if norm == 0.0:
            return truncated
        return truncated / norm

    dims = min(dimensions, vectors.shape[1])
    if dims == vectors.shape[1]:
        return vectors
    truncated = np.asarray(vectors[:, :dims], dtype=np.float32)
    norms = np.linalg.norm(truncated, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return truncated / norms


def _load_search_runtime(model_name: str) -> dict[str, Any]:
    paths = discover_paths()
    init_db(paths.db_path)

    index_started = perf_counter()
    documents, bookmarks, matrix = load_search_index(paths.db_path, model_name=model_name)
    mixed_documents, mixed_bookmarks, mixed_matrix = load_search_index(
        paths.db_path,
        model_name=_mixed_model_name(model_name),
    )
    image_items, image_bookmarks, image_matrix = load_image_search_index(paths.db_path, model_name=model_name)
    index_load_ms = round((perf_counter() - index_started) * 1000, 3)
    if matrix.size == 0:
        raise typer.BadParameter(
            "No stored vectors found for this model. Run `uv run lostandfound embed generate` first."
        )

    provider = MlxEmbeddingProvider(model_name=model_name)
    model_started = perf_counter()
    provider.load()
    model_load_ms = round((perf_counter() - model_started) * 1000, 3)

    return {
        "paths": paths,
        "documents": documents,
        "bookmarks": bookmarks,
        "matrix": matrix,
        "mixed_documents": mixed_documents,
        "mixed_bookmarks": mixed_bookmarks,
        "mixed_matrix": mixed_matrix,
        "image_items": image_items,
        "image_bookmarks": image_bookmarks,
        "image_matrix": image_matrix,
        "provider": provider,
        "startup_timings_ms": {
            "index_load": index_load_ms,
            "model_load": model_load_ms,
            "total": round(index_load_ms + model_load_ms, 3),
        },
    }


def _runtime_resource_estimates(runtime: dict[str, Any]) -> dict[str, Any]:
    matrix = runtime["matrix"]
    mixed_matrix = runtime["mixed_matrix"]
    image_matrix = runtime["image_matrix"]
    return {
        "vector_bytes": {
            "text": int(matrix.nbytes),
            "mixed": int(mixed_matrix.nbytes),
            "image": int(image_matrix.nbytes),
            "total": int(matrix.nbytes + mixed_matrix.nbytes + image_matrix.nbytes),
        },
        "counts": {
            "text_documents": len(runtime["documents"]),
            "mixed_documents": len(runtime["mixed_documents"]),
            "image_items": len(runtime["image_items"]),
        },
    }


def _run_eval_dataset(
    *,
    dataset,
    runtime: dict[str, Any],
    top_k: int,
    threshold: float,
    ordered_modes: list[str],
    text_weight: float,
    image_weight: float,
    adaptive_threshold: float,
    embedding_dimensions: int | None,
    warnings: list[str],
) -> dict[str, Any]:
    documents_matrix = _truncate_and_normalize_embeddings(runtime["matrix"], embedding_dimensions)
    mixed_matrix = _truncate_and_normalize_embeddings(runtime["mixed_matrix"], embedding_dimensions)
    image_matrix = _truncate_and_normalize_embeddings(runtime["image_matrix"], embedding_dimensions)
    per_query_modes: dict[str, list[dict]] = {item: [] for item in ordered_modes}

    for query in dataset.queries:
        mode_results: dict[str, dict] = {}
        text_only_rank = _rank_bookmarks_for_query(
            query=query.query,
            top_k=top_k,
            documents=runtime["documents"],
            bookmarks=runtime["bookmarks"],
            matrix=documents_matrix,
            mixed_documents=runtime["mixed_documents"],
            mixed_bookmarks=runtime["mixed_bookmarks"],
            mixed_matrix=mixed_matrix,
            image_items=runtime["image_items"],
            image_bookmarks=runtime["image_bookmarks"],
            image_matrix=image_matrix,
            provider=runtime["provider"],
            mode="text_only",
            text_weight=text_weight,
            image_weight=image_weight,
            adaptive_threshold=adaptive_threshold,
            embedding_dimensions=embedding_dimensions,
        )
        mode_results["text_only"] = text_only_rank
        if "fused" in ordered_modes:
            mode_results["fused"] = _rank_bookmarks_for_query(
                query=query.query,
                top_k=top_k,
                documents=runtime["documents"],
                bookmarks=runtime["bookmarks"],
                matrix=documents_matrix,
                mixed_documents=runtime["mixed_documents"],
                mixed_bookmarks=runtime["mixed_bookmarks"],
                mixed_matrix=mixed_matrix,
                image_items=runtime["image_items"],
                image_bookmarks=runtime["image_bookmarks"],
                image_matrix=image_matrix,
                provider=runtime["provider"],
                mode="fused",
                text_weight=text_weight,
                image_weight=image_weight,
                adaptive_threshold=adaptive_threshold,
                embedding_dimensions=embedding_dimensions,
            )
        if "mixed" in ordered_modes:
            mode_results["mixed"] = _rank_bookmarks_for_query(
                query=query.query,
                top_k=top_k,
                documents=runtime["documents"],
                bookmarks=runtime["bookmarks"],
                matrix=documents_matrix,
                mixed_documents=runtime["mixed_documents"],
                mixed_bookmarks=runtime["mixed_bookmarks"],
                mixed_matrix=mixed_matrix,
                image_items=runtime["image_items"],
                image_bookmarks=runtime["image_bookmarks"],
                image_matrix=image_matrix,
                provider=runtime["provider"],
                mode="mixed",
                text_weight=text_weight,
                image_weight=image_weight,
                adaptive_threshold=adaptive_threshold,
                embedding_dimensions=embedding_dimensions,
            )
        if "adaptive" in ordered_modes:
            mode_results["adaptive"] = _rank_bookmarks_for_query(
                query=query.query,
                top_k=top_k,
                documents=runtime["documents"],
                bookmarks=runtime["bookmarks"],
                matrix=documents_matrix,
                mixed_documents=runtime["mixed_documents"],
                mixed_bookmarks=runtime["mixed_bookmarks"],
                mixed_matrix=mixed_matrix,
                image_items=runtime["image_items"],
                image_bookmarks=runtime["image_bookmarks"],
                image_matrix=image_matrix,
                provider=runtime["provider"],
                mode="adaptive",
                text_weight=text_weight,
                image_weight=image_weight,
                adaptive_threshold=adaptive_threshold,
                embedding_dimensions=embedding_dimensions,
            )

        for mode_name in ordered_modes:
            ranked = mode_results[mode_name]
            ranked_ids = [result["bookmark_id"] for result in ranked["results"]]
            metrics = evaluate_ranked_ids(ranked_ids, query.labels, top_k=top_k)
            per_query_modes[mode_name].append(
                {
                    "query_id": query.query_id,
                    "query": query.query,
                    "category": query.category,
                    "metrics": metrics,
                    "confidence": _confidence_label(
                        ranked["results"][0]["score"] if ranked["results"] else None,
                        threshold,
                    ),
                    "timings_ms": ranked["timings_ms"],
                    "top_results": [
                        {
                            **result,
                            "grade": next(
                                (label.grade for label in query.labels if label.bookmark_id == result["bookmark_id"]),
                                0,
                            ),
                        }
                        for result in ranked["results"]
                    ],
                }
            )

    report = build_eval_report(
        dataset=dataset,
        modes=ordered_modes,
        per_query_modes=per_query_modes,
        startup_timings_ms=runtime["startup_timings_ms"],
        resource_estimates=_runtime_resource_estimates(runtime),
        warnings=warnings,
    )
    report["top_k"] = top_k
    report["threshold"] = threshold
    report["text_weight"] = text_weight
    report["image_weight"] = image_weight
    report["adaptive_threshold"] = adaptive_threshold
    report["embedding_dimensions"] = (
        int(embedding_dimensions)
        if embedding_dimensions is not None
        else (int(runtime["matrix"].shape[1]) if runtime["matrix"].size else None)
    )
    return report


def _build_eval_summary_payload(
    *,
    report: dict[str, Any],
    model_name: str,
    ordered_modes: list[str],
) -> dict[str, Any]:
    total_vector_bytes = ((report.get("resource_estimates") or {}).get("vector_bytes") or {}).get("total")
    mode_comparison: dict[str, dict[str, Any]] = {}
    for mode_name in ordered_modes:
        summary = (report.get("summary") or {}).get(mode_name) or {}
        timings = (report.get("timings") or {}).get(mode_name) or {}
        query_total = timings.get("query_total") or {}
        mode_comparison[mode_name] = {
            "mrr_at_k": summary.get("mrr_at_k"),
            "ideal_hit_rate_at_k": summary.get("ideal_hit_rate_at_k"),
            "ndcg_at_k": summary.get("ndcg_at_k"),
            "avg_query_total_ms": query_total.get("avg"),
            "failure_count": len((report.get("failures") or {}).get(mode_name) or []),
        }

    return {
        "dataset": report["dataset"],
        "model_name": model_name,
        "top_k": report["top_k"],
        "modes": ordered_modes,
        "startup_total_ms": (report.get("startup_timings_ms") or {}).get("total"),
        "total_vector_bytes": total_vector_bytes,
        "mode_comparison": mode_comparison,
        "adaptive_threshold": report.get("adaptive_threshold"),
        "report_path": report.get("report_path"),
    }


def _run_search_query(
    *,
    query: str,
    top_k: int,
    threshold: float,
    model_name: str,
    documents,
    bookmarks,
    matrix: np.ndarray,
    mixed_documents,
    mixed_bookmarks,
    mixed_matrix: np.ndarray,
    image_items,
    image_bookmarks,
    image_matrix: np.ndarray,
    provider: MlxEmbeddingProvider,
    mode: str,
    text_weight: float,
    image_weight: float,
    adaptive_threshold: float,
    include_startup_timings: dict[str, float] | None = None,
) -> dict[str, Any]:
    embed_started = perf_counter()
    if mode == "mixed":
        query_vector = provider.embed_mixed_query(query)
    else:
        query_vector = provider.embed_query(query)
    mixed_query_vector = None
    if mode == "adaptive":
        mixed_query_vector = provider.embed_mixed_query(query)
    query_embed_ms = round((perf_counter() - embed_started) * 1000, 3)

    search_started = perf_counter()
    if mode == "mixed":
        hits = exact_search(query_vector, mixed_documents, mixed_bookmarks, mixed_matrix, top_k=top_k)
    elif mode == "adaptive":
        hits = exact_search(query_vector, documents, bookmarks, matrix, top_k=top_k)
    else:
        hits = exact_search(query_vector, documents, bookmarks, matrix, top_k=top_k)
    image_hits = []
    if mode == "fused" and image_matrix.size:
        image_hits = exact_image_search(
            query_vector,
            image_items,
            image_bookmarks,
            image_matrix,
            top_k=max(top_k * 3, top_k),
        )
    exact_search_ms = round((perf_counter() - search_started) * 1000, 3)

    results = []
    if mode == "adaptive":
        assert mixed_query_vector is not None
        best_text_score = hits[0].score if hits else None
        routed_mode = "text_only"
        adaptive_hits = hits
        if best_text_score is not None and best_text_score < adaptive_threshold and mixed_matrix.size:
            adaptive_hits = exact_search(
                mixed_query_vector,
                mixed_documents,
                mixed_bookmarks,
                mixed_matrix,
                top_k=top_k,
            )
            routed_mode = "mixed"
        for hit in adaptive_hits:
            bookmark = hit.bookmark
            results.append(
                {
                    "score": round(hit.score, 6),
                    "bookmark_id": bookmark.bookmark_id,
                    "tweet_id": bookmark.tweet_id,
                    "tweet_url": bookmark.tweet_url,
                    "author": {
                        "display_name": bookmark.author.display_name,
                        "handle": bookmark.author.handle,
                    },
                    "tweet_text": bookmark.tweet_full_text_expanded or bookmark.tweet_text,
                    "published_at": bookmark.published_at,
                    "confidence": _confidence_label(hit.score, threshold),
                    "routed_mode": routed_mode,
                    "text_top_score": round(best_text_score, 6) if best_text_score is not None else None,
                }
            )
    elif mode == "fused" and image_hits:
        fused_hits = fuse_bookmark_hits(
            text_hits=hits,
            image_hits=image_hits,
            top_k=top_k,
            text_weight=text_weight,
            image_weight=image_weight,
        )
        for hit in fused_hits:
            bookmark = hit["bookmark"]
            best_image_item = hit["best_image_item"]
            results.append(
                {
                    "score": round(hit["score"], 6),
                    "text_score": round(hit["text_score"], 6),
                    "image_score": round(hit["image_score"], 6),
                    "bookmark_id": bookmark.bookmark_id,
                    "tweet_id": bookmark.tweet_id,
                    "tweet_url": bookmark.tweet_url,
                    "author": {
                        "display_name": bookmark.author.display_name,
                        "handle": bookmark.author.handle,
                    },
                    "tweet_text": bookmark.tweet_text,
                    "quote_tweet": bookmark.quote_tweet.model_dump(mode="json") if bookmark.quote_tweet else None,
                    "media_count": len(bookmark.media),
                    "quote_media_count": len(bookmark.quote_tweet.media) if bookmark.quote_tweet else 0,
                    "best_image_match": best_image_item.model_dump(mode="json") if best_image_item else None,
                }
            )
    else:
        for hit in hits:
            results.append(
                {
                    "score": round(hit.score, 6),
                    "bookmark_id": hit.bookmark.bookmark_id,
                    "tweet_id": hit.bookmark.tweet_id,
                    "tweet_url": hit.bookmark.tweet_url,
                    "author": {
                        "display_name": hit.bookmark.author.display_name,
                        "handle": hit.bookmark.author.handle,
                    },
                    "tweet_text": hit.bookmark.tweet_text,
                    "quote_tweet": hit.bookmark.quote_tweet.model_dump(mode="json") if hit.bookmark.quote_tweet else None,
                    "media_count": len(hit.bookmark.media),
                    "quote_media_count": len(hit.bookmark.quote_tweet.media) if hit.bookmark.quote_tweet else 0,
                }
            )

    best_score = results[0]["score"] if results else None
    payload = {
        "query": query,
        "model_name": model_name,
        "documents": len(documents),
        "dimensions": int(matrix.shape[1]) if matrix.size else 0,
        "image_items": len(image_items),
        "top_k": top_k,
        "threshold": threshold,
        "adaptive_threshold": adaptive_threshold,
        "mode": mode,
        "use_image_fusion": mode == "fused",
        "text_weight": text_weight,
        "image_weight": image_weight,
        "confidence": _confidence_label(best_score, threshold),
        "best_score": best_score,
        "timings_ms": {
            "query_embed": query_embed_ms,
            "exact_search": exact_search_ms,
            "query_total": round(query_embed_ms + exact_search_ms, 3),
        },
        "results": results,
    }
    if include_startup_timings is not None:
        payload["startup_timings_ms"] = include_startup_timings
    return payload


def _rank_bookmarks_for_query(
    *,
    query: str,
    top_k: int,
    documents,
    bookmarks,
    matrix: np.ndarray,
    mixed_documents,
    mixed_bookmarks,
    mixed_matrix: np.ndarray,
    image_items,
    image_bookmarks,
    image_matrix: np.ndarray,
    provider: MlxEmbeddingProvider,
    mode: str,
    text_weight: float,
    image_weight: float,
    adaptive_threshold: float,
    embedding_dimensions: int | None,
) -> dict[str, Any]:
    embed_started = perf_counter()
    if mode == "mixed":
        query_vector = provider.embed_mixed_query(query)
    else:
        query_vector = provider.embed_query(query)
    mixed_query_vector = None
    if mode == "adaptive":
        mixed_query_vector = provider.embed_mixed_query(query)
    query_vector = _truncate_and_normalize_embeddings(query_vector, embedding_dimensions)
    if mixed_query_vector is not None:
        mixed_query_vector = _truncate_and_normalize_embeddings(mixed_query_vector, embedding_dimensions)
    query_embed_ms = round((perf_counter() - embed_started) * 1000, 3)

    text_started = perf_counter()
    if mode == "mixed":
        text_hits = exact_search(query_vector, mixed_documents, mixed_bookmarks, mixed_matrix, top_k=top_k)
    elif mode == "adaptive":
        text_hits = exact_search(query_vector, documents, bookmarks, matrix, top_k=top_k)
    else:
        text_hits = exact_search(query_vector, documents, bookmarks, matrix, top_k=top_k)
    text_search_ms = round((perf_counter() - text_started) * 1000, 3)

    fused_search_ms = None
    results: list[dict[str, Any]]
    if mode == "adaptive":
        assert mixed_query_vector is not None
        best_text_score = text_hits[0].score if text_hits else None
        adaptive_hits = text_hits
        if best_text_score is not None and best_text_score < adaptive_threshold and mixed_matrix.size:
            adaptive_hits = exact_search(
                mixed_query_vector,
                mixed_documents,
                mixed_bookmarks,
                mixed_matrix,
                top_k=top_k,
            )
        fused_search_ms = round((perf_counter() - text_started) * 1000, 3)
        results = [
            {
                "bookmark_id": hit.bookmark.bookmark_id,
                "tweet_id": hit.bookmark.tweet_id,
                "tweet_url": hit.bookmark.tweet_url,
                "score": round(hit.score, 6),
            }
            for hit in adaptive_hits
        ]
    elif mode == "fused" and image_matrix.size:
        fused_started = perf_counter()
        image_hits = exact_image_search(
            query_vector,
            image_items,
            image_bookmarks,
            image_matrix,
            top_k=max(top_k * 3, top_k),
        )
        fused_hits = fuse_bookmark_hits(
            text_hits=text_hits,
            image_hits=image_hits,
            top_k=top_k,
            text_weight=text_weight,
            image_weight=image_weight,
        )
        fused_search_ms = round((perf_counter() - fused_started) * 1000, 3)
        results = [
            {
                "bookmark_id": hit["bookmark"].bookmark_id,
                "tweet_id": hit["bookmark"].tweet_id,
                "tweet_url": hit["bookmark"].tweet_url,
                "score": round(hit["score"], 6),
                "text_score": round(hit["text_score"], 6),
                "image_score": round(hit["image_score"], 6),
            }
            for hit in fused_hits
        ]
    else:
        results = [
            {
                "bookmark_id": hit.bookmark.bookmark_id,
                "tweet_id": hit.bookmark.tweet_id,
                "tweet_url": hit.bookmark.tweet_url,
                "score": round(hit.score, 6),
            }
            for hit in text_hits
        ]

    return {
        "results": results,
        "timings_ms": {
            "query_embed": query_embed_ms,
            "text_search": text_search_ms,
            "fusion_search": fused_search_ms,
            "query_total": round(
                query_embed_ms + text_search_ms + (fused_search_ms or 0.0),
                3,
            ),
        },
    }


def _run_bookmark_sync(
    max_scrolls: int,
    stop_after_repeated_batches: int,
    chrome_user_data_dir: str | None = None,
    chrome_profile_directory: str | None = None,
    browser_name: str | None = None,
) -> dict[str, Any]:
    paths = discover_paths()
    init_db(paths.db_path)
    scraper, session = _build_http_scraper(
        paths=paths,
        chrome_user_data_dir=chrome_user_data_dir,
        chrome_profile_directory=chrome_profile_directory,
        browser_name=browser_name,
    )
    existing_records = {record.bookmark_id: record for record in list_bookmarks(paths.db_path)}
    previous_state = load_scraper_state(paths.db_path, "x_bookmarks_feed")

    import_id = start_import(
        paths.db_path,
        source="x_bookmarks_feed",
        notes={
            "max_scrolls": max_scrolls,
            "stop_after_repeated_batches": stop_after_repeated_batches,
            "transport": "http_cookies",
            "browser_name": session.browser_name,
            "chrome_user_data_dir": str(session.chrome_user_data_dir),
            "chrome_profile_directory": session.profile_directory,
            "known_before_run": len(existing_records),
            "previous_state": previous_state,
        },
    )

    def persist_batch(records: list, progress) -> None:
        upsert_bookmarks(paths.db_path, records)
        save_scraper_state(
            paths.db_path,
            "x_bookmarks_feed",
            {
                "last_import_id": import_id,
                **progress.to_dict(),
                "total_bookmarks_in_db": len(existing_records),
            },
        )

    try:
        _changed_records, summary = scraper.scrape_bookmarks_feed(
            existing_records_by_id=existing_records,
            max_scrolls=max_scrolls,
            stop_after_repeated_batches=stop_after_repeated_batches,
            on_batch=persist_batch,
        )

        stale_deleted = 0
        if summary.safe_to_delete_unseen and summary.seen_bookmark_ids:
            stale_deleted = delete_bookmarks_not_in(paths.db_path, set(summary.seen_bookmark_ids))

        state_payload = {
            "last_import_id": import_id,
            **summary.to_dict(),
            "browser_name": session.browser_name,
            "chrome_user_data_dir": str(session.chrome_user_data_dir),
            "chrome_profile_directory": session.profile_directory,
            "stale_deleted": stale_deleted,
            "total_bookmarks_in_db": count_bookmarks(paths.db_path),
        }
        save_scraper_state(paths.db_path, "x_bookmarks_feed", state_payload)
        finish_import(paths.db_path, import_id, "completed", state_payload)
        return state_payload
    except KeyboardInterrupt:
        interrupted_payload = {
            "last_import_id": import_id,
            "interrupted": True,
            "browser_name": session.browser_name,
            "chrome_user_data_dir": str(session.chrome_user_data_dir),
            "chrome_profile_directory": session.profile_directory,
            "total_bookmarks_in_db": count_bookmarks(paths.db_path),
        }
        save_scraper_state(paths.db_path, "x_bookmarks_feed", interrupted_payload)
        finish_import(paths.db_path, import_id, "interrupted", interrupted_payload)
        raise typer.Exit(code=130)
    except Exception as exc:
        failed_payload = {
            "last_import_id": import_id,
            "failed": True,
            "error": str(exc),
            "browser_name": session.browser_name,
            "chrome_user_data_dir": str(session.chrome_user_data_dir),
            "chrome_profile_directory": session.profile_directory,
            "total_bookmarks_in_db": count_bookmarks(paths.db_path),
        }
        save_scraper_state(paths.db_path, "x_bookmarks_feed", failed_payload)
        finish_import(paths.db_path, import_id, "failed", failed_payload)
        raise


@app.command("doctor")
def doctor_command(
    browser_name: str | None = typer.Option(None, "--browser", help="Browser to inspect: arc, chromium, chrome, or brave. Defaults to auto-detect."),
    chrome_user_data_dir: str | None = typer.Option(None, help="Chromium user data dir for cookie extraction."),
    chrome_profile_directory: str | None = typer.Option(None, help="Chromium profile directory name. Defaults to auto-detect the logged-in profile."),
) -> None:
    """Verify cookie auth, DB state, and browserless bookmarks extraction readiness."""
    paths = discover_paths()
    init_db(paths.db_path)
    scraper, session = _build_http_scraper(
        paths=paths,
        chrome_user_data_dir=chrome_user_data_dir,
        chrome_profile_directory=chrome_profile_directory,
        browser_name=browser_name,
    )
    records, summary = scraper.scrape_bookmarks_feed(
        existing_records_by_id={},
        max_scrolls=1,
        stop_after_repeated_batches=1,
        on_batch=None,
    )
    payload = {
        "db_path": str(paths.db_path),
        "db_exists": paths.db_path.exists(),
        "browser_name": session.browser_name,
        "chrome_user_data_dir": str(session.chrome_user_data_dir),
        "chrome_profile_directory": session.profile_directory,
        "bookmarks_accessible": True,
        "first_page_records_detected": len(records),
        "stopped_reason": summary.stopped_reason,
    }
    typer.echo(json.dumps(payload, indent=2))


@app.command("stats")
def stats_command(
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="Embedding model to inspect for search readiness."),
) -> None:
    """Show local DB and vector index stats."""
    paths = discover_paths()
    init_db(paths.db_path)
    db_size_bytes = paths.db_path.stat().st_size if paths.db_path.exists() else 0
    vector_models = []
    for row in list_embedding_vector_models(paths.db_path):
        vector_models.append(
            {
                "model_name": row["model_name"],
                "vector_count": int(row["vector_count"]),
                "dimensions": int(row["max_dimensions"]) if row["max_dimensions"] is not None else None,
                "updated_at": row["updated_at"],
            }
        )
    image_vector_models = []
    for row in list_image_embedding_vector_models(paths.db_path):
        image_vector_models.append(
            {
                "model_name": row["model_name"],
                "vector_count": int(row["vector_count"]),
                "dimensions": int(row["max_dimensions"]) if row["max_dimensions"] is not None else None,
                "updated_at": row["updated_at"],
            }
        )

    active_model = next((item for item in vector_models if item["model_name"] == model_name), None)
    payload = {
        "db_path": str(paths.db_path),
        "db_exists": paths.db_path.exists(),
        "db_size_bytes": db_size_bytes,
        "db_size_mb": round(db_size_bytes / (1024 * 1024), 3),
        "bookmark_count": count_bookmarks(paths.db_path),
        "embedding_document_count": count_embedding_documents(paths.db_path),
        "embedding_vector_count": count_embedding_vectors(paths.db_path),
        "mixed_embedding_vector_count": count_embedding_vectors(paths.db_path, model_name=_mixed_model_name(model_name)),
        "image_embedding_item_count": count_image_embedding_items(paths.db_path),
        "image_embedding_vector_count": count_image_embedding_vectors(paths.db_path),
        "vector_models": vector_models,
        "image_vector_models": image_vector_models,
        "search_ready": active_model is not None,
        "active_model": active_model,
    }
    typer.echo(json.dumps(payload, indent=2))


@embed_app.command("build-docs")
def build_embedding_docs(
    purge_stale: bool = typer.Option(True, "--purge-stale/--keep-stale", help="Delete embedding docs whose bookmarks no longer exist."),
) -> None:
    """Normalize bookmarks into embedding-ready documents and store them in SQLite."""
    paths = discover_paths()
    init_db(paths.db_path)
    records = list_bookmarks(paths.db_path)
    existing_by_bookmark_id = {doc.bookmark_id: doc for doc in list_embedding_documents(paths.db_path)}

    upserted = 0
    unchanged = 0
    for record in records:
        document = build_embedding_document(record)
        existing = existing_by_bookmark_id.get(record.bookmark_id)
        if existing is not None and existing.source_hash == document.source_hash:
            unchanged += 1
            continue
        upsert_embedding_document(paths.db_path, document)
        upserted += 1

    stale_deleted = 0
    if purge_stale:
        stale_deleted = delete_embedding_documents_not_in(paths.db_path, {record.bookmark_id for record in records})

    typer.echo(
        json.dumps(
            {
                "bookmark_records": len(records),
                "embedding_documents": count_embedding_documents(paths.db_path),
                "upserted": upserted,
                "unchanged": unchanged,
                "stale_deleted": stale_deleted,
            },
            indent=2,
        )
    )


@embed_app.command("show-doc")
def show_embedding_doc(bookmark_id: str) -> None:
    """Print the normalized embedding document for a bookmark."""
    paths = discover_paths()
    init_db(paths.db_path)
    document = get_embedding_document(paths.db_path, bookmark_id)
    if document is None:
        raise typer.Exit(code=1)
    typer.echo(json.dumps(document.model_dump(mode="json"), indent=2, ensure_ascii=False))


@embed_app.command("generate")
def generate_embeddings(
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="MLX embedding model repo to use."),
    batch_size: int = typer.Option(4, min=1, help="Documents per embedding batch."),
    purge_stale: bool = typer.Option(True, "--purge-stale/--keep-stale", help="Delete stale vectors for this model."),
) -> None:
    """Generate and persist local vectors for normalized embedding documents."""
    paths = discover_paths()
    init_db(paths.db_path)
    documents = list_embedding_documents(paths.db_path)
    provider = MlxEmbeddingProvider(model_name=model_name)
    existing_state = get_embedding_vector_state(paths.db_path, model_name)
    pending = [
        document
        for document in documents
        if existing_state.get(document.document_id) != provider.text_vector_source_hash(document.source_hash)
    ]
    pending.sort(key=lambda document: len(document.content_text))

    upserted = 0
    dimensions = 0
    total_batches = math.ceil(len(pending) / batch_size) if pending else 0
    for batch_index, batch in enumerate(provider.embed_documents(pending, batch_size=batch_size), start=1):
        dimensions = batch.vectors.shape[1]
        for index, document_id in enumerate(batch.document_ids):
            vector = np.asarray(batch.vectors[index], dtype=np.float32)
            upsert_embedding_vector(
                paths.db_path,
                document_id=document_id,
                model_name=model_name,
                source_hash=batch.source_hashes[index],
                dimensions=vector.shape[0],
                vector_blob=vector.tobytes(),
            )
            upserted += 1
        if total_batches:
            typer.echo(
                f"[{batch_index}/{total_batches}] embedded {upserted}/{len(pending)} documents",
                err=True,
            )

    stale_deleted = 0
    if purge_stale:
        stale_deleted = delete_embedding_vectors_not_in(
            paths.db_path,
            model_name=model_name,
            keep_document_ids={document.document_id for document in documents},
        )

    typer.echo(
        json.dumps(
            {
                "model_name": model_name,
                "documents_total": len(documents),
                "pending": len(pending),
                "upserted": upserted,
                "stale_deleted": stale_deleted,
                "vector_count": count_embedding_vectors(paths.db_path, model_name=model_name),
                "dimensions": dimensions,
            },
            indent=2,
        )
    )


@embed_app.command("generate-mixed")
def generate_mixed_embeddings(
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="MLX embedding model repo to use."),
    batch_size: int = typer.Option(4, min=1, help="Documents per embedding batch."),
    max_images_per_document: int = typer.Option(4, min=1, max=8, help="Maximum number of bookmark images to include."),
    image_min_pixels: int | None = typer.Option(None, help="Override Qwen image min_pixels during preprocessing."),
    image_max_pixels: int | None = typer.Option(None, help="Override Qwen image max_pixels during preprocessing."),
    purge_stale: bool = typer.Option(True, "--purge-stale/--keep-stale", help="Delete stale mixed vectors for this model."),
) -> None:
    """Generate joint text+image vectors for embedding documents."""
    paths = discover_paths()
    init_db(paths.db_path)
    all_documents = list_embedding_documents(paths.db_path)
    documents = [document for document in all_documents if any(ref.kind == "image" and (ref.url or ref.preview_url) for ref in document.media)]
    provider = MlxEmbeddingProvider(
        model_name=model_name,
        image_min_pixels=image_min_pixels,
        image_max_pixels=image_max_pixels,
    )
    mixed_model_name = _mixed_model_name(model_name)
    existing_state = get_embedding_vector_state(paths.db_path, mixed_model_name)
    pending = [
        document
        for document in documents
        if existing_state.get(document.document_id) != provider.mixed_vector_source_hash(document.source_hash)
    ]

    image_dir = paths.downloads_dir / "images"
    resolved_documents = []
    resolved_image_paths: list[list[str]] = []
    download_failures = []
    for index, document in enumerate(pending, start=1):
        image_candidates = [
            ref.url or ref.preview_url
            for ref in document.media
            if ref.kind == "image" and (ref.url or ref.preview_url)
        ][:max_images_per_document]
        local_paths: list[str] = []
        for image_candidate in image_candidates:
            try:
                local_paths.append(str(cache_remote_image(image_candidate, image_dir)))
            except Exception as exc:
                download_failures.append({"document_id": document.document_id, "url": image_candidate, "error": str(exc)})
        resolved_documents.append(document)
        resolved_image_paths.append(local_paths)
        if index == 1 or index % 25 == 0 or index == len(pending):
            typer.echo(f"[prepare {index}/{len(pending)}] resolved mixed inputs", err=True)

    upserted = 0
    dimensions = 0
    total_batches = math.ceil(len(resolved_documents) / batch_size) if resolved_documents else 0
    for batch_index, batch in enumerate(
        provider.embed_mixed_documents(resolved_documents, resolved_image_paths, batch_size=batch_size),
        start=1,
    ):
        dimensions = batch.vectors.shape[1]
        for index, document_id in enumerate(batch.document_ids):
            vector = np.asarray(batch.vectors[index], dtype=np.float32)
            upsert_embedding_vector(
                paths.db_path,
                document_id=document_id,
                model_name=mixed_model_name,
                source_hash=batch.source_hashes[index],
                dimensions=vector.shape[0],
                vector_blob=vector.tobytes(),
            )
            upserted += 1
        if total_batches:
            typer.echo(f"[{batch_index}/{total_batches}] embedded {upserted}/{len(resolved_documents)} mixed documents", err=True)

    stale_deleted = 0
    if purge_stale:
        stale_deleted = delete_embedding_vectors_not_in(
            paths.db_path,
            model_name=mixed_model_name,
            keep_document_ids={document.document_id for document in documents},
        )

    typer.echo(
        json.dumps(
            {
                "model_name": mixed_model_name,
                "documents_total": len(all_documents),
                "image_documents_total": len(documents),
                "pending": len(pending),
                "upserted": upserted,
                "download_failures": len(download_failures),
                "image_min_pixels": image_min_pixels,
                "image_max_pixels": image_max_pixels,
                "stale_deleted": stale_deleted,
                "vector_count": count_embedding_vectors(paths.db_path, model_name=mixed_model_name),
                "dimensions": dimensions,
            },
            indent=2,
        )
    )


@embed_app.command("build-image-items")
def build_image_items(
    purge_stale: bool = typer.Option(True, "--purge-stale/--keep-stale", help="Delete image items whose source bookmark image no longer exists."),
) -> None:
    """Normalize bookmark image media into embedding-ready image items and store them in SQLite."""
    paths = discover_paths()
    init_db(paths.db_path)
    records = list_bookmarks(paths.db_path)
    existing_by_media_id = {item.media_id: item for item in list_image_embedding_items(paths.db_path)}

    keep_media_ids: set[str] = set()
    upserted = 0
    unchanged = 0
    for record in records:
        for item in build_image_embedding_items(record):
            keep_media_ids.add(item.media_id)
            existing = existing_by_media_id.get(item.media_id)
            if existing is not None and existing.source_hash == item.source_hash:
                unchanged += 1
                continue
            upsert_image_embedding_item(paths.db_path, item)
            upserted += 1

    stale_deleted = 0
    if purge_stale:
        stale_deleted = delete_image_embedding_items_not_in(paths.db_path, keep_media_ids)

    typer.echo(
        json.dumps(
            {
                "bookmark_records": len(records),
                "image_embedding_items": count_image_embedding_items(paths.db_path),
                "upserted": upserted,
                "unchanged": unchanged,
                "stale_deleted": stale_deleted,
            },
            indent=2,
        )
    )


@embed_app.command("generate-images")
def generate_image_embeddings(
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="MLX embedding model repo to use."),
    batch_size: int = typer.Option(2, min=1, help="Images per embedding batch."),
    limit: int = typer.Option(0, min=0, help="Optional limit for incremental testing. Use 0 for all."),
    image_min_pixels: int | None = typer.Option(None, help="Override Qwen image min_pixels during preprocessing."),
    image_max_pixels: int | None = typer.Option(None, help="Override Qwen image max_pixels during preprocessing."),
    purge_stale: bool = typer.Option(True, "--purge-stale/--keep-stale", help="Delete stale image vectors for this model."),
) -> None:
    """Download cached bookmark images and generate local vectors for them."""
    paths = discover_paths()
    init_db(paths.db_path)
    all_items = list_image_embedding_items(paths.db_path)
    items = all_items
    if limit:
        items = all_items[:limit]
    provider = MlxEmbeddingProvider(
        model_name=model_name,
        image_min_pixels=image_min_pixels,
        image_max_pixels=image_max_pixels,
    )
    existing_state = get_image_embedding_vector_state(paths.db_path, model_name)
    pending = [
        item
        for item in items
        if existing_state.get(item.media_id) != provider.image_vector_source_hash(item.source_hash)
    ]

    download_dir = paths.downloads_dir / "images"
    resolved_items = []
    local_paths = []
    download_failures = []
    for index, item in enumerate(pending, start=1):
        try:
            local_path = cache_remote_image(item.source_url, download_dir)
        except Exception as exc:
            download_failures.append({"media_id": item.media_id, "url": item.source_url, "error": str(exc)})
            continue
        resolved_items.append(item)
        local_paths.append(str(local_path))
        if index == 1 or index % 25 == 0 or index == len(pending):
            typer.echo(
                f"[download {index}/{len(pending)}] prepared image cache",
                err=True,
            )

    upserted = 0
    dimensions = 0
    total_batches = math.ceil(len(resolved_items) / batch_size) if resolved_items else 0
    for batch_index, batch in enumerate(
        provider.embed_images(resolved_items, local_paths, batch_size=batch_size),
        start=1,
    ):
        dimensions = batch.vectors.shape[1]
        for index, media_id in enumerate(batch.media_ids):
            vector = np.asarray(batch.vectors[index], dtype=np.float32)
            upsert_image_embedding_vector(
                paths.db_path,
                media_id=media_id,
                model_name=model_name,
                source_hash=batch.source_hashes[index],
                dimensions=vector.shape[0],
                vector_blob=vector.tobytes(),
            )
            upserted += 1
        if total_batches:
            typer.echo(
                f"[{batch_index}/{total_batches}] embedded {upserted}/{len(resolved_items)} images",
                err=True,
            )

    stale_deleted = 0
    if purge_stale:
        keep_ids = {item.media_id for item in all_items}
        stale_deleted = delete_image_embedding_vectors_not_in(paths.db_path, model_name, keep_ids)

    typer.echo(
        json.dumps(
            {
                "model_name": model_name,
                "image_items_total": len(all_items),
                "image_items_scoped": len(items),
                "image_min_pixels": image_min_pixels,
                "image_max_pixels": image_max_pixels,
                "pending": len(pending),
                "downloaded_or_cached": len(resolved_items),
                "download_failures": len(download_failures),
                "upserted": upserted,
                "stale_deleted": stale_deleted,
                "vector_count": count_image_embedding_vectors(paths.db_path, model_name=model_name),
                "dimensions": dimensions,
            },
            indent=2,
        )
    )


@app.command("search")
def search_command(
    query: str | None = typer.Argument(None),
    top_k: int = typer.Option(10, min=1, help="Maximum number of results to return."),
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="Embedding model used to generate stored vectors."),
    threshold: float = typer.Option(0.65, min=0.0, max=1.0, help="Score threshold used to label result confidence."),
    mixed: bool = typer.Option(False, "--mixed", help="Search against joint text+image vectors when available."),
    adaptive: bool = typer.Option(False, "--adaptive", help="Fallback to mixed retrieval when the text-only top score is weak."),
    image_fusion: bool = typer.Option(False, "--image-fusion/--text-only", help="Fuse image embedding hits into the final ranking when image vectors exist."),
    text_weight: float = typer.Option(0.9, min=0.0, max=1.0, help="Weight for text score when image fusion is enabled."),
    image_weight: float = typer.Option(0.1, min=0.0, max=1.0, help="Weight for image score when image fusion is enabled."),
    adaptive_threshold: float = typer.Option(0.66, min=0.0, max=1.0, help="If the text-only top score falls below this, adaptive mode switches to mixed retrieval."),
    interactive: bool = typer.Option(False, "--interactive", "-i", help="Keep the model and search index warm for multiple queries in one session."),
    timings: bool = typer.Option(True, "--timings/--no-timings", help="Include timing metadata in the output."),
) -> None:
    """Run exact top-k search over locally stored embedding vectors."""
    runtime = _load_search_runtime(model_name)
    mode_name = "adaptive" if adaptive else ("mixed" if mixed else ("fused" if image_fusion else "text_only"))

    if interactive:
        startup = runtime["startup_timings_ms"]
        typer.echo(
            json.dumps(
                {
                    "model_name": model_name,
                    "documents": len(runtime["documents"]),
                    "dimensions": int(runtime["matrix"].shape[1]) if runtime["matrix"].size else 0,
                    "mode": mode_name,
                    "startup_timings_ms": startup if timings else None,
                },
                indent=2,
            )
        )
        if query:
            payload = _run_search_query(
                query=query,
                top_k=top_k,
                threshold=threshold,
                model_name=model_name,
                documents=runtime["documents"],
                bookmarks=runtime["bookmarks"],
                matrix=runtime["matrix"],
                mixed_documents=runtime["mixed_documents"],
                mixed_bookmarks=runtime["mixed_bookmarks"],
                mixed_matrix=runtime["mixed_matrix"],
                image_items=runtime["image_items"],
                image_bookmarks=runtime["image_bookmarks"],
                image_matrix=runtime["image_matrix"],
                provider=runtime["provider"],
                mode=mode_name,
                text_weight=text_weight,
                image_weight=image_weight,
                adaptive_threshold=adaptive_threshold,
                include_startup_timings=startup if timings else None,
            )
            if not timings:
                payload.pop("timings_ms", None)
                payload.pop("startup_timings_ms", None)
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))

        while True:
            try:
                prompt_value = input("search> ").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo("")
                break
            if not prompt_value:
                continue
            if prompt_value.lower() in {"exit", "quit", ":q"}:
                break
            payload = _run_search_query(
                query=prompt_value,
                top_k=top_k,
                threshold=threshold,
                model_name=model_name,
                documents=runtime["documents"],
                bookmarks=runtime["bookmarks"],
                matrix=runtime["matrix"],
                mixed_documents=runtime["mixed_documents"],
                mixed_bookmarks=runtime["mixed_bookmarks"],
                mixed_matrix=runtime["mixed_matrix"],
                image_items=runtime["image_items"],
                image_bookmarks=runtime["image_bookmarks"],
                image_matrix=runtime["image_matrix"],
                provider=runtime["provider"],
                mode=mode_name,
                text_weight=text_weight,
                image_weight=image_weight,
                adaptive_threshold=adaptive_threshold,
                include_startup_timings=None,
            )
            if not timings:
                payload.pop("timings_ms", None)
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if not query:
        raise typer.BadParameter("Provide a query or use --interactive.")

    payload = _run_search_query(
        query=query,
        top_k=top_k,
        threshold=threshold,
        model_name=model_name,
        documents=runtime["documents"],
        bookmarks=runtime["bookmarks"],
        matrix=runtime["matrix"],
        mixed_documents=runtime["mixed_documents"],
        mixed_bookmarks=runtime["mixed_bookmarks"],
        mixed_matrix=runtime["mixed_matrix"],
        image_items=runtime["image_items"],
        image_bookmarks=runtime["image_bookmarks"],
        image_matrix=runtime["image_matrix"],
        provider=runtime["provider"],
        mode=mode_name,
        text_weight=text_weight,
        image_weight=image_weight,
        adaptive_threshold=adaptive_threshold,
        include_startup_timings=runtime["startup_timings_ms"] if timings else None,
    )
    if not timings:
        payload.pop("timings_ms", None)
        payload.pop("startup_timings_ms", None)
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


@eval_app.command("init-template")
def eval_init_template_command(
    path: Path = typer.Argument(_default_eval_path(), help="Where to write the editable eval dataset JSON."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
) -> None:
    """Create an editable benchmark dataset template."""
    written_path = write_eval_template(path, force=force)
    typer.echo(
        json.dumps(
            {
                "written": str(written_path),
                "next_step": f"Edit {written_path} and fill in queries + graded labels, then run `uv run lostandfound eval run {written_path}`.",
            },
            indent=2,
        )
    )


@eval_app.command("run")
def eval_run_command(
    path: Path = typer.Argument(_default_eval_path(), help="Eval dataset JSON file."),
    top_k: int = typer.Option(10, min=1, help="Ranking depth to evaluate."),
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="Embedding model used for query vectors and stored indexes."),
    threshold: float = typer.Option(0.65, min=0.0, max=1.0, help="Score threshold used only for confidence labels in per-query output."),
    mode: list[str] = typer.Option(
        ["text_only", "fused"],
        "--mode",
        help="Search mode(s) to evaluate. Repeat the option to compare multiple modes.",
    ),
    text_weight: float = typer.Option(0.9, min=0.0, max=1.0, help="Text score weight for fused mode."),
    image_weight: float = typer.Option(0.1, min=0.0, max=1.0, help="Image score weight for fused mode."),
    adaptive_threshold: float = typer.Option(0.66, min=0.0, max=1.0, help="Adaptive mode switches to mixed retrieval when the text-only top score falls below this."),
    summary_only: bool = typer.Option(False, "--summary-only", help="Only print aggregate metrics and failures."),
    write_report: Path | None = typer.Option(None, "--write-report", help="Optional path to also save the full JSON report."),
) -> None:
    """Run a graded relevance benchmark against the current local index."""
    dataset = load_eval_dataset(path)
    runtime = _load_search_runtime(model_name)
    bookmark_ids = list_bookmark_ids(runtime["paths"].db_path)
    warnings = validate_dataset_against_bookmarks(dataset, bookmark_ids)
    ordered_modes = _normalize_eval_modes(mode)

    report = _run_eval_dataset(
        dataset=dataset,
        runtime=runtime,
        top_k=top_k,
        threshold=threshold,
        ordered_modes=ordered_modes,
        text_weight=text_weight,
        image_weight=image_weight,
        adaptive_threshold=adaptive_threshold,
        embedding_dimensions=None,
        warnings=warnings,
    )
    report["model_name"] = model_name

    if write_report is not None:
        write_report.parent.mkdir(parents=True, exist_ok=True)
        write_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report["report_path"] = str(write_report)

    if summary_only:
        summary_payload = _build_eval_summary_payload(
            report=report,
            model_name=model_name,
            ordered_modes=ordered_modes,
        )
        typer.echo(json.dumps(summary_payload, indent=2, ensure_ascii=False))
        return

    typer.echo(json.dumps(report, indent=2, ensure_ascii=False))


@eval_app.command("sweep-fusion")
def eval_sweep_fusion_command(
    path: Path = typer.Argument(_default_eval_path(), help="Eval dataset JSON file."),
    top_k: int = typer.Option(10, min=1, help="Ranking depth to evaluate."),
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="Embedding model used for query vectors and stored indexes."),
    threshold: float = typer.Option(0.65, min=0.0, max=1.0, help="Score threshold used only for confidence labels in per-query output."),
    image_weight: list[float] = typer.Option(
        [0.05, 0.1, 0.15, 0.2, 0.25],
        "--image-weight",
        min=0.0,
        max=1.0,
        help="Image weights to sweep for fused mode. Repeat the option to compare multiple values.",
    ),
    summary_only: bool = typer.Option(True, "--summary-only/--full", help="Print condensed sweep output by default."),
    write_report: Path | None = typer.Option(None, "--write-report", help="Optional path to save the full JSON sweep report."),
) -> None:
    """Compare fused-search weights against the text-only baseline."""
    dataset = load_eval_dataset(path)
    runtime = _load_search_runtime(model_name)
    bookmark_ids = list_bookmark_ids(runtime["paths"].db_path)
    warnings = validate_dataset_against_bookmarks(dataset, bookmark_ids)

    candidate_image_weights: list[float] = []
    seen_weights: set[float] = set()
    for value in image_weight:
        rounded = round(float(value), 6)
        if rounded in seen_weights:
            continue
        seen_weights.add(rounded)
        candidate_image_weights.append(rounded)

    baseline = _run_eval_dataset(
        dataset=dataset,
        runtime=runtime,
        top_k=top_k,
        threshold=threshold,
        ordered_modes=["text_only"],
        text_weight=1.0,
        image_weight=0.0,
        adaptive_threshold=0.66,
        embedding_dimensions=None,
        warnings=warnings,
    )

    sweeps: list[dict[str, Any]] = []
    for weight in candidate_image_weights:
        text_weight = round(1.0 - weight, 6)
        report = _run_eval_dataset(
            dataset=dataset,
            runtime=runtime,
            top_k=top_k,
            threshold=threshold,
            ordered_modes=["fused"],
            text_weight=text_weight,
            image_weight=weight,
            adaptive_threshold=0.66,
            embedding_dimensions=None,
            warnings=warnings,
        )
        fused_summary = report["summary"]["fused"]
        fused_categories = report["per_category"]["fused"]
        sweeps.append(
            {
                "text_weight": text_weight,
                "image_weight": weight,
                "summary": fused_summary,
                "per_category": fused_categories,
                "failures": report["failures"]["fused"],
            }
        )

    best_by_ndcg = max(sweeps, key=lambda item: item["summary"]["ndcg_at_k"])
    best_by_mrr = max(sweeps, key=lambda item: item["summary"]["mrr_at_k"])
    best_by_visual_ndcg = max(
        sweeps,
        key=lambda item: item["per_category"].get("visual", {}).get("ndcg_at_k", float("-inf")),
    )

    payload = {
        "dataset": baseline["dataset"],
        "model_name": model_name,
        "top_k": top_k,
        "threshold": threshold,
        "startup_timings_ms": runtime["startup_timings_ms"],
        "resource_estimates": _runtime_resource_estimates(runtime),
        "warnings": warnings,
        "baseline_text_only": baseline["summary"]["text_only"],
        "baseline_text_only_timings": baseline["timings"]["text_only"],
        "baseline_text_only_per_category": baseline["per_category"]["text_only"],
        "sweeps": sweeps,
        "best_by_ndcg": {
            "text_weight": best_by_ndcg["text_weight"],
            "image_weight": best_by_ndcg["image_weight"],
            "summary": best_by_ndcg["summary"],
        },
        "best_by_mrr": {
            "text_weight": best_by_mrr["text_weight"],
            "image_weight": best_by_mrr["image_weight"],
            "summary": best_by_mrr["summary"],
        },
        "best_by_visual_ndcg": {
            "text_weight": best_by_visual_ndcg["text_weight"],
            "image_weight": best_by_visual_ndcg["image_weight"],
            "visual_metrics": best_by_visual_ndcg["per_category"].get("visual"),
        },
    }

    if write_report is not None:
        write_report.parent.mkdir(parents=True, exist_ok=True)
        write_report.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        payload["report_path"] = str(write_report)

    if summary_only:
        condensed = {
            "dataset": payload["dataset"],
            "model_name": model_name,
            "top_k": top_k,
            "baseline_text_only": baseline["summary"]["text_only"],
            "baseline_text_only_timings": baseline["timings"]["text_only"],
            "best_by_ndcg": payload["best_by_ndcg"],
            "best_by_mrr": payload["best_by_mrr"],
            "best_by_visual_ndcg": payload["best_by_visual_ndcg"],
            "sweeps": [
                {
                    "text_weight": item["text_weight"],
                    "image_weight": item["image_weight"],
                    "mrr_at_k": item["summary"]["mrr_at_k"],
                    "ndcg_at_k": item["summary"]["ndcg_at_k"],
                    "visual_ndcg_at_k": item["per_category"].get("visual", {}).get("ndcg_at_k"),
                    "failure_count": len(item["failures"]),
                }
                for item in sweeps
            ],
            "report_path": payload.get("report_path"),
        }
        typer.echo(json.dumps(condensed, indent=2, ensure_ascii=False))
        return

    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


@eval_app.command("sweep-dimensions")
def eval_sweep_dimensions_command(
    path: Path = typer.Argument(_default_eval_path(), help="Eval dataset JSON file."),
    top_k: int = typer.Option(10, min=1, help="Ranking depth to evaluate."),
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="Embedding model used for query vectors and stored indexes."),
    threshold: float = typer.Option(0.65, min=0.0, max=1.0, help="Score threshold used only for confidence labels in per-query output."),
    mode: list[str] = typer.Option(
        ["text_only", "adaptive", "mixed"],
        "--mode",
        help="Search mode(s) to evaluate. Repeat the option to compare multiple modes.",
    ),
    dimension: list[int] = typer.Option(
        [2048, 1536, 1024, 768, 512, 256],
        "--dimension",
        min=64,
        help="Embedding dimensions to compare. Repeat the option to provide a custom sweep.",
    ),
    text_weight: float = typer.Option(0.9, min=0.0, max=1.0, help="Text score weight for fused mode if included."),
    image_weight: float = typer.Option(0.1, min=0.0, max=1.0, help="Image score weight for fused mode if included."),
    adaptive_threshold: float = typer.Option(0.66, min=0.0, max=1.0, help="Adaptive mode switches to mixed retrieval when the text-only top score falls below this."),
    summary_only: bool = typer.Option(True, "--summary-only/--full", help="Print condensed sweep output by default."),
    write_report: Path | None = typer.Option(None, "--write-report", help="Optional path to save the full JSON sweep report."),
) -> None:
    """Compare lower embedding dimensions against the current benchmark."""
    dataset = load_eval_dataset(path)
    runtime = _load_search_runtime(model_name)
    bookmark_ids = list_bookmark_ids(runtime["paths"].db_path)
    warnings = validate_dataset_against_bookmarks(dataset, bookmark_ids)
    ordered_modes = _normalize_eval_modes(mode)

    native_dimensions = int(runtime["matrix"].shape[1]) if runtime["matrix"].size else 0
    candidate_dimensions: list[int] = []
    seen_dimensions: set[int] = set()
    for value in sorted((int(v) for v in dimension), reverse=True):
        if value > native_dimensions or value in seen_dimensions:
            continue
        seen_dimensions.add(value)
        candidate_dimensions.append(value)
    if not candidate_dimensions:
        raise typer.BadParameter(
            f"No valid dimensions to evaluate. Current stored vectors are {native_dimensions}-d."
        )

    sweeps: list[dict[str, Any]] = []
    for dims in candidate_dimensions:
        report = _run_eval_dataset(
            dataset=dataset,
            runtime=runtime,
            top_k=top_k,
            threshold=threshold,
            ordered_modes=ordered_modes,
            text_weight=text_weight,
            image_weight=image_weight,
            adaptive_threshold=adaptive_threshold,
            embedding_dimensions=dims,
            warnings=warnings,
        )
        sweeps.append(
            {
                "dimensions": dims,
                "bytes_per_vector": dims * 4,
                "summary": report["summary"],
                "per_category": report["per_category"],
                "failures": report["failures"],
            }
        )

    best_by_mode: dict[str, dict[str, Any]] = {}
    for mode_name in ordered_modes:
        best_by_mode[mode_name] = max(
            sweeps,
            key=lambda item: item["summary"][mode_name]["ndcg_at_k"],
        )

    payload = {
        "dataset": {
            "name": dataset.name,
            "description": dataset.description,
            "query_count": len(dataset.queries),
        },
        "model_name": model_name,
        "top_k": top_k,
        "native_dimensions": native_dimensions,
        "modes": ordered_modes,
        "threshold": threshold,
        "text_weight": text_weight,
        "image_weight": image_weight,
        "adaptive_threshold": adaptive_threshold,
        "startup_timings_ms": runtime["startup_timings_ms"],
        "resource_estimates": _runtime_resource_estimates(runtime),
        "warnings": warnings,
        "best_by_mode": {
            mode_name: {
                "dimensions": item["dimensions"],
                "bytes_per_vector": item["bytes_per_vector"],
                "summary": item["summary"][mode_name],
            }
            for mode_name, item in best_by_mode.items()
        },
        "sweeps": sweeps,
    }

    if write_report is not None:
        write_report.parent.mkdir(parents=True, exist_ok=True)
        write_report.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        payload["report_path"] = str(write_report)

    if summary_only:
        condensed = {
            "dataset": payload["dataset"],
            "model_name": model_name,
            "top_k": top_k,
            "native_dimensions": native_dimensions,
            "modes": ordered_modes,
            "resource_estimates": payload["resource_estimates"],
            "best_by_mode": payload["best_by_mode"],
            "sweeps": [
                {
                    "dimensions": item["dimensions"],
                    "bytes_per_vector": item["bytes_per_vector"],
                    **{
                        f"{mode_name}_mrr_at_k": item["summary"][mode_name]["mrr_at_k"]
                        for mode_name in ordered_modes
                    },
                    **{
                        f"{mode_name}_ndcg_at_k": item["summary"][mode_name]["ndcg_at_k"]
                        for mode_name in ordered_modes
                    },
                }
                for item in sweeps
            ],
            "report_path": payload.get("report_path"),
        }
        typer.echo(json.dumps(condensed, indent=2, ensure_ascii=False))
        return

    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


@app.command("init-db")
def init_db_command() -> None:
    """Initialize the local SQLite database."""
    paths = discover_paths()
    init_db(paths.db_path)
    typer.echo(f"Initialized database at {paths.db_path}")


@app.command("setup")
def setup_command(
    fresh: bool = typer.Option(True, "--fresh/--reuse-db", help="Rotate any existing SQLite DB to a backup before syncing."),
    max_scrolls: int = typer.Option(50, min=1, help="Maximum feed batches/pages to scan in the initial sync."),
    stop_after_repeated_batches: int = typer.Option(3, min=1, help="Stop after this many repeated/no-progress feed batches."),
    browser_name: str | None = typer.Option(None, "--browser", help="Browser to inspect: arc, chromium, chrome, or brave. Defaults to auto-detect."),
    chrome_user_data_dir: str | None = typer.Option(None, help="Chromium user data dir for cookie extraction."),
    chrome_profile_directory: str | None = typer.Option(None, help="Chromium profile directory name. Defaults to auto-detect the logged-in profile."),
) -> None:
    """Prepare local state and immediately run the browserless bookmark sync."""
    paths = discover_paths()
    backup_path = rotate_db_backup(paths.db_path) if fresh else None
    init_db(paths.db_path)
    payload = _run_bookmark_sync(
        max_scrolls=max_scrolls,
        stop_after_repeated_batches=stop_after_repeated_batches,
        browser_name=browser_name,
        chrome_user_data_dir=chrome_user_data_dir,
        chrome_profile_directory=chrome_profile_directory,
    )
    if backup_path is not None:
        payload["backup_db_path"] = str(backup_path)
    typer.echo(json.dumps(payload, indent=2))


@app.command("sync")
def sync_command(
    max_scrolls: int = typer.Option(50, min=1, help="Maximum feed batches/pages to scan in the sync."),
    stop_after_repeated_batches: int = typer.Option(3, min=1, help="Stop after this many repeated/no-progress feed batches."),
    browser_name: str | None = typer.Option(None, "--browser", help="Browser to inspect: arc, chromium, chrome, or brave. Defaults to auto-detect."),
    chrome_user_data_dir: str | None = typer.Option(None, help="Chromium user data dir for cookie extraction."),
    chrome_profile_directory: str | None = typer.Option(None, help="Chromium profile directory name. Defaults to auto-detect the logged-in profile."),
) -> None:
    """Run the browserless bookmark sync."""
    payload = _run_bookmark_sync(
        max_scrolls=max_scrolls,
        stop_after_repeated_batches=stop_after_repeated_batches,
        browser_name=browser_name,
        chrome_user_data_dir=chrome_user_data_dir,
        chrome_profile_directory=chrome_profile_directory,
    )
    typer.echo(json.dumps(payload, indent=2))




@scrape_app.command("bookmarks")
def scrape_bookmarks(
    max_scrolls: int = typer.Option(50, min=1, help="Maximum feed batches/pages to scan in this run."),
    stop_after_repeated_batches: int = typer.Option(3, min=1, help="Stop after this many repeated/no-progress batches."),
    browser_name: str | None = typer.Option(None, "--browser", help="Browser to inspect: arc, chromium, chrome, or brave. Defaults to auto-detect."),
    chrome_user_data_dir: str | None = typer.Option(None, help="Chromium user data dir for cookie extraction."),
    chrome_profile_directory: str | None = typer.Option(None, help="Chromium profile directory name. Defaults to auto-detect the logged-in profile."),
) -> None:
    """Run the browserless bookmarks scraper once."""
    payload = _run_bookmark_sync(
        max_scrolls=max_scrolls,
        stop_after_repeated_batches=stop_after_repeated_batches,
        browser_name=browser_name,
        chrome_user_data_dir=chrome_user_data_dir,
        chrome_profile_directory=chrome_profile_directory,
    )
    typer.echo(json.dumps(payload, indent=2))
