from __future__ import annotations

import json
import math
from time import perf_counter
from typing import Any

import numpy as np
import typer

from .browser import AgentBrowser
from .config import discover_paths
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
    list_embedding_documents,
    list_image_embedding_items,
    list_image_embedding_vector_models,
    list_embedding_vector_models,
    list_bookmarks,
    list_embedding_vectors,
    load_scraper_state,
    rotate_db_backup,
    save_scraper_state,
    start_import,
    upsert_embedding_vector,
    upsert_embedding_document,
    upsert_image_embedding_item,
    upsert_image_embedding_vector,
    upsert_bookmark,
)
from .embedding_docs import build_embedding_document
from .image_embedding_items import build_image_embedding_items
from .embeddings import DEFAULT_EMBED_MODEL, MlxEmbeddingProvider
from .media_cache import cache_remote_image
from .search import exact_image_search, exact_search, fuse_bookmark_hits, load_image_search_index, load_search_index
from .x_bookmarks import XBookmarkScraper, records_to_json

app = typer.Typer(help="Local search and ingestion for X bookmarks.")
browser_app = typer.Typer(help="Utilities for the project-local browser session.")
scrape_app = typer.Typer(help="Scrapers for X bookmark ingestion.")
embed_app = typer.Typer(help="Embedding document preparation and local indexing helpers.")
app.add_typer(browser_app, name="browser")
app.add_typer(scrape_app, name="scrape")
app.add_typer(embed_app, name="embed")


def _limit_or_none(value: int) -> int | None:
    return None if value == 0 else value


def _records_equal(left: Any, right: Any) -> bool:
    return left.model_dump(mode="json") == right.model_dump(mode="json")


def _assert_bookmarks_accessible(browser: AgentBrowser) -> None:
    scraper = XBookmarkScraper(browser)
    scraper.open_bookmarks()
    current_url = browser.get_url()
    if "login" in current_url or "/i/flow/" in current_url:
        raise typer.BadParameter(
            "X bookmarks are not accessible in the attached browser session. Log into x.com first and retry."
        )


def _confidence_label(score: float | None, threshold: float) -> str:
    if score is None:
        return "none"
    if score >= threshold + 0.1:
        return "high"
    if score >= threshold:
        return "medium"
    return "low"


def _load_search_runtime(model_name: str) -> dict[str, Any]:
    paths = discover_paths()
    init_db(paths.db_path)

    index_started = perf_counter()
    documents, bookmarks, matrix = load_search_index(paths.db_path, model_name=model_name)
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


def _run_search_query(
    *,
    query: str,
    top_k: int,
    threshold: float,
    model_name: str,
    documents,
    bookmarks,
    matrix: np.ndarray,
    image_items,
    image_bookmarks,
    image_matrix: np.ndarray,
    provider: MlxEmbeddingProvider,
    use_image_fusion: bool,
    text_weight: float,
    image_weight: float,
    include_startup_timings: dict[str, float] | None = None,
) -> dict[str, Any]:
    embed_started = perf_counter()
    query_vector = provider.embed_query(query)
    query_embed_ms = round((perf_counter() - embed_started) * 1000, 3)

    search_started = perf_counter()
    hits = exact_search(query_vector, documents, bookmarks, matrix, top_k=top_k)
    image_hits = []
    if use_image_fusion and image_matrix.size:
        image_hits = exact_image_search(
            query_vector,
            image_items,
            image_bookmarks,
            image_matrix,
            top_k=max(top_k * 3, top_k),
        )
    exact_search_ms = round((perf_counter() - search_started) * 1000, 3)

    results = []
    if use_image_fusion and image_hits:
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
        "use_image_fusion": use_image_fusion,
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


def _run_bookmark_sync(
    max_scrolls: int,
    scroll_pixels: int,
    stop_after_repeated_batches: int,
    max_status_fetches: int,
    max_article_fetches: int,
) -> dict[str, Any]:
    paths = discover_paths()
    init_db(paths.db_path)
    browser = AgentBrowser(paths)
    _assert_bookmarks_accessible(browser)
    scraper = XBookmarkScraper(browser)
    existing_records = {record.bookmark_id: record for record in list_bookmarks(paths.db_path)}
    previous_state = load_scraper_state(paths.db_path, "x_bookmarks_feed")

    import_id = start_import(
        paths.db_path,
        source="x_bookmarks_feed",
        notes={
            "max_scrolls": max_scrolls,
            "scroll_pixels": scroll_pixels,
            "stop_after_repeated_batches": stop_after_repeated_batches,
            "max_status_fetches": max_status_fetches,
            "max_article_fetches": max_article_fetches,
            "known_before_run": len(existing_records),
            "previous_state": previous_state,
        },
    )

    def persist_batch(records: list, progress) -> None:
        for record in records:
            upsert_bookmark(paths.db_path, record)
        save_scraper_state(
            paths.db_path,
            "x_bookmarks_feed",
            {
                "last_import_id": import_id,
                **progress.to_dict(),
                "total_bookmarks_in_db": count_bookmarks(paths.db_path),
            },
        )

    try:
        changed_records, summary = scraper.scrape_bookmarks_feed(
            existing_records_by_id=existing_records,
            max_scrolls=max_scrolls,
            scroll_pixels=scroll_pixels,
            stop_after_repeated_batches=stop_after_repeated_batches,
            enrich_missing=False,
            max_status_fetches=0,
            on_batch=persist_batch,
        )

        stale_deleted = 0
        if summary.safe_to_delete_unseen and summary.seen_bookmark_ids:
            stale_deleted = delete_bookmarks_not_in(paths.db_path, set(summary.seen_bookmark_ids))

        stored_records = list_bookmarks(paths.db_path)
        deep_updated_records, deep_counts = scraper.deep_enrich_records(
            stored_records,
            status_limit=_limit_or_none(max_status_fetches),
            article_limit=_limit_or_none(max_article_fetches),
        )
        deep_changed = 0
        for before, after in zip(stored_records, deep_updated_records, strict=False):
            if _records_equal(before, after):
                continue
            upsert_bookmark(paths.db_path, after)
            deep_changed += 1

        summary.status_fetches = deep_counts["status_enriched"]
        state_payload = {
            "last_import_id": import_id,
            **summary.to_dict(),
            "deep_status_enriched": deep_counts["status_enriched"],
            "deep_article_enriched": deep_counts["article_enriched"],
            "deep_changed": deep_changed,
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
            "total_bookmarks_in_db": count_bookmarks(paths.db_path),
        }
        save_scraper_state(paths.db_path, "x_bookmarks_feed", failed_payload)
        finish_import(paths.db_path, import_id, "failed", failed_payload)
        raise


@app.command("doctor")
def doctor_command() -> None:
    """Verify browser auth, DB state, and basic bookmarks extraction readiness."""
    paths = discover_paths()
    init_db(paths.db_path)
    browser = AgentBrowser(paths)
    scraper = XBookmarkScraper(browser)
    _assert_bookmarks_accessible(browser)
    current_url = browser.get_url()
    visible_records = scraper.scrape_visible_bookmarks(enrich_missing=False, max_status_fetches=0)
    payload = {
        "db_path": str(paths.db_path),
        "db_exists": paths.db_path.exists(),
        "current_url": current_url,
        "bookmarks_accessible": current_url.startswith("https://x.com/i/bookmarks"),
        "visible_records_detected": len(visible_records),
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
    existing_state = get_embedding_vector_state(paths.db_path, model_name)
    pending = [document for document in documents if existing_state.get(document.document_id) != document.source_hash]
    pending.sort(key=lambda document: len(document.content_text))

    provider = MlxEmbeddingProvider(model_name=model_name)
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
    purge_stale: bool = typer.Option(True, "--purge-stale/--keep-stale", help="Delete stale image vectors for this model."),
) -> None:
    """Download cached bookmark images and generate local vectors for them."""
    paths = discover_paths()
    init_db(paths.db_path)
    all_items = list_image_embedding_items(paths.db_path)
    items = all_items
    if limit:
        items = all_items[:limit]
    existing_state = get_image_embedding_vector_state(paths.db_path, model_name)
    pending = [item for item in items if existing_state.get(item.media_id) != item.source_hash]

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

    provider = MlxEmbeddingProvider(model_name=model_name)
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
    image_fusion: bool = typer.Option(True, "--image-fusion/--text-only", help="Fuse image embedding hits into the final ranking when image vectors exist."),
    text_weight: float = typer.Option(0.75, min=0.0, max=1.0, help="Weight for text score when image fusion is enabled."),
    image_weight: float = typer.Option(0.25, min=0.0, max=1.0, help="Weight for image score when image fusion is enabled."),
    interactive: bool = typer.Option(False, "--interactive", "-i", help="Keep the model and search index warm for multiple queries in one session."),
    timings: bool = typer.Option(True, "--timings/--no-timings", help="Include timing metadata in the output."),
) -> None:
    """Run exact top-k search over locally stored embedding vectors."""
    runtime = _load_search_runtime(model_name)

    if interactive:
        startup = runtime["startup_timings_ms"]
        typer.echo(
            json.dumps(
                {
                    "model_name": model_name,
                    "documents": len(runtime["documents"]),
                    "dimensions": int(runtime["matrix"].shape[1]) if runtime["matrix"].size else 0,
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
                image_items=runtime["image_items"],
                image_bookmarks=runtime["image_bookmarks"],
                image_matrix=runtime["image_matrix"],
                provider=runtime["provider"],
                use_image_fusion=image_fusion,
                text_weight=text_weight,
                image_weight=image_weight,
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
                image_items=runtime["image_items"],
                image_bookmarks=runtime["image_bookmarks"],
                image_matrix=runtime["image_matrix"],
                provider=runtime["provider"],
                use_image_fusion=image_fusion,
                text_weight=text_weight,
                image_weight=image_weight,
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
        image_items=runtime["image_items"],
        image_bookmarks=runtime["image_bookmarks"],
        image_matrix=runtime["image_matrix"],
        provider=runtime["provider"],
        use_image_fusion=image_fusion,
        text_weight=text_weight,
        image_weight=image_weight,
        include_startup_timings=runtime["startup_timings_ms"] if timings else None,
    )
    if not timings:
        payload.pop("timings_ms", None)
        payload.pop("startup_timings_ms", None)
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
    max_scrolls: int = typer.Option(50, min=1, help="Maximum feed batches/pages to scan in the initial shallow pass."),
    stop_after_repeated_batches: int = typer.Option(3, min=1, help="Stop after this many repeated/no-progress feed batches."),
    max_status_fetches: int = typer.Option(0, min=0, help="Maximum deep status-page enrichments. Use 0 for no limit."),
    max_article_fetches: int = typer.Option(0, min=0, help="Maximum X-native article enrichments. Use 0 for no limit."),
) -> None:
    """Prepare local state and immediately run a full shallow+deep bookmark sync."""
    paths = discover_paths()
    backup_path = rotate_db_backup(paths.db_path) if fresh else None
    init_db(paths.db_path)
    browser = AgentBrowser(paths)
    _assert_bookmarks_accessible(browser)
    payload = _run_bookmark_sync(
        max_scrolls=max_scrolls,
        scroll_pixels=1400,
        stop_after_repeated_batches=stop_after_repeated_batches,
        max_status_fetches=max_status_fetches,
        max_article_fetches=max_article_fetches,
    )
    if backup_path is not None:
        payload["backup_db_path"] = str(backup_path)
    typer.echo(json.dumps(payload, indent=2))


@app.command("sync")
def sync_command(
    max_scrolls: int = typer.Option(50, min=1, help="Maximum feed batches/pages to scan in the shallow pass."),
    scroll_pixels: int = typer.Option(1400, min=200, help="Scroll distance per batch when UI scrolling fallback is needed."),
    stop_after_repeated_batches: int = typer.Option(3, min=1, help="Stop after this many repeated/no-progress feed batches."),
    max_status_fetches: int = typer.Option(0, min=0, help="Maximum deep status-page enrichments. Use 0 for no limit."),
    max_article_fetches: int = typer.Option(0, min=0, help="Maximum X-native article enrichments. Use 0 for no limit."),
) -> None:
    """Run a full shallow feed sync followed by a targeted deep enrichment pass."""
    payload = _run_bookmark_sync(
        max_scrolls=max_scrolls,
        scroll_pixels=scroll_pixels,
        stop_after_repeated_batches=stop_after_repeated_batches,
        max_status_fetches=max_status_fetches,
        max_article_fetches=max_article_fetches,
    )
    typer.echo(json.dumps(payload, indent=2))


@browser_app.command("open")
def browser_open(url: str) -> None:
    """Open a URL in the persistent browser session."""
    browser = AgentBrowser(discover_paths())
    typer.echo(browser.open(url))


@browser_app.command("snapshot")
def browser_snapshot(interactive_only: bool = True) -> None:
    """Print the current accessibility snapshot as JSON."""
    browser = AgentBrowser(discover_paths())
    snapshot = browser.snapshot(interactive_only=interactive_only)
    typer.echo(json.dumps(snapshot.model_dump(), indent=2))


@browser_app.command("close")
def browser_close() -> None:
    """Close all project browser sessions."""
    browser = AgentBrowser(discover_paths())
    typer.echo(browser.close_all())


@scrape_app.command("visible-bookmarks")
def scrape_visible_bookmarks(
    enrich_missing: bool = typer.Option(False, help="Open tweet status pages only for incomplete records."),
    max_status_fetches: int = typer.Option(3, min=0, help="Maximum status-page enrichments to perform."),
    persist: bool = typer.Option(False, help="Upsert extracted records into SQLite."),
) -> None:
    """Extract visible bookmarks from the current bookmarks page using a list-first strategy."""
    paths = discover_paths()
    browser = AgentBrowser(paths)
    scraper = XBookmarkScraper(browser)
    records = scraper.scrape_visible_bookmarks(
        enrich_missing=enrich_missing,
        max_status_fetches=max_status_fetches,
    )
    if persist:
        init_db(paths.db_path)
        for record in records:
            upsert_bookmark(paths.db_path, record)
    typer.echo(records_to_json(records))


@scrape_app.command("bookmarks")
def scrape_bookmarks(
    max_scrolls: int = typer.Option(50, min=1, help="Maximum feed batches/pages to scan in this run."),
    scroll_pixels: int = typer.Option(1400, min=200, help="Scroll distance per batch."),
    stop_after_repeated_batches: int = typer.Option(3, min=1, help="Stop after this many repeated/no-progress batches."),
    max_status_fetches: int = typer.Option(0, min=0, help="Maximum deep status-page enrichments. Use 0 for no limit."),
    max_article_fetches: int = typer.Option(0, min=0, help="Maximum X-native article enrichments. Use 0 for no limit."),
) -> None:
    """Run the bookmarks scraper as one shallow feed sync followed by a targeted deep pass."""
    payload = _run_bookmark_sync(
        max_scrolls=max_scrolls,
        scroll_pixels=scroll_pixels,
        stop_after_repeated_batches=stop_after_repeated_batches,
        max_status_fetches=max_status_fetches,
        max_article_fetches=max_article_fetches,
    )
    typer.echo(json.dumps(payload, indent=2))


@scrape_app.command("enrich-bookmarks")
def enrich_bookmarks(
    limit: int = typer.Option(10, min=1, help="Maximum stored bookmarks to enrich from status pages."),
    force: bool = typer.Option(False, help="Re-enrich rows even if they do not currently look incomplete."),
) -> None:
    """Revisit stored bookmarks selectively and enrich only the highest-priority incomplete records."""
    paths = discover_paths()
    init_db(paths.db_path)
    browser = AgentBrowser(paths)
    scraper = XBookmarkScraper(browser)
    records = list_bookmarks(paths.db_path)
    updated_records, enriched_count = scraper.enrich_records(records, limit=limit, force=force)
    for record in updated_records:
        upsert_bookmark(paths.db_path, record)
    typer.echo(
        json.dumps(
            {
                "enriched_count": enriched_count,
                "total_bookmarks_in_db": count_bookmarks(paths.db_path),
            },
            indent=2,
        )
    )


@scrape_app.command("enrich-articles")
def enrich_articles(
    limit: int = typer.Option(10, min=1, help="Maximum stored X-native article bookmarks to enrich."),
) -> None:
    """Fetch full content only for stored X-native article bookmarks."""
    paths = discover_paths()
    init_db(paths.db_path)
    browser = AgentBrowser(paths)
    scraper = XBookmarkScraper(browser)
    records = list_bookmarks(paths.db_path)
    updated_records, enriched_count = scraper.enrich_article_previews(records, limit=limit)
    for record in updated_records:
        upsert_bookmark(paths.db_path, record)
    typer.echo(
        json.dumps(
            {
                "enriched_count": enriched_count,
                "total_bookmarks_in_db": count_bookmarks(paths.db_path),
            },
            indent=2,
        )
    )
