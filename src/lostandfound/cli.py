from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import typer

from .browser import AgentBrowser
from .config import discover_paths
from .db import (
    count_bookmarks,
    count_embedding_documents,
    count_embedding_vectors,
    delete_bookmarks_not_in,
    delete_embedding_documents_not_in,
    delete_embedding_vectors_not_in,
    finish_import,
    get_embedding_document,
    get_embedding_vector_state,
    init_db,
    list_embedding_documents,
    list_bookmarks,
    list_embedding_vectors,
    load_scraper_state,
    rotate_db_backup,
    save_scraper_state,
    start_import,
    upsert_embedding_vector,
    upsert_embedding_document,
    upsert_bookmark,
)
from .embedding_docs import build_embedding_document
from .embeddings import DEFAULT_EMBED_MODEL, MlxEmbeddingProvider
from .search import exact_search, load_search_index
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


@app.command("search")
def search_command(
    query: str,
    top_k: int = typer.Option(10, min=1, help="Maximum number of results to return."),
    model_name: str = typer.Option(DEFAULT_EMBED_MODEL, help="Embedding model used to generate stored vectors."),
) -> None:
    """Run exact top-k search over locally stored embedding vectors."""
    paths = discover_paths()
    init_db(paths.db_path)
    documents, bookmarks, matrix = load_search_index(paths.db_path, model_name=model_name)
    if matrix.size == 0:
        raise typer.BadParameter(
            "No stored vectors found for this model. Run `uv run lostandfound embed generate` first."
        )
    provider = MlxEmbeddingProvider(model_name=model_name)
    query_vector = provider.embed_query(query)
    hits = exact_search(query_vector, documents, bookmarks, matrix, top_k=top_k)
    payload = []
    for hit in hits:
        payload.append(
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
