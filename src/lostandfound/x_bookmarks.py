from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from .browser import AgentBrowser, BrowserError
from .models import ArticlePreview, Author, BookmarkRecord, BrowserSnapshot, Engagement, ExternalLink, MediaItem, QuoteTweet


X_BASE_URL = "https://x.com"
BOOKMARKS_URL = f"{X_BASE_URL}/i/bookmarks"
NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?[KMB]?$", re.IGNORECASE)
STATUS_RE = re.compile(r"(https?://x\.com/[^/]+/status/\d+|/[^/]+/status/\d+)")
DATE_LABEL_RE = re.compile(r"^(?:[A-Z][a-z]{2} \d{1,2}|\d{1,2}:\d{2} [AP]M · [A-Z][a-z]{2} \d{1,2}, \d{4}|\d+ hours ago|\d+ minutes ago|\d+ days ago)$")
FULL_DATE_LABEL_RE = re.compile(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}$")
SHORT_RELATIVE_LABEL_RE = re.compile(r"^\d+[hmd]$")
URL_FRAGMENT_RE = re.compile(r"^(?:https?://)?[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+$")
STATUS_TIMESTAMP_RE = re.compile(r"^\d{1,2}:\d{2} [AP]M · [A-Z][a-z]{2} \d{1,2}, \d{4}$")
METRIC_NOISE_RE = re.compile(r"^[\d.,KMBViews]+$", re.IGNORECASE)
ARTICLE_FOOTER_LINES = {
    "Want to publish your own Article?",
    "Upgrade to Premium",
    "View quotes",
    "Relevant",
    "Show more replies",
}
MEDIA_HOST_RE = re.compile(
    r"^https://(?:pbs\.twimg\.com/(?:media|amplify_video_thumb|ext_tw_video_thumb|tweet_video_thumb)|video\.twimg\.com/)"
)
FEED_BLOCK_PATTERNS = (
    "**pbs.twimg.com/**",
    "**video.twimg.com/**",
    "**abs.twimg.com/sticky/animations/**",
)


@dataclass
class SnapshotNode:
    ref: str
    role: str
    name: str
    indent: int
    parent: str | None = None
    children: list[str] = field(default_factory=list)


@dataclass
class BookmarkImportSummary:
    batches_scanned: int
    unique_seen_this_run: int
    new_persisted: int
    updated_existing: int
    existing_seen: int
    status_fetches: int
    stopped_reason: str
    last_visible_bookmark_id: str | None = None
    crawl_complete: bool = False
    safe_to_delete_unseen: bool = False
    seen_bookmark_ids: list[str] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, int | str | None]:
        return {
            "batches_scanned": self.batches_scanned,
            "unique_seen_this_run": self.unique_seen_this_run,
            "new_persisted": self.new_persisted,
            "updated_existing": self.updated_existing,
            "existing_seen": self.existing_seen,
            "status_fetches": self.status_fetches,
            "stopped_reason": self.stopped_reason,
            "last_visible_bookmark_id": self.last_visible_bookmark_id,
            "crawl_complete": self.crawl_complete,
            "safe_to_delete_unseen": self.safe_to_delete_unseen,
        }


@dataclass
class BookmarkPage:
    records: list[BookmarkRecord]
    next_cursor: str | None
    request_url: str | None = None
    request_headers: dict[str, str] = field(default_factory=dict)


def parse_snapshot_tree(snapshot: BrowserSnapshot) -> dict[str, SnapshotNode]:
    nodes: dict[str, SnapshotNode] = {}
    stack: list[SnapshotNode] = []
    for raw_line in snapshot.snapshot.splitlines():
        match = re.search(r"\[ref=(e\d+)\]", raw_line)
        if not match:
            continue
        ref = match.group(1)
        if ref not in snapshot.refs:
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        while stack and stack[-1].indent >= indent:
            stack.pop()
        meta = snapshot.refs[ref]
        node = SnapshotNode(
            ref=ref,
            role=meta.get("role", ""),
            name=meta.get("name", ""),
            indent=indent,
            parent=stack[-1].ref if stack else None,
        )
        nodes[ref] = node
        if stack:
            nodes[stack[-1].ref].children.append(ref)
        stack.append(node)
    return nodes


def descendants(nodes: dict[str, SnapshotNode], ref: str) -> list[str]:
    order: list[str] = []
    stack = list(reversed(nodes[ref].children))
    while stack:
        child = stack.pop()
        order.append(child)
        stack.extend(reversed(nodes[child].children))
    return order


def parse_count(raw: str) -> int | None:
    value = raw.strip().replace(",", "")
    if not value:
        return None
    multiplier = 1
    if value[-1].upper() in {"K", "M", "B"}:
        suffix = value[-1].upper()
        value = value[:-1]
        multiplier = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[suffix]
    try:
        return int(float(value) * multiplier)
    except ValueError:
        return None


def canonicalize_status_url(url: str | None) -> str | None:
    if not url:
        return None
    candidate = url
    if candidate.startswith("/"):
        candidate = f"{X_BASE_URL}{candidate}"
    match = STATUS_RE.search(candidate)
    if not match:
        return None
    status_url = match.group(1)
    if status_url.startswith("/"):
        status_url = f"{X_BASE_URL}{status_url}"
    return status_url


def extract_tweet_id(status_url: str | None) -> str | None:
    if not status_url:
        return None
    match = re.search(r"/status/(\d+)", status_url)
    return match.group(1) if match else None


def parse_engagement_from_name(name: str) -> Engagement:
    def extract(pattern: str) -> int | None:
        match = re.search(pattern, name, flags=re.IGNORECASE)
        return parse_count(match.group(1)) if match else None

    return Engagement(
        comments=extract(r"([\d.,KMB]+)\s+repl(?:y|ies)"),
        reposts=extract(r"([\d.,KMB]+)\s+reposts?"),
        likes=extract(r"([\d.,KMB]+)\s+likes?"),
        bookmarks=extract(r"([\d.,KMB]+)\s+bookmarks?"),
        views=extract(r"([\d.,KMB]+)\s+views?"),
    )


def parse_article_text(raw_text: str) -> tuple[Author, str | None, list[str], list[str]]:
    lines = [line.strip() for line in raw_text.splitlines()]
    lines = [line for line in lines if line]
    author = Author()
    warnings: list[str] = []

    if lines:
        author.display_name = lines[0]
    if len(lines) > 1 and lines[1].startswith("@"):
        author.handle = lines[1]

    start_index = 0
    if author.display_name:
        start_index += 1
    if author.handle:
        start_index += 1
    if len(lines) > start_index and lines[start_index] == "·":
        start_index += 1

    published_label = None
    if len(lines) > start_index and (
        DATE_LABEL_RE.match(lines[start_index])
        or FULL_DATE_LABEL_RE.match(lines[start_index])
        or SHORT_RELATIVE_LABEL_RE.match(lines[start_index])
    ):
        published_label = lines[start_index]
        start_index += 1

    content_lines = lines[start_index:]
    while content_lines and NUMBER_RE.match(content_lines[-1]):
        content_lines.pop()
    content_lines = _merge_wrapped_url_lines(content_lines)

    cleaned_body: list[str] = []
    skipped_lines = {"Reload", "The media could not be played."}
    footer_break_lines = {"View quotes", "Relevant", "Want to publish your own Article?", "Upgrade to Premium"}
    for line in content_lines:
        if cleaned_body and (STATUS_TIMESTAMP_RE.match(line) or line in footer_break_lines):
            break
        if cleaned_body and "Views" in line and line[0].isdigit():
            break
        if METRIC_NOISE_RE.match(line):
            continue
        if line == "·":
            continue
        if line in skipped_lines:
            if "media_placeholder_visible" not in warnings:
                warnings.append("media_placeholder_visible")
            continue
        cleaned_body.append(line)

    tweet_text = "\n".join(cleaned_body).strip() or None
    return author, tweet_text, warnings, [published_label] if published_label else []


def _merge_wrapped_url_lines(lines: list[str]) -> list[str]:
    merged: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line in {"http://", "https://"}:
            parts = [line]
            index += 1
            while index < len(lines) and URL_FRAGMENT_RE.match(lines[index]) and " " not in lines[index]:
                parts.append(lines[index])
                index += 1
            merged.append("".join(parts))
            continue
        if (
            URL_FRAGMENT_RE.match(line)
            and ("." in line or line.startswith("http"))
            and " " not in line
            and index + 1 < len(lines)
        ):
            parts = [line]
            lookahead = index + 1
            while lookahead < len(lines) and URL_FRAGMENT_RE.match(lines[lookahead]) and " " not in lines[lookahead]:
                parts.append(lines[lookahead])
                lookahead += 1
            if len(parts) > 1:
                merged.append("".join(parts))
                index = lookahead
                continue
        merged.append(line)
        index += 1
    return merged


class XBookmarkScraper:
    def __init__(self, browser: AgentBrowser) -> None:
        self.browser = browser

    def open_bookmarks(self) -> None:
        self.browser.open(BOOKMARKS_URL)
        self.browser.wait(1200)

    def scrape_visible_bookmarks(self, enrich_missing: bool = False, max_status_fetches: int = 3) -> list[BookmarkRecord]:
        api_records = self._extract_bookmark_timeline_records()
        snapshot = self.browser.snapshot(interactive_only=True)
        records = self._merge_records_by_id(api_records, self.extract_from_list_snapshot(snapshot))

        if not enrich_missing:
            return records

        enriched: list[BookmarkRecord] = []
        budget = max_status_fetches
        for record in records:
            if record.needs_status_fetch and budget > 0:
                try:
                    enriched.append(self.enrich_from_status(record))
                    budget -= 1
                except BrowserError as exc:
                    record.extraction_warnings.append(f"status_fetch_failed: {exc}")
                    enriched.append(record)
            else:
                enriched.append(record)
        return enriched

    def enrich_records(
        self,
        records: list[BookmarkRecord],
        limit: int | None = 10,
        force: bool = False,
    ) -> tuple[list[BookmarkRecord], int]:
        updated_records = [self.refresh_record_state(record.model_copy(deep=True)) for record in records]
        if force:
            ranked = [(1, index) for index, _record in enumerate(updated_records)]
        else:
            ranked = sorted(
                ((self.enrichment_priority(record), index) for index, record in enumerate(updated_records)),
                reverse=True,
            )
        enriched_count = 0
        for priority, index in ranked:
            if priority <= 0 or (limit is not None and enriched_count >= limit):
                continue
            try:
                updated_records[index] = self.enrich_from_status(updated_records[index])
                enriched_count += 1
            except BrowserError as exc:
                updated_records[index].extraction_warnings.append(f"status_fetch_failed: {exc}")
        return updated_records, enriched_count

    def deep_enrich_records(
        self,
        records: list[BookmarkRecord],
        status_limit: int | None = None,
        article_limit: int | None = None,
    ) -> tuple[list[BookmarkRecord], dict[str, int]]:
        refreshed_records = [self.refresh_record_state(record.model_copy(deep=True)) for record in records]
        updated_records, status_enriched = self.enrich_records(refreshed_records, limit=status_limit)
        updated_records, article_enriched = self.enrich_article_previews(updated_records, limit=article_limit)
        return updated_records, {
            "status_enriched": status_enriched,
            "article_enriched": article_enriched,
        }

    def refresh_record_state(self, record: BookmarkRecord) -> BookmarkRecord:
        if record.article_preview is None:
            inferred = self._infer_article_preview_from_record(record)
            if inferred is not None:
                record.article_preview = inferred
        record.missing_fields = self._remaining_missing_fields(record)
        record.needs_status_fetch = bool(record.missing_fields)
        return record

    def _infer_article_preview_from_record(self, record: BookmarkRecord) -> ArticlePreview | None:
        for link in record.external_links:
            candidate = link.resolved_url or link.url
            if self._is_x_native_article_url(candidate):
                return ArticlePreview(url=self._normalize_article_url(candidate))
        tweet_text = (record.tweet_text or "").strip()
        if self._is_x_native_article_url(tweet_text):
            return ArticlePreview(url=self._normalize_article_url(tweet_text))
        return None

    def _normalize_article_url(self, url: str | None) -> str | None:
        if not url:
            return None
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme == "http":
            parsed = parsed._replace(scheme="https")
        return urllib.parse.urlunparse(parsed)

    def scrape_bookmarks_feed(
        self,
        existing_records_by_id: dict[str, BookmarkRecord],
        max_scrolls: int = 50,
        scroll_pixels: int = 1400,
        stop_after_repeated_batches: int = 3,
        enrich_missing: bool = False,
        max_status_fetches: int = 3,
        on_batch: Callable[[list[BookmarkRecord], BookmarkImportSummary], None] | None = None,
    ) -> tuple[list[BookmarkRecord], BookmarkImportSummary]:
        self._apply_feed_request_blocking()
        try:
            self.open_bookmarks()
            bookmark_request_ids_seen: set[str] = set()
            initial_page = self._capture_initial_bookmark_page(bookmark_request_ids_seen)
            if initial_page is not None and initial_page.request_url:
                persisted_records, summary = self._scrape_bookmarks_feed_via_api(
                    initial_page=initial_page,
                    existing_records_by_id=existing_records_by_id,
                    max_pages=max_scrolls,
                    stop_after_repeated_batches=stop_after_repeated_batches,
                    on_batch=on_batch,
                )
            else:
                persisted_records, summary = self._scrape_bookmarks_feed_via_scroll(
                    existing_records_by_id=existing_records_by_id,
                    max_scrolls=max_scrolls,
                    scroll_pixels=scroll_pixels,
                    stop_after_repeated_batches=stop_after_repeated_batches,
                    on_batch=on_batch,
                )
        finally:
            self._clear_feed_request_blocking()

        if enrich_missing and max_status_fetches > 0:
            persisted_records, enriched_count = self.enrich_records(persisted_records, limit=max_status_fetches)
            summary.status_fetches += enriched_count
            enriched_records = [record for record in persisted_records if record.source_view == "status"]
            if on_batch is not None and enriched_records:
                progress = BookmarkImportSummary(
                    batches_scanned=summary.batches_scanned,
                    unique_seen_this_run=summary.unique_seen_this_run,
                    new_persisted=summary.new_persisted,
                    updated_existing=summary.updated_existing,
                    existing_seen=summary.existing_seen,
                    status_fetches=summary.status_fetches,
                    stopped_reason="enriched",
                    last_visible_bookmark_id=summary.last_visible_bookmark_id,
                    crawl_complete=summary.crawl_complete,
                    safe_to_delete_unseen=summary.safe_to_delete_unseen,
                    seen_bookmark_ids=summary.seen_bookmark_ids,
                )
                on_batch(enriched_records, progress)
        return persisted_records, summary

    def _scrape_bookmarks_feed_via_api(
        self,
        initial_page: BookmarkPage,
        existing_records_by_id: dict[str, BookmarkRecord],
        max_pages: int,
        stop_after_repeated_batches: int,
        on_batch: Callable[[list[BookmarkRecord], BookmarkImportSummary], None] | None,
    ) -> tuple[list[BookmarkRecord], BookmarkImportSummary]:
        session_seen_ids: set[str] = set()
        changed_records: list[BookmarkRecord] = []
        new_persisted = 0
        updated_existing = 0
        existing_seen = 0
        no_new_batches = 0
        last_visible_bookmark_id: str | None = None
        stopped_reason = "max_pages"
        current_page = initial_page
        next_cursor = initial_page.next_cursor
        request_url = initial_page.request_url
        request_headers = initial_page.request_headers
        batches_scanned = 0
        seen_cursors: set[str] = set()
        seen_page_keys: set[tuple[str, ...]] = set()
        crawl_complete = False
        safe_to_delete_unseen = False

        for batch_index in range(max_pages):
            batches_scanned = batch_index + 1
            records = current_page.records
            if records:
                last_visible_bookmark_id = records[-1].bookmark_id
                page_key = self._page_key(records)
                if page_key in seen_page_keys:
                    stopped_reason = "repeated_page"
                    crawl_complete = True
                    safe_to_delete_unseen = True
                    break
                seen_page_keys.add(page_key)

            fresh_batch: list[BookmarkRecord] = []
            for record in records:
                if record.bookmark_id in session_seen_ids:
                    continue
                session_seen_ids.add(record.bookmark_id)
                fresh_batch.append(record)

            records_to_upsert_this_batch: list[BookmarkRecord] = []
            new_records_this_batch = 0
            for record in fresh_batch:
                existing = existing_records_by_id.get(record.bookmark_id)
                if existing is None:
                    changed_records.append(record)
                    records_to_upsert_this_batch.append(record)
                    existing_records_by_id[record.bookmark_id] = record
                    new_persisted += 1
                    new_records_this_batch += 1
                    continue
                existing_seen += 1
                merged = self._merge_bookmark_record(record, existing)
                if not self._records_equal(existing, merged):
                    changed_records.append(merged)
                    records_to_upsert_this_batch.append(merged)
                    existing_records_by_id[record.bookmark_id] = merged
                    updated_existing += 1
                    new_records_this_batch += 1
                else:
                    existing_records_by_id[record.bookmark_id] = existing

            if new_records_this_batch == 0:
                no_new_batches += 1
            else:
                no_new_batches = 0

            if on_batch is not None and records_to_upsert_this_batch:
                progress = BookmarkImportSummary(
                    batches_scanned=batches_scanned,
                    unique_seen_this_run=len(session_seen_ids),
                    new_persisted=new_persisted,
                    updated_existing=updated_existing,
                    existing_seen=existing_seen,
                    status_fetches=0,
                    stopped_reason="running",
                    last_visible_bookmark_id=last_visible_bookmark_id,
                    crawl_complete=False,
                    safe_to_delete_unseen=False,
                    seen_bookmark_ids=sorted(session_seen_ids),
                )
                on_batch(records_to_upsert_this_batch, progress)

            if no_new_batches >= stop_after_repeated_batches:
                stopped_reason = "no_new_pages"
                break

            if batch_index >= max_pages - 1:
                break
            if not next_cursor or not request_url:
                stopped_reason = "timeline_end"
                crawl_complete = True
                safe_to_delete_unseen = True
                break
            if next_cursor in seen_cursors:
                stopped_reason = "repeated_cursor"
                crawl_complete = True
                safe_to_delete_unseen = True
                break
            seen_cursors.add(next_cursor)

            try:
                current_page = self._fetch_next_bookmark_page(request_url, request_headers, next_cursor)
            except BrowserError:
                stopped_reason = "api_fetch_failed"
                break
            next_cursor = current_page.next_cursor

        summary = BookmarkImportSummary(
            batches_scanned=batches_scanned,
            unique_seen_this_run=len(session_seen_ids),
            new_persisted=new_persisted,
            updated_existing=updated_existing,
            existing_seen=existing_seen,
            status_fetches=0,
            stopped_reason=stopped_reason,
            last_visible_bookmark_id=last_visible_bookmark_id,
            crawl_complete=crawl_complete,
            safe_to_delete_unseen=safe_to_delete_unseen,
            seen_bookmark_ids=sorted(session_seen_ids),
        )
        return changed_records, summary

    def _scrape_bookmarks_feed_via_scroll(
        self,
        existing_records_by_id: dict[str, BookmarkRecord],
        max_scrolls: int,
        scroll_pixels: int,
        stop_after_repeated_batches: int,
        on_batch: Callable[[list[BookmarkRecord], BookmarkImportSummary], None] | None,
    ) -> tuple[list[BookmarkRecord], BookmarkImportSummary]:
        bookmark_request_ids_seen: set[str] = set()
        session_seen_ids: set[str] = set()
        changed_records: list[BookmarkRecord] = []
        new_persisted = 0
        updated_existing = 0
        existing_seen = 0
        no_new_batches = 0
        last_visible_bookmark_id: str | None = None
        stopped_reason = "max_scrolls"
        batches_scanned = 0

        for batch_index in range(max_scrolls):
            batches_scanned = batch_index + 1
            snapshot = self.browser.snapshot(interactive_only=True)
            api_records = self._extract_bookmark_timeline_records(bookmark_request_ids_seen)
            records = self._merge_records_by_id(api_records, self.extract_from_list_snapshot(snapshot))
            if records:
                last_visible_bookmark_id = records[-1].bookmark_id

            fresh_batch: list[BookmarkRecord] = []
            for record in records:
                if record.bookmark_id in session_seen_ids:
                    continue
                session_seen_ids.add(record.bookmark_id)
                fresh_batch.append(record)

            new_records_this_batch: list[BookmarkRecord] = []
            for record in fresh_batch:
                existing = existing_records_by_id.get(record.bookmark_id)
                if existing is None:
                    changed_records.append(record)
                    new_records_this_batch.append(record)
                    existing_records_by_id[record.bookmark_id] = record
                    new_persisted += 1
                    continue
                existing_seen += 1
                merged = self._merge_bookmark_record(record, existing)
                if not self._records_equal(existing, merged):
                    changed_records.append(merged)
                    new_records_this_batch.append(merged)
                    existing_records_by_id[record.bookmark_id] = merged
                    updated_existing += 1
                    continue
                else:
                    existing_records_by_id[record.bookmark_id] = existing

            if not new_records_this_batch:
                no_new_batches += 1
            else:
                no_new_batches = 0

            if on_batch is not None and new_records_this_batch:
                progress = BookmarkImportSummary(
                    batches_scanned=batches_scanned,
                    unique_seen_this_run=len(session_seen_ids),
                    new_persisted=new_persisted,
                    updated_existing=updated_existing,
                    existing_seen=existing_seen,
                    status_fetches=0,
                    stopped_reason="running",
                    last_visible_bookmark_id=last_visible_bookmark_id,
                    crawl_complete=False,
                    safe_to_delete_unseen=False,
                    seen_bookmark_ids=sorted(session_seen_ids),
                )
                on_batch(new_records_this_batch, progress)

            if no_new_batches >= stop_after_repeated_batches:
                stopped_reason = "no_new_pages"
                break

            if batch_index < max_scrolls - 1:
                self.browser.scroll("down", scroll_pixels)
                self.browser.wait(1200)

        summary = BookmarkImportSummary(
            batches_scanned=batches_scanned,
            unique_seen_this_run=len(session_seen_ids),
            new_persisted=new_persisted,
            updated_existing=updated_existing,
            existing_seen=existing_seen,
            status_fetches=0,
            stopped_reason=stopped_reason,
            last_visible_bookmark_id=last_visible_bookmark_id,
            crawl_complete=False,
            safe_to_delete_unseen=False,
            seen_bookmark_ids=sorted(session_seen_ids),
        )
        return changed_records, summary

    def _merge_records_by_id(
        self,
        primary: list[BookmarkRecord],
        fallback: list[BookmarkRecord],
    ) -> list[BookmarkRecord]:
        merged: dict[str, BookmarkRecord] = {}
        ordered_ids: list[str] = []
        for record in fallback + primary:
            if record.bookmark_id not in ordered_ids:
                ordered_ids.append(record.bookmark_id)
            existing = merged.get(record.bookmark_id)
            if existing is None:
                merged[record.bookmark_id] = record
            else:
                merged[record.bookmark_id] = self._merge_bookmark_record(record, existing)
        return [merged[bookmark_id] for bookmark_id in ordered_ids]

    def _prefer_record(self, candidate: BookmarkRecord, current: BookmarkRecord) -> BookmarkRecord:
        candidate_score = self._record_completeness_score(candidate)
        current_score = self._record_completeness_score(current)
        return candidate if candidate_score >= current_score else current

    def _merge_bookmark_record(self, candidate: BookmarkRecord, current: BookmarkRecord) -> BookmarkRecord:
        preferred = self._prefer_record(candidate, current)
        fallback = current if preferred is candidate else candidate

        merged = fallback.model_copy(deep=True)
        merged.schema_version = max(candidate.schema_version, current.schema_version)
        merged.bookmark_id = preferred.bookmark_id
        merged.tweet_id = preferred.tweet_id or fallback.tweet_id
        merged.tweet_url = preferred.tweet_url or fallback.tweet_url
        merged.published_at = preferred.published_at or fallback.published_at
        merged.author = self._merge_author(candidate.author, current.author)
        merged.tweet_text = preferred.tweet_text or fallback.tweet_text
        merged.tweet_full_text_expanded = preferred.tweet_full_text_expanded or fallback.tweet_full_text_expanded
        merged.quote_tweet = self._merge_quote_tweet(candidate.quote_tweet, current.quote_tweet)
        merged.article_preview = self._merge_article_preview(candidate.article_preview, current.article_preview)
        merged.external_links = self._prefer_links(candidate.external_links, current.external_links)
        merged.media = self._prefer_media(candidate.media, current.media)
        merged.engagement = self._merge_engagement(candidate.engagement, current.engagement)
        merged.scraped_at = preferred.scraped_at or fallback.scraped_at
        merged.source_view = "status" if "status" in {candidate.source_view, current.source_view} else "list"
        merged.extraction_warnings = list(dict.fromkeys(current.extraction_warnings + candidate.extraction_warnings))
        merged.missing_fields = self._merge_missing_fields(candidate, current, merged)
        merged.needs_status_fetch = bool(merged.missing_fields)
        return self.refresh_record_state(merged)

    def _merge_author(self, candidate: Author, current: Author) -> Author:
        return Author(
            display_name=candidate.display_name or current.display_name,
            handle=candidate.handle or current.handle,
            is_verified=candidate.is_verified if candidate.is_verified is not None else current.is_verified,
        )

    def _merge_engagement(self, candidate: Engagement, current: Engagement) -> Engagement:
        return Engagement(
            comments=candidate.comments if candidate.comments is not None else current.comments,
            reposts=candidate.reposts if candidate.reposts is not None else current.reposts,
            likes=candidate.likes if candidate.likes is not None else current.likes,
            bookmarks=candidate.bookmarks if candidate.bookmarks is not None else current.bookmarks,
            views=candidate.views if candidate.views is not None else current.views,
        )

    def _merge_quote_tweet(self, candidate: QuoteTweet | None, current: QuoteTweet | None) -> QuoteTweet | None:
        if candidate is None:
            return current
        if current is None:
            return candidate
        return QuoteTweet(
            tweet_id=candidate.tweet_id or current.tweet_id,
            url=candidate.url or current.url,
            author=self._merge_author(candidate.author, current.author),
            text=candidate.text or current.text,
            media=self._prefer_media(candidate.media, current.media),
        )

    def _merge_article_preview(
        self,
        candidate: ArticlePreview | None,
        current: ArticlePreview | None,
    ) -> ArticlePreview | None:
        if candidate is None:
            return current
        if current is None:
            return candidate
        return ArticlePreview(
            title=candidate.title or current.title,
            subtitle=candidate.subtitle or current.subtitle,
            url=candidate.url or current.url,
            full_content=candidate.full_content or current.full_content,
        )

    def _prefer_links(self, candidate: list[ExternalLink], current: list[ExternalLink]) -> list[ExternalLink]:
        if self._links_score(candidate) >= self._links_score(current):
            return candidate
        return current

    def _prefer_media(self, candidate: list[MediaItem], current: list[MediaItem]) -> list[MediaItem]:
        if self._media_score(candidate) >= self._media_score(current):
            return candidate
        return current

    def _links_score(self, links: list[ExternalLink]) -> int:
        return sum(10 + (5 if link.resolved_url else 0) for link in links)

    def _media_score(self, media: list[MediaItem]) -> int:
        score = 0
        for item in media:
            score += 10
            if item.url:
                score += 10
            if item.preview_url:
                score += 5
            if item.duration_ms:
                score += 2
        return score

    def _merge_missing_fields(
        self,
        candidate: BookmarkRecord,
        current: BookmarkRecord,
        merged: BookmarkRecord,
    ) -> list[str]:
        requested = list(dict.fromkeys(current.missing_fields + candidate.missing_fields))
        remaining: list[str] = []
        for field_name in requested:
            if self._field_missing(merged, field_name):
                remaining.append(field_name)
        return remaining

    def _records_equal(self, left: BookmarkRecord, right: BookmarkRecord) -> bool:
        return left.model_dump(mode="json") == right.model_dump(mode="json")

    def _page_key(self, records: list[BookmarkRecord]) -> tuple[str, ...]:
        if not records:
            return ()
        if len(records) <= 4:
            return tuple(record.bookmark_id for record in records)
        return tuple(record.bookmark_id for record in records[:2] + records[-2:])

    def _record_completeness_score(self, record: BookmarkRecord) -> int:
        score = 0
        if record.tweet_text:
            score += 40
        if record.tweet_url:
            score += 20
        if record.published_at:
            score += 10
        score += len(record.external_links) * 5
        score += len(record.media) * 10
        score += 50 - (len(record.missing_fields) * 10)
        if record.quote_tweet:
            score += 20
            score += len(record.quote_tweet.media) * 10
        if record.article_preview:
            score += 20
        if record.source_view == "status":
            score += 5
        return score

    def _apply_feed_request_blocking(self) -> None:
        for pattern in FEED_BLOCK_PATTERNS:
            try:
                self.browser.route_abort(pattern)
            except BrowserError:
                continue

    def _clear_feed_request_blocking(self) -> None:
        try:
            self.browser.clear_routes()
        except BrowserError:
            pass

    def _capture_initial_bookmark_page(self, seen_request_ids: set[str]) -> BookmarkPage | None:
        for _ in range(4):
            pages = self._extract_bookmark_pages_from_network(seen_request_ids)
            if pages:
                return pages[-1]
            self.browser.wait(800)
        return None

    def _fetch_next_bookmark_page(
        self,
        request_url: str,
        request_headers: dict[str, str],
        cursor: str,
    ) -> BookmarkPage:
        next_url = self._bookmarks_request_url_with_cursor(request_url, cursor)
        payload = self.browser.fetch_json(next_url, headers=request_headers)
        return self._bookmark_page_from_payload(payload, next_url, request_headers)

    def extract_from_list_snapshot(self, snapshot: BrowserSnapshot) -> list[BookmarkRecord]:
        nodes = parse_snapshot_tree(snapshot)
        articles = [
            node for node in nodes.values()
            if node.role == "article" and self._has_bookmarked_descendant(snapshot, nodes, node.ref)
        ]
        records: list[BookmarkRecord] = []
        for article in articles:
            records.append(self._extract_article(snapshot, nodes, article.ref))
        return records

    def enrich_from_status(self, record: BookmarkRecord) -> BookmarkRecord:
        if not record.tweet_url:
            return record

        try:
            self.browser.clear_network_requests()
        except BrowserError:
            pass
        self.browser.open(record.tweet_url)
        self.browser.wait(1500)
        api_applied = self._apply_status_api_data(record)
        if not api_applied or self._needs_dom_status_fallback(record):
            snapshot = self.browser.snapshot(interactive_only=True)
            nodes = parse_snapshot_tree(snapshot)
            articles = [node for node in nodes.values() if node.role == "article"]
            if not articles:
                record.extraction_warnings.append("status_article_not_found")
                return record

            top_article = articles[0]
            article_text = self.browser.get_text(f"@{top_article.ref}")
            _, tweet_text, warnings, _ = parse_article_text(article_text)
            if tweet_text and not record.tweet_text:
                record.tweet_full_text_expanded = tweet_text
                record.tweet_text = tweet_text

            descendant_refs = descendants(nodes, top_article.ref)
            link_refs = [ref for ref in descendant_refs if snapshot.refs.get(ref, {}).get("role") == "link"]
            status_links = self._collect_external_links(snapshot, link_refs)
            if status_links and not record.external_links:
                record.external_links = status_links
            status_media = self._collect_media(snapshot, link_refs, snapshot.refs[top_article.ref].get("name", ""))
            if status_media and not record.media:
                record.media = status_media
            dom_media = self._extract_status_media(record)
            if dom_media:
                record.media = dom_media
            for ref in descendant_refs:
                meta = snapshot.refs.get(ref, {})
                name = meta.get("name", "")
                role = meta.get("role", "")
                if role == "link" and re.match(r"^\d{1,2}:\d{2} [AP]M · [A-Z][a-z]{2} \d{1,2}, \d{4}$", name):
                    record.published_at = name
                if role == "button" and "Bookmarks" in name:
                    match = re.search(r"([\d.,KMB]+)\s+Bookmarks", name, flags=re.IGNORECASE)
                    if match:
                        record.engagement.bookmarks = parse_count(match.group(1))

            for warning in warnings:
                if warning not in record.extraction_warnings:
                    record.extraction_warnings.append(warning)

        record.source_view = "status"
        record.missing_fields = self._remaining_missing_fields(record)
        record.needs_status_fetch = bool(record.missing_fields)
        return record

    def _extract_article(self, snapshot: BrowserSnapshot, nodes: dict[str, SnapshotNode], article_ref: str) -> BookmarkRecord:
        article = snapshot.refs[article_ref]
        article_name = article.get("name", "")
        raw_text = self.browser.get_text(f"@{article_ref}")
        author, tweet_text, warnings, published_labels = parse_article_text(raw_text)
        author.is_verified = "Verified account" in article_name
        descendant_refs = descendants(nodes, article_ref)

        link_refs = [
            ref for ref in descendant_refs
            if snapshot.refs.get(ref, {}).get("role") == "link"
        ]
        status_url = self._find_status_url(snapshot, link_refs)
        tweet_id = extract_tweet_id(status_url)

        external_links = self._collect_external_links(snapshot, link_refs)
        media = self._collect_media(snapshot, link_refs, article_name)
        engagement = parse_engagement_from_name(article_name)
        missing_fields = self._detect_missing_fields(snapshot, descendant_refs, article_name, tweet_text, status_url)

        record = BookmarkRecord(
            bookmark_id=tweet_id or f"list:{article_ref}",
            tweet_id=tweet_id,
            tweet_url=status_url,
            published_at=published_labels[0] if published_labels else None,
            author=author,
            tweet_text=tweet_text,
            external_links=external_links,
            media=media,
            engagement=engagement,
            scraped_at=datetime.now(timezone.utc).isoformat(),
            source_view="list",
            needs_status_fetch=bool(missing_fields),
            missing_fields=missing_fields,
            extraction_warnings=warnings,
        )
        return record

    def _has_bookmarked_descendant(self, snapshot: BrowserSnapshot, nodes: dict[str, SnapshotNode], article_ref: str) -> bool:
        for ref in descendants(nodes, article_ref):
            meta = snapshot.refs.get(ref, {})
            if meta.get("role") == "button" and "Bookmarked" in meta.get("name", ""):
                return True
        return False

    def _find_status_url(self, snapshot: BrowserSnapshot, link_refs: list[str]) -> str | None:
        candidates: list[str] = []
        for ref in link_refs:
            name = snapshot.refs.get(ref, {}).get("name", "")
            if not (
                DATE_LABEL_RE.match(name)
                or name == "Image"
                or "View post analytics" in name
            ):
                continue
            try:
                href = self.browser.get_attr(f"@{ref}", "href")
            except BrowserError:
                continue
            if not href:
                continue
            if "/analytics" in href or "/photo/" in href or "/status/" in href:
                candidates.append(href)
        for candidate in candidates:
            status_url = canonicalize_status_url(candidate)
            if status_url:
                return status_url
        return None

    def _collect_external_links(self, snapshot: BrowserSnapshot, link_refs: list[str]) -> list[ExternalLink]:
        links: list[ExternalLink] = []
        for ref in link_refs:
            meta = snapshot.refs.get(ref, {})
            name = meta.get("name", "")
            if (
                not name
                or name.startswith("@")
                or name.startswith("#")
                or name == "Image"
                or "Verified account" in name
                or "View post analytics" in name
                or name == "From github.com"
                or name == "From bsc.news"
                or DATE_LABEL_RE.match(name)
            ):
                continue
            if "." not in name and "/" not in name and not name.startswith("From "):
                continue
            try:
                href = self.browser.get_attr(f"@{ref}", "href")
            except BrowserError:
                continue
            if not href or "/status/" in href or href.startswith("/search"):
                continue
            absolute_url = href if href.startswith("http") else f"{X_BASE_URL}{href}"
            if absolute_url.startswith(f"{X_BASE_URL}/") and "/status/" not in absolute_url:
                continue
            resolved = self._resolve_external_url(absolute_url)
            links.append(
                ExternalLink(
                    display_text=name,
                    url=absolute_url,
                    resolved_url=resolved,
                )
            )
        deduped: list[ExternalLink] = []
        seen: set[tuple[str | None, str | None]] = set()
        for link in links:
            key = (link.url, link.resolved_url)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(link)
        return deduped

    def _collect_media(self, snapshot: BrowserSnapshot, link_refs: list[str], article_name: str) -> list[MediaItem]:
        media: list[MediaItem] = []
        for ref in link_refs:
            meta = snapshot.refs.get(ref, {})
            if meta.get("name") != "Image":
                continue
            try:
                href = self.browser.get_attr(f"@{ref}", "href")
            except BrowserError:
                href = None
            media.append(MediaItem(kind="image", preview_url=canonicalize_status_url(href) or href))
        if "The media could not be played. Reload" in article_name:
            media.append(MediaItem(kind="video"))
        return media

    def _extract_status_media(self, record: BookmarkRecord) -> list[MediaItem]:
        script = """
(() => {
  const isMediaUrl = (value) => typeof value === 'string' && (
    value.startsWith('https://pbs.twimg.com/media/') ||
    value.startsWith('https://pbs.twimg.com/amplify_video_thumb/') ||
    value.startsWith('https://pbs.twimg.com/ext_tw_video_thumb/') ||
    value.startsWith('https://pbs.twimg.com/tweet_video_thumb/') ||
    value.startsWith('https://video.twimg.com/')
  );
  const articles = [...document.querySelectorAll('article')];
  const candidates = articles.map((article, idx) => {
    const text = article.innerText || '';
    const media = [...article.querySelectorAll('img,video,source')].map((el, mediaIndex) => {
      const src = el.getAttribute('src') || el.currentSrc || null;
      const poster = el.getAttribute('poster') || null;
      return {
        mediaIndex,
        tag: el.tagName,
        src,
        currentSrc: el.currentSrc || null,
        poster,
        alt: el.getAttribute('alt'),
        aria: el.getAttribute('aria-label')
      };
    }).filter((item) => isMediaUrl(item.src) || isMediaUrl(item.poster));
    return { idx, text, media };
  }).filter((item) => item.media.length > 0);
  return JSON.stringify(candidates);
})()
"""
        try:
            raw = self.browser.eval(script)
        except BrowserError:
            return []
        if not raw:
            return []
        try:
            candidates = json.loads(json.loads(raw))
        except json.JSONDecodeError:
            return []
        candidate = self._select_status_media_candidate(record, candidates)
        if not candidate:
            return []
        return self._media_items_from_candidate(candidate["media"])

    def _extract_bookmark_timeline_records(self, seen_request_ids: set[str] | None = None) -> list[BookmarkRecord]:
        pages = self._extract_bookmark_pages_from_network(seen_request_ids)
        records: list[BookmarkRecord] = []
        for page in pages:
            records.extend(page.records)
        deduped: dict[str, BookmarkRecord] = {}
        for record in records:
            existing = deduped.get(record.bookmark_id)
            if existing is None:
                deduped[record.bookmark_id] = record
            else:
                deduped[record.bookmark_id] = self._prefer_record(record, existing)
        return list(deduped.values())

    def _extract_bookmark_pages_from_network(self, seen_request_ids: set[str] | None = None) -> list[BookmarkPage]:
        try:
            requests = self.browser.network_requests(resource_types="xhr")
        except BrowserError:
            return []

        pages: list[BookmarkPage] = []
        for request in requests:
            request_id = request.get("requestId")
            url = request.get("url", "")
            if "/Bookmarks?" not in url:
                continue
            if seen_request_ids is not None:
                if request_id in seen_request_ids:
                    continue
                seen_request_ids.add(request_id)
            page = self._bookmark_page_from_request(request)
            if page is not None:
                pages.append(page)
        return pages

    def _bookmark_page_from_request(self, request: dict[str, Any]) -> BookmarkPage | None:
        request_id = request.get("requestId")
        if not request_id:
            return None
        detail = self.browser.network_request_detail(request_id)
        response_body = detail.get("responseBody")
        if not response_body:
            return None
        try:
            payload = json.loads(response_body)
        except json.JSONDecodeError:
            return None
        return self._bookmark_page_from_payload(
            payload,
            detail.get("url") or request.get("url"),
            self._bookmark_request_headers(detail.get("headers") or request.get("headers") or {}),
        )

    def _bookmark_page_from_payload(
        self,
        payload: dict[str, Any],
        request_url: str | None,
        request_headers: dict[str, str],
    ) -> BookmarkPage:
        timeline = payload.get("data", {}).get("bookmark_timeline_v2", {}).get("timeline", {})
        records: list[BookmarkRecord] = []
        next_cursor: str | None = None
        for instruction in timeline.get("instructions", []):
            for entry in instruction.get("entries", []):
                content = entry.get("content", {})
                if content.get("__typename") == "TimelineTimelineCursor" and content.get("cursorType") == "Bottom":
                    next_cursor = content.get("value")
                records.extend(self._records_from_timeline_entry(entry))
        return BookmarkPage(
            records=records,
            next_cursor=next_cursor,
            request_url=request_url,
            request_headers=request_headers,
        )

    def _bookmark_request_headers(self, headers: dict[str, str]) -> dict[str, str]:
        allowed = (
            "authorization",
            "x-client-transaction-id",
            "x-csrf-token",
            "x-twitter-active-user",
            "x-twitter-auth-type",
            "x-twitter-client-language",
        )
        filtered: dict[str, str] = {}
        for key, value in headers.items():
            lower = key.lower()
            if lower in allowed and value:
                filtered[lower] = value
        return filtered

    def _bookmarks_request_url_with_cursor(self, request_url: str, cursor: str) -> str:
        parts = urllib.parse.urlsplit(request_url)
        query = urllib.parse.parse_qs(parts.query, keep_blank_values=True)
        variables_raw = query.get("variables", ["{}"])[0]
        variables = json.loads(urllib.parse.unquote(variables_raw))
        variables["cursor"] = cursor
        query["variables"] = [json.dumps(variables, separators=(",", ":"))]
        rebuilt_query = urllib.parse.urlencode(query, doseq=True)
        return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, rebuilt_query, parts.fragment))

    def _records_from_timeline_entry(self, entry: dict[str, Any]) -> list[BookmarkRecord]:
        records: list[BookmarkRecord] = []
        content = entry.get("content", {})

        tweet = self._unwrap_tweet_result(content.get("itemContent", {}).get("tweet_results", {}).get("result"))
        if tweet:
            record = self._record_from_tweet_result(tweet)
            if record:
                records.append(record)

        for module_item in content.get("items", []):
            tweet = self._unwrap_tweet_result(
                module_item.get("item", {}).get("itemContent", {}).get("tweet_results", {}).get("result")
            )
            if tweet:
                record = self._record_from_tweet_result(tweet)
                if record:
                    records.append(record)
        return records

    def _record_from_tweet_result(self, tweet: dict[str, Any]) -> BookmarkRecord | None:
        tweet_id = tweet.get("rest_id")
        if not tweet_id:
            return None

        author = self._author_from_tweet(tweet)
        tweet_url = self._tweet_url_from_result(tweet, author)
        tweet_text = self._tweet_text_from_result(tweet)
        external_links = self._external_links_from_tweet(tweet)
        media = self._media_from_tweet(tweet)
        quote_tweet = self._quote_tweet_from_tweet(tweet)
        article_preview = self._article_preview_from_tweet(tweet, external_links)
        missing_fields = self._missing_fields_from_tweet(
            tweet=tweet,
            tweet_url=tweet_url,
            tweet_text=tweet_text,
            media=media,
            quote_tweet=quote_tweet,
            article_preview=article_preview,
        )

        return BookmarkRecord(
            bookmark_id=str(tweet_id),
            tweet_id=str(tweet_id),
            tweet_url=tweet_url,
            published_at=self._published_at_from_tweet(tweet),
            author=author,
            tweet_text=tweet_text,
            tweet_full_text_expanded=tweet_text,
            quote_tweet=quote_tweet,
            article_preview=article_preview,
            external_links=external_links,
            media=media,
            engagement=self._engagement_from_tweet(tweet),
            scraped_at=datetime.now(timezone.utc).isoformat(),
            source_view="list",
            needs_status_fetch=bool(missing_fields),
            missing_fields=missing_fields,
            extraction_warnings=[],
        )

    def _apply_status_api_data(self, record: BookmarkRecord) -> bool:
        tweet = self._fetch_status_tweet_result(record.tweet_id)
        if not tweet:
            return False

        author = self._author_from_tweet(tweet)
        if author.display_name:
            record.author.display_name = author.display_name
        if author.handle:
            record.author.handle = author.handle
        if author.is_verified is not None:
            record.author.is_verified = author.is_verified

        tweet_text = self._tweet_text_from_result(tweet)
        if tweet_text:
            record.tweet_text = tweet_text
            record.tweet_full_text_expanded = tweet_text

        record.published_at = self._published_at_from_tweet(tweet) or record.published_at
        record.engagement = self._engagement_from_tweet(tweet, existing=record.engagement)

        external_links = self._external_links_from_tweet(tweet)
        if external_links:
            record.external_links = external_links

        media = self._media_from_tweet(tweet)
        if media:
            record.media = media

        quote_tweet = self._quote_tweet_from_tweet(tweet)
        if quote_tweet is not None:
            record.quote_tweet = quote_tweet

        article_preview = self._article_preview_from_tweet(tweet, record.external_links)
        if article_preview is not None:
            record.article_preview = article_preview

        return True

    def _fetch_status_tweet_result(self, tweet_id: str | None) -> dict[str, Any] | None:
        if not tweet_id:
            return None

        requests = self.browser.network_requests(resource_types="xhr")
        preferred: list[dict[str, Any]] = []
        fallback: list[dict[str, Any]] = []
        for request in requests:
            url = request.get("url", "")
            if tweet_id not in url:
                continue
            if "TweetResultByRestId" in url:
                preferred.append(request)
            elif "TweetDetail" in url:
                fallback.append(request)

        for request in reversed(preferred):
            tweet = self._tweet_result_from_network_request(request.get("requestId"))
            if tweet:
                return tweet
        for request in reversed(fallback):
            tweet = self._tweet_from_tweet_detail_request(request.get("requestId"), tweet_id)
            if tweet:
                return tweet
        return None

    def _tweet_result_from_network_request(self, request_id: str | None) -> dict[str, Any] | None:
        if not request_id:
            return None
        detail = self.browser.network_request_detail(request_id)
        response_body = detail.get("responseBody")
        if not response_body:
            return None
        try:
            payload = json.loads(response_body)
        except json.JSONDecodeError:
            return None
        return self._unwrap_tweet_result(payload.get("data", {}).get("tweetResult", {}).get("result"))

    def _tweet_from_tweet_detail_request(self, request_id: str | None, tweet_id: str) -> dict[str, Any] | None:
        if not request_id:
            return None
        detail = self.browser.network_request_detail(request_id)
        response_body = detail.get("responseBody")
        if not response_body:
            return None
        try:
            payload = json.loads(response_body)
        except json.JSONDecodeError:
            return None
        instructions = payload.get("data", {}).get("threaded_conversation_with_injections_v2", {}).get("instructions", [])
        for instruction in instructions:
            for entry in instruction.get("entries", []):
                item_content = entry.get("content", {}).get("itemContent", {})
                tweet = self._unwrap_tweet_result(item_content.get("tweet_results", {}).get("result"))
                if tweet and str(tweet.get("rest_id")) == str(tweet_id):
                    return tweet
                for module_item in entry.get("content", {}).get("items", []):
                    tweet = self._unwrap_tweet_result(
                        module_item.get("item", {}).get("itemContent", {}).get("tweet_results", {}).get("result")
                    )
                    if tweet and str(tweet.get("rest_id")) == str(tweet_id):
                        return tweet
        return None

    def _unwrap_tweet_result(self, value: Any) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            return None
        if value.get("__typename") == "Tweet":
            return value
        for key in ("result", "tweet", "tweet_results", "tweetResult"):
            nested = value.get(key)
            tweet = self._unwrap_tweet_result(nested)
            if tweet is not None:
                return tweet
        return None

    def _author_from_tweet(self, tweet: dict[str, Any]) -> Author:
        user = tweet.get("core", {}).get("user_results", {}).get("result", {})
        legacy = user.get("legacy", {})
        core = user.get("core", {})
        return Author(
            display_name=core.get("name"),
            handle=f"@{core['screen_name']}" if core.get("screen_name") else None,
            is_verified=bool(user.get("is_blue_verified") or user.get("verification", {}).get("verified")),
        )

    def _tweet_url_from_result(self, tweet: dict[str, Any], author: Author | None = None) -> str | None:
        tweet_id = tweet.get("rest_id")
        resolved_author = author or self._author_from_tweet(tweet)
        handle = (resolved_author.handle or "").lstrip("@")
        if not tweet_id or not handle:
            return None
        return f"{X_BASE_URL}/{handle}/status/{tweet_id}"

    def _tweet_text_from_result(self, tweet: dict[str, Any]) -> str | None:
        note_result = tweet.get("note_tweet", {}).get("note_tweet_results", {}).get("result", {})
        note_text = note_result.get("text")
        if note_text:
            return self._normalize_tweet_text(tweet, note_text)
        full_text = tweet.get("legacy", {}).get("full_text")
        return self._normalize_tweet_text(tweet, full_text) if isinstance(full_text, str) else None

    def _published_at_from_tweet(self, tweet: dict[str, Any]) -> str | None:
        raw = tweet.get("legacy", {}).get("created_at")
        if not raw:
            return None
        try:
            dt = datetime.strptime(raw, "%a %b %d %H:%M:%S %z %Y")
        except ValueError:
            return None
        hour = dt.strftime("%I").lstrip("0") or "0"
        return f"{hour}:{dt.strftime('%M %p')} · {dt.strftime('%b')} {dt.day}, {dt.year}"

    def _engagement_from_tweet(self, tweet: dict[str, Any], existing: Engagement | None = None) -> Engagement:
        legacy = tweet.get("legacy", {})
        views = tweet.get("views", {})
        current = existing or Engagement()
        return Engagement(
            comments=legacy.get("reply_count", current.comments),
            reposts=legacy.get("retweet_count", current.reposts),
            likes=legacy.get("favorite_count", current.likes),
            bookmarks=legacy.get("bookmark_count", current.bookmarks),
            views=parse_count(str(views.get("count"))) if views.get("count") is not None else current.views,
        )

    def _external_links_from_tweet(self, tweet: dict[str, Any]) -> list[ExternalLink]:
        candidates: list[ExternalLink] = []
        seen: set[tuple[str | None, str | None]] = set()
        sources = [
            tweet.get("legacy", {}).get("entities", {}).get("urls", []),
            tweet.get("note_tweet", {}).get("note_tweet_results", {}).get("result", {}).get("entity_set", {}).get("urls", []),
        ]
        for source in sources:
            for url_entry in source:
                expanded = url_entry.get("expanded_url") or url_entry.get("url")
                if not expanded:
                    continue
                if "/status/" in expanded and expanded.startswith(("https://x.com/", "https://twitter.com/")):
                    continue
                resolved = self._resolve_external_url(expanded)
                key = (expanded, resolved)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(
                    ExternalLink(
                        display_text=url_entry.get("display_url") or expanded,
                        url=expanded,
                        resolved_url=resolved,
                    )
                )
        return candidates

    def _media_from_tweet(self, tweet: dict[str, Any]) -> list[MediaItem]:
        media_entries = tweet.get("legacy", {}).get("extended_entities", {}).get("media", [])
        items: list[MediaItem] = []
        for media in media_entries:
            media_type = media.get("type")
            alt_text = media.get("ext_alt_text")
            if media_type == "photo":
                media_url = media.get("media_url_https")
                items.append(
                    MediaItem(
                        kind="image",
                        url=media_url,
                        preview_url=media_url,
                        alt_text=alt_text,
                    )
                )
                continue

            video_info = media.get("video_info", {})
            variants = [variant for variant in video_info.get("variants", []) if variant.get("content_type") == "video/mp4"]
            variants.sort(key=lambda variant: variant.get("bitrate", -1))
            best_variant = variants[-1] if variants else None
            if media_type == "animated_gif":
                kind = "gif"
            else:
                kind = "video"
            items.append(
                MediaItem(
                    kind=kind,
                    url=(best_variant or {}).get("url"),
                    preview_url=media.get("media_url_https"),
                    alt_text=alt_text,
                    duration_ms=video_info.get("duration_millis"),
                )
            )
        return items

    def _tweet_has_media(self, tweet: dict[str, Any]) -> bool:
        media_entries = tweet.get("legacy", {}).get("extended_entities", {}).get("media", [])
        return bool(media_entries)

    def _quote_tweet_from_tweet(self, tweet: dict[str, Any]) -> QuoteTweet | None:
        quoted = self._unwrap_tweet_result(tweet.get("quoted_status_result", {}).get("result"))
        if not quoted:
            return None
        return QuoteTweet(
            tweet_id=quoted.get("rest_id"),
            url=canonicalize_status_url(
                quoted.get("legacy", {}).get("quoted_status_permalink", {}).get("expanded")
                or quoted.get("legacy", {}).get("quoted_status_permalink", {}).get("url")
                or (
                    f"/{quoted.get('core', {}).get('user_results', {}).get('result', {}).get('core', {}).get('screen_name')}/status/{quoted.get('rest_id')}"
                    if quoted.get("rest_id")
                    else None
                )
            ),
            author=self._author_from_tweet(quoted),
            text=self._tweet_text_from_result(quoted),
            media=self._media_from_tweet(quoted),
        )

    def _missing_fields_from_tweet(
        self,
        tweet: dict[str, Any],
        tweet_url: str | None,
        tweet_text: str | None,
        media: list[MediaItem],
        quote_tweet: QuoteTweet | None,
        article_preview: ArticlePreview | None,
    ) -> list[str]:
        missing_fields: list[str] = []
        if not tweet_url:
            missing_fields.append("tweet_url")
        if not tweet_text and not media and quote_tweet is None and article_preview is None:
            missing_fields.append("tweet_text")
        if self._tweet_has_media(tweet) and any(not item.url for item in media):
            missing_fields.append("media_url")
        quoted = self._unwrap_tweet_result(tweet.get("quoted_status_result", {}).get("result"))
        if quoted is not None and quote_tweet is None:
            missing_fields.append("quote_tweet")
        elif quoted is not None and self._tweet_has_media(quoted):
            quote_media = quote_tweet.media if quote_tweet is not None else []
            if not quote_media or any(not item.url for item in quote_media):
                missing_fields.append("quote_tweet_media")
        if article_preview and not article_preview.full_content:
            missing_fields.append("article_full_content")
        return missing_fields

    def _article_preview_from_tweet(
        self,
        tweet: dict[str, Any],
        external_links: list[ExternalLink],
    ) -> ArticlePreview | None:
        legacy_card = tweet.get("card", {}).get("legacy", {})
        binding_values = legacy_card.get("binding_values", [])
        if not binding_values:
            return None

        binding_map = {binding.get("key"): binding.get("value", {}) for binding in binding_values if binding.get("key")}
        title = binding_map.get("title", {}).get("string_value")
        subtitle = binding_map.get("description", {}).get("string_value")
        card_url = binding_map.get("card_url", {}).get("string_value")
        vanity_url = binding_map.get("vanity_url", {}).get("string_value")
        domain = binding_map.get("domain", {}).get("string_value")

        resolved_url = None
        if card_url:
            resolved_url = self._resolve_external_url(card_url)
        if not resolved_url and vanity_url:
            for link in external_links:
                if (link.resolved_url and vanity_url in link.resolved_url) or (link.url and vanity_url in link.url):
                    resolved_url = link.resolved_url or link.url
                    break
        if not resolved_url and domain:
            for link in external_links:
                if (link.resolved_url and domain in link.resolved_url) or (link.url and domain in link.url):
                    resolved_url = link.resolved_url or link.url
                    break

        candidate_url = resolved_url or card_url or vanity_url or domain
        if self._is_x_native_article_url(candidate_url):
            return ArticlePreview(
                title=title,
                subtitle=subtitle,
                url=resolved_url or card_url or vanity_url or domain,
            )

        for link in external_links:
            candidate = link.resolved_url or link.url
            if self._is_x_native_article_url(candidate):
                return ArticlePreview(
                    title=title,
                    subtitle=subtitle,
                    url=candidate,
                )
        return None

    def _is_x_native_article_url(self, url: str | None) -> bool:
        if not url:
            return False
        parsed = urllib.parse.urlparse(url)
        host = parsed.netloc.lower()
        if host.endswith("x.com") or host.endswith("twitter.com"):
            return "/i/article/" in parsed.path
        return False

    def _remaining_missing_fields(self, record: BookmarkRecord) -> list[str]:
        requested = list(dict.fromkeys(record.missing_fields))
        remaining: list[str] = []
        for field_name in requested:
            if self._field_missing(record, field_name):
                remaining.append(field_name)
        return remaining

    def _field_missing(self, record: BookmarkRecord, field_name: str) -> bool:
        if field_name == "tweet_url":
            return not bool(record.tweet_url)
        if field_name in {"tweet_text", "full_text"}:
            return not bool(record.tweet_full_text_expanded or record.tweet_text) and not bool(record.media)
        if field_name == "quote_tweet":
            return record.quote_tweet is None
        if field_name == "quote_tweet_media":
            if record.quote_tweet is None or not record.quote_tweet.media:
                return True
            return any(not item.url for item in record.quote_tweet.media)
        if field_name == "article_full_content":
            return record.article_preview is None or not bool(record.article_preview.full_content)
        if field_name == "media_url":
            if not record.media:
                return True
            return any(not item.url for item in record.media)
        return False

    def _needs_dom_status_fallback(self, record: BookmarkRecord) -> bool:
        return any(
            self._field_missing(record, field_name)
            for field_name in ("tweet_text", "media_url", "quote_tweet_media")
        ) or "article_full_content" in record.missing_fields

    def enrich_article_previews(
        self,
        records: list[BookmarkRecord],
        limit: int | None = 10,
    ) -> tuple[list[BookmarkRecord], int]:
        updated_records = list(records)
        enriched_count = 0
        for index, record in enumerate(updated_records):
            if limit is not None and enriched_count >= limit:
                break
            if not record.article_preview or record.article_preview.full_content or not record.article_preview.url:
                continue
            if not self._is_x_native_article_url(record.article_preview.url):
                continue
            try:
                full_content = self._fetch_article_full_content(record.article_preview.url)
            except Exception as exc:
                record.extraction_warnings.append(f"article_fetch_failed: {exc}")
                continue
            if not full_content:
                record.extraction_warnings.append("article_fetch_empty")
                continue
            record.article_preview.full_content = full_content
            record.missing_fields = self._remaining_missing_fields(record)
            record.needs_status_fetch = bool(record.missing_fields)
            updated_records[index] = record
            enriched_count += 1
        return updated_records, enriched_count

    def _fetch_article_full_content(self, url: str) -> str | None:
        if not self._is_x_native_article_url(url):
            return None
        return self._fetch_article_full_content_with_browser(url)

    def _fetch_article_full_content_with_browser(self, url: str) -> str | None:
        self.browser.open(url)
        self.browser.wait(1500)
        script = """
(() => {
  const candidates = [
    document.querySelector('article'),
    document.querySelector('main'),
    document.querySelector('[role="main"]'),
    document.body,
  ].filter(Boolean);
  for (const node of candidates) {
    const text = (node.innerText || '').trim();
    if (text.length >= 400) {
      return text;
    }
  }
  return document.body ? (document.body.innerText || '').trim() : null;
})()
"""
        raw = self.browser.eval(script)
        if not raw:
            return None
        text = json.loads(raw)
        return self._normalize_article_text(text)

    def _normalize_article_text(self, text: str | None) -> str | None:
        if not text:
            return None
        normalized = re.sub(r"\r\n?", "\n", text)
        normalized = re.sub(r"[ \t]+\n", "\n", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        lines = [line.strip() for line in normalized.splitlines()]
        lines = [line for line in lines if line]
        lines = self._strip_x_article_chrome(lines)
        lines = self._strip_article_footer(lines)
        normalized = "\n".join(lines).strip()
        return normalized if len(normalized) >= 120 else None

    def _strip_x_article_chrome(self, lines: list[str]) -> list[str]:
        if len(lines) < 3:
            return lines
        handle_index = next((index for index, line in enumerate(lines[:8]) if line.startswith("@")), None)
        if handle_index is None:
            return lines

        title_lines = lines[:handle_index - 1] if handle_index >= 2 else [lines[0]]
        body_start = handle_index + 1
        while body_start < len(lines):
            line = lines[body_start]
            if (
                line == "·"
                or line == "Follow"
                or DATE_LABEL_RE.match(line)
                or FULL_DATE_LABEL_RE.match(line)
                or SHORT_RELATIVE_LABEL_RE.match(line)
                or NUMBER_RE.match(line)
                or METRIC_NOISE_RE.match(line)
            ):
                body_start += 1
                continue
            break

        if body_start >= len(lines):
            return lines
        return [*title_lines, *lines[body_start:]]

    def _strip_article_footer(self, lines: list[str]) -> list[str]:
        cleaned: list[str] = []
        for line in lines:
            if line in ARTICLE_FOOTER_LINES:
                break
            cleaned.append(line)
        return cleaned

    def _normalize_tweet_text(self, tweet: dict[str, Any], text: str | None) -> str | None:
        if not text:
            return None
        normalized = text
        for media in tweet.get("legacy", {}).get("extended_entities", {}).get("media", []):
            media_url = media.get("url")
            if media_url:
                normalized = normalized.replace(f" {media_url}", "")
                normalized = normalized.replace(media_url, "")

        url_sources = [
            tweet.get("legacy", {}).get("entities", {}).get("urls", []),
            tweet.get("note_tweet", {}).get("note_tweet_results", {}).get("result", {}).get("entity_set", {}).get("urls", []),
        ]
        for source in url_sources:
            for url_entry in source:
                short_url = url_entry.get("url")
                expanded_url = url_entry.get("expanded_url") or short_url
                if short_url and expanded_url:
                    normalized = normalized.replace(short_url, expanded_url)

        normalized = re.sub(r"[ \t]+\n", "\n", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip() or None

    def _select_status_media_candidate(self, record: BookmarkRecord, candidates: list[dict]) -> dict | None:
        best: tuple[int, dict] | None = None
        handle = (record.author.handle or "").lower()
        text_hint = (record.tweet_text or "").splitlines()[0][:80].lower()
        for candidate in candidates:
            score = len(candidate.get("media", [])) * 100
            text = (candidate.get("text") or "").lower()
            if handle and handle in text:
                score += 40
            if text_hint and text_hint in text:
                score += 60
            if best is None or score > best[0]:
                best = (score, candidate)
        return best[1] if best else None

    def _media_items_from_candidate(self, media_entries: list[dict]) -> list[MediaItem]:
        items: list[MediaItem] = []
        seen: set[tuple[str | None, str | None, str]] = set()
        video_posters: set[str] = set()
        for entry in media_entries:
            src = entry.get("currentSrc") or entry.get("src")
            poster = entry.get("poster")
            tag = (entry.get("tag") or "").upper()
            alt = entry.get("alt")
            if tag == "VIDEO" or (src and src.startswith("https://video.twimg.com/")):
                key = (src, poster, "video")
                if key in seen:
                    continue
                seen.add(key)
                if poster:
                    video_posters.add(poster)
                items.append(
                    MediaItem(
                        kind="video",
                        url=src,
                        preview_url=poster,
                        alt_text=alt if alt and alt != "Image" else None,
                    )
                )
        for entry in media_entries:
            src = entry.get("currentSrc") or entry.get("src")
            poster = entry.get("poster")
            tag = (entry.get("tag") or "").upper()
            alt = entry.get("alt")
            if not src or src in video_posters:
                continue
            if tag == "VIDEO" or src.startswith("https://video.twimg.com/"):
                continue
            if not MEDIA_HOST_RE.match(src):
                continue
            key = (src, poster, "image")
            if key in seen:
                continue
            seen.add(key)
            items.append(
                MediaItem(
                    kind="image",
                    url=src,
                    preview_url=poster,
                    alt_text=alt if alt and alt != "Image" else None,
                )
            )
        return items

    def _detect_missing_fields(
        self,
        snapshot: BrowserSnapshot,
        descendant_refs: list[str],
        article_name: str,
        tweet_text: str | None,
        status_url: str | None,
    ) -> list[str]:
        missing: list[str] = []
        if not status_url:
            missing.append("tweet_url")
        if not tweet_text and " Image " not in f" {article_name} " and "The media could not be played. Reload" not in article_name:
            missing.append("tweet_text")
        if any(snapshot.refs.get(ref, {}).get("name") == "Show more" for ref in descendant_refs):
            missing.append("full_text")
        if tweet_text and tweet_text.startswith("Article\n"):
            missing.append("article_full_content")
        if "Quote " in article_name or (tweet_text and "\nQuote\n" in f"\n{tweet_text}\n"):
            missing.append("quote_tweet")
        has_media_signal = " Image " in f" {article_name} " or "The media could not be played. Reload" in article_name
        if has_media_signal:
            missing.append("media_url")
        return missing

    def enrichment_priority(self, record: BookmarkRecord) -> int:
        if not self._needs_status_enrichment(record):
            return 0
        score = 0
        if record.missing_fields:
            actionable_missing = [
                field_name for field_name in record.missing_fields if field_name != "article_full_content"
            ]
            score += 100 + (25 * len(actionable_missing))
        if record.published_at is None:
            score += 15
        if record.tweet_text and record.tweet_text.startswith("Article\n"):
            score += 50
        if record.tweet_text:
            first_line = record.tweet_text.splitlines()[0]
            if FULL_DATE_LABEL_RE.match(first_line):
                score += 60
            if "\nQuote\n" in f"\n{record.tweet_text}\n":
                score += 50
            if any(METRIC_NOISE_RE.match(line) for line in record.tweet_text.splitlines()[:5]):
                score += 40
        if record.source_view == "list" and any(item.kind in {"image", "video"} and not item.url for item in record.media):
            score += 35
        if any(link.url and link.url.startswith("https://t.co/") and not link.resolved_url for link in record.external_links):
            score += 20
        return score

    def _needs_status_enrichment(self, record: BookmarkRecord) -> bool:
        actionable_missing = {
            field_name
            for field_name in record.missing_fields
            if field_name in {"tweet_url", "tweet_text", "full_text", "quote_tweet", "quote_tweet_media", "media_url"}
        }
        if actionable_missing:
            return True
        if record.source_view == "list" and any(item.kind in {"image", "video", "gif"} and not item.url for item in record.media):
            return True
        return False

    @staticmethod
    @lru_cache(maxsize=256)
    def _resolve_external_url(url: str) -> str | None:
        if not url.startswith("https://t.co/"):
            return url
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.geturl()
        except (urllib.error.URLError, TimeoutError):
            return None


def records_to_json(records: list[BookmarkRecord]) -> str:
    return json.dumps([record.model_dump() for record in records], indent=2, ensure_ascii=False)
