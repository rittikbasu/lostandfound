from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from .models import ArticlePreview, Author, BookmarkRecord, Engagement, ExternalLink, MediaItem, QuoteTweet
from .x_client import XHttpClient, XSessionError


X_BASE_URL = "https://x.com"
STATUS_RE = re.compile(r"(https?://x\.com/[^/]+/status/\d+|/[^/]+/status/\d+)")


@dataclass
class BookmarkImportSummary:
    batches_scanned: int
    unique_seen_this_run: int
    new_persisted: int
    updated_existing: int
    existing_seen: int
    stopped_reason: str
    last_visible_bookmark_id: str | None = None
    crawl_complete: bool = False
    safe_to_delete_unseen: bool = False
    seen_bookmark_ids: list[str] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, int | str | None | bool]:
        return {
            "batches_scanned": self.batches_scanned,
            "unique_seen_this_run": self.unique_seen_this_run,
            "new_persisted": self.new_persisted,
            "updated_existing": self.updated_existing,
            "existing_seen": self.existing_seen,
            "stopped_reason": self.stopped_reason,
            "last_visible_bookmark_id": self.last_visible_bookmark_id,
            "crawl_complete": self.crawl_complete,
            "safe_to_delete_unseen": self.safe_to_delete_unseen,
        }


@dataclass
class BookmarkPage:
    records: list[BookmarkRecord]
    next_cursor: str | None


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


def canonicalize_x_url(url: str | None) -> str | None:
    if not url:
        return None
    candidate = url
    if candidate.startswith("/"):
        candidate = f"{X_BASE_URL}{candidate}"
    parsed = urllib.parse.urlparse(candidate)
    if parsed.netloc.lower().endswith(("x.com", "twitter.com")) and parsed.scheme in {"http", "https"}:
        return urllib.parse.urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
    return candidate


class XBookmarkScraper:
    def __init__(self, client: XHttpClient) -> None:
        self.client = client

    def refresh_record_state(self, record: BookmarkRecord) -> BookmarkRecord:
        if record.article_preview is None:
            inferred = self._infer_article_preview_from_record(record)
            if inferred is not None:
                record.article_preview = inferred
        record.missing_fields = self._remaining_missing_fields(record)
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
        stop_after_repeated_batches: int = 3,
        on_batch: Callable[[list[BookmarkRecord], BookmarkImportSummary], None] | None = None,
    ) -> tuple[list[BookmarkRecord], BookmarkImportSummary]:
        initial_page = self._fetch_initial_bookmark_page_http()
        return self._scrape_bookmarks_feed_via_api(
            initial_page=initial_page,
            existing_records_by_id=existing_records_by_id,
            max_pages=max_scrolls,
            stop_after_repeated_batches=stop_after_repeated_batches,
            on_batch=on_batch,
        )

    def _fetch_initial_bookmark_page_http(self) -> BookmarkPage:
        payload, _, _ = self.client.fetch_bookmarks_page()
        return self._bookmark_page_from_payload(payload)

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
                    stopped_reason="running",
                    last_visible_bookmark_id=last_visible_bookmark_id,
                    crawl_complete=False,
                    safe_to_delete_unseen=False,
                )
                on_batch(records_to_upsert_this_batch, progress)

            if no_new_batches >= stop_after_repeated_batches:
                stopped_reason = "no_new_pages"
                break

            if batch_index >= max_pages - 1:
                break
            if not next_cursor:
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
                current_page = self._fetch_next_bookmark_page(next_cursor)
            except XSessionError:
                stopped_reason = "api_fetch_failed"
                break
            next_cursor = current_page.next_cursor

        summary = BookmarkImportSummary(
            batches_scanned=batches_scanned,
            unique_seen_this_run=len(session_seen_ids),
            new_persisted=new_persisted,
            updated_existing=updated_existing,
            existing_seen=existing_seen,
            stopped_reason=stopped_reason,
            last_visible_bookmark_id=last_visible_bookmark_id,
            crawl_complete=crawl_complete,
            safe_to_delete_unseen=safe_to_delete_unseen,
            seen_bookmark_ids=sorted(session_seen_ids),
        )
        return changed_records, summary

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
        merged.extraction_warnings = list(dict.fromkeys(current.extraction_warnings + candidate.extraction_warnings))
        merged.missing_fields = self._merge_missing_fields(candidate, current, merged)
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
        return candidate if self._links_score(candidate) >= self._links_score(current) else current

    def _prefer_media(self, candidate: list[MediaItem], current: list[MediaItem]) -> list[MediaItem]:
        return candidate if self._media_score(candidate) >= self._media_score(current) else current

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
        return left.model_dump(mode="json", exclude={"scraped_at", "engagement"}) == right.model_dump(
            mode="json",
            exclude={"scraped_at", "engagement"},
        )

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
        return score

    def _fetch_next_bookmark_page(self, cursor: str) -> BookmarkPage:
        payload, _, _ = self.client.fetch_bookmarks_page(cursor)
        return self._bookmark_page_from_payload(payload)

    def _bookmark_page_from_payload(
        self,
        payload: dict[str, Any],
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
        return BookmarkPage(records=records, next_cursor=next_cursor)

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

        scraped_at = datetime.now(timezone.utc).isoformat()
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
            scraped_at=scraped_at,
            missing_fields=missing_fields,
            extraction_warnings=[],
        )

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
        user_legacy = user.get("legacy", {})
        user_core = user.get("core", {})
        display_name = user_core.get("name") or user_legacy.get("name")
        screen_name = user_core.get("screen_name") or user_legacy.get("screen_name")
        return Author(
            display_name=display_name,
            handle=f"@{screen_name}" if screen_name else None,
            is_verified=bool(user.get("is_blue_verified") or user.get("verification", {}).get("verified")),
        )

    def _tweet_url_from_result(self, tweet: dict[str, Any], author: Author | None = None) -> str | None:
        tweet_id = tweet.get("rest_id")
        resolved_author = author or self._author_from_tweet(tweet)
        handle = (resolved_author.handle or "").lstrip("@")
        if not tweet_id or not handle:
            return None
        return f"{X_BASE_URL}/{handle}/status/{tweet_id}"

    def _note_tweet_result_from_tweet(self, tweet: dict[str, Any]) -> dict[str, Any] | None:
        queue: list[dict[str, Any]] = []
        seen: set[int] = set()
        for candidate in (
            tweet.get("note_tweet"),
            tweet.get("note_tweet", {}).get("note_tweet_results"),
            tweet.get("legacy", {}).get("note_tweet"),
            tweet.get("legacy", {}).get("note_tweet", {}).get("note_tweet_results"),
        ):
            if isinstance(candidate, dict):
                queue.append(candidate)

        while queue:
            current = queue.pop(0)
            marker = id(current)
            if marker in seen:
                continue
            seen.add(marker)
            if any(key in current for key in ("text", "entity_set", "urls", "entities", "richtext", "rich_text")):
                return current
            for key in ("result", "results", "note_tweet", "noteTweet", "note_tweet_results"):
                nested = current.get(key)
                if isinstance(nested, dict):
                    queue.append(nested)
        return None

    def _url_entities_from_tweet(self, tweet: dict[str, Any]) -> list[list[dict[str, Any]]]:
        sources: list[list[dict[str, Any]]] = []
        legacy_urls = tweet.get("legacy", {}).get("entities", {}).get("urls", [])
        if isinstance(legacy_urls, list):
            sources.append(legacy_urls)

        note_result = self._note_tweet_result_from_tweet(tweet) or {}
        note_entity_urls = note_result.get("entity_set", {}).get("urls", [])
        if isinstance(note_entity_urls, list):
            sources.append(note_entity_urls)
        note_urls = note_result.get("urls")
        if isinstance(note_urls, list):
            sources.append(note_urls)
        note_entities_urls = note_result.get("entities", {}).get("urls", [])
        if isinstance(note_entities_urls, list):
            sources.append(note_entities_urls)
        return sources

    def _tweet_text_from_result(self, tweet: dict[str, Any]) -> str | None:
        note_result = self._note_tweet_result_from_tweet(tweet) or {}
        note_text_candidates = (
            note_result.get("text"),
            note_result.get("richtext", {}).get("text"),
            note_result.get("rich_text", {}).get("text"),
            note_result.get("note_tweet", {}).get("text"),
        )
        for note_text in note_text_candidates:
            if isinstance(note_text, str) and note_text.strip():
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
        for source in self._url_entities_from_tweet(tweet):
            for url_entry in source:
                expanded = (
                    url_entry.get("expanded_url")
                    or url_entry.get("expanded")
                    or url_entry.get("expandedUrl")
                    or url_entry.get("url")
                )
                if not expanded:
                    continue
                expanded = html.unescape(str(expanded))
                if "/status/" in expanded and expanded.startswith(("https://x.com/", "https://twitter.com/")):
                    continue
                resolved = self._resolve_external_url(expanded)
                key = (expanded, resolved)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(
                    ExternalLink(
                        display_text=str(url_entry.get("display_url") or url_entry.get("displayText") or expanded),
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
            kind = "gif" if media_type == "animated_gif" else "video"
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

    def _article_result_from_tweet(self, tweet: dict[str, Any]) -> dict[str, Any] | None:
        article_result = tweet.get("article", {}).get("article_results", {}).get("result")
        return article_result if isinstance(article_result, dict) else None

    def _article_content_from_state(self, article: dict[str, Any]) -> str | None:
        content_state = article.get("content_state", {})
        blocks = content_state.get("blocks", [])
        entity_map_raw = content_state.get("entityMap", [])
        if not isinstance(blocks, list) or not blocks:
            return None

        entity_map: dict[str, dict[str, Any]] = {}
        if isinstance(entity_map_raw, list):
            for entry in entity_map_raw:
                if isinstance(entry, dict) and entry.get("key") is not None and isinstance(entry.get("value"), dict):
                    entity_map[str(entry["key"])] = entry["value"]

        lines: list[str] = []
        ordered_index = 0
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type") or "unstyled"
            text = (block.get("text") or "").strip()
            if block_type == "ordered-list-item":
                ordered_index += 1
                if text:
                    lines.append(f"{ordered_index}. {text}")
                continue
            ordered_index = 0
            if block_type == "unordered-list-item":
                if text:
                    lines.append(f"- {text}")
                continue
            if block_type == "atomic":
                entity_ranges = block.get("entityRanges", [])
                if isinstance(entity_ranges, list):
                    for entity_range in entity_ranges:
                        if not isinstance(entity_range, dict):
                            continue
                        entity = entity_map.get(str(entity_range.get("key")))
                        if not entity:
                            continue
                        entity_type = entity.get("type")
                        data = entity.get("data", {}) if isinstance(entity.get("data"), dict) else {}
                        markdown = data.get("markdown")
                        if entity_type == "MARKDOWN" and isinstance(markdown, str) and markdown.strip():
                            lines.append(markdown.strip())
                            break
                continue
            if text:
                lines.append(text)

        normalized = "\n".join(line.rstrip() for line in lines if line.strip()).strip()
        return normalized or None

    def _article_full_content_from_tweet(self, tweet: dict[str, Any]) -> str | None:
        article = self._article_result_from_tweet(tweet)
        if article is None:
            return None
        body = (
            self._article_content_from_state(article)
            or article.get("plain_text")
            or article.get("summary_text")
            or article.get("preview_text")
        )
        if not isinstance(body, str) or not body.strip():
            return None
        title = article.get("title")
        if isinstance(title, str) and title.strip() and not body.startswith(title.strip()):
            return f"{title.strip()}\n{body.strip()}"
        return body.strip()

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
        article_result = self._article_result_from_tweet(tweet)
        legacy_card = tweet.get("card", {}).get("legacy", {})
        binding_values = legacy_card.get("binding_values", [])
        if not binding_values:
            full_content = self._article_full_content_from_tweet(tweet)
            title = article_result.get("title") if article_result is not None else None
            subtitle = (
                article_result.get("summary_text")
                or article_result.get("preview_text")
                if article_result is not None
                else None
            )
            for link in external_links:
                candidate = canonicalize_x_url(link.resolved_url or link.url)
                if self._is_x_native_article_url(candidate):
                    return ArticlePreview(
                        title=title if isinstance(title, str) else None,
                        subtitle=subtitle if isinstance(subtitle, str) else None,
                        url=candidate,
                        full_content=full_content,
                    )
            for url_entry in tweet.get("legacy", {}).get("entities", {}).get("urls", []):
                candidate = canonicalize_x_url(url_entry.get("expanded_url") or url_entry.get("url"))
                if self._is_x_native_article_url(candidate):
                    return ArticlePreview(
                        title=title if isinstance(title, str) else None,
                        subtitle=subtitle if isinstance(subtitle, str) else None,
                        url=candidate,
                        full_content=full_content,
                    )
            return None

        binding_map = {binding.get("key"): binding.get("value", {}) for binding in binding_values if binding.get("key")}
        title = binding_map.get("title", {}).get("string_value") or (
            article_result.get("title") if article_result is not None else None
        )
        subtitle = (
            binding_map.get("description", {}).get("string_value")
            or (article_result.get("summary_text") if article_result is not None else None)
            or (article_result.get("preview_text") if article_result is not None else None)
        )
        card_url = binding_map.get("card_url", {}).get("string_value")
        vanity_url = binding_map.get("vanity_url", {}).get("string_value")
        domain = binding_map.get("domain", {}).get("string_value")
        full_content = self._article_full_content_from_tweet(tweet)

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

        candidate_url = canonicalize_x_url(resolved_url or card_url or vanity_url or domain)
        if self._is_x_native_article_url(candidate_url):
            return ArticlePreview(
                title=title,
                subtitle=subtitle,
                url=candidate_url,
                full_content=full_content,
            )

        for link in external_links:
            candidate = canonicalize_x_url(link.resolved_url or link.url)
            if self._is_x_native_article_url(candidate):
                return ArticlePreview(
                    title=title,
                    subtitle=subtitle,
                    url=candidate,
                    full_content=full_content,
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

    def _normalize_tweet_text(self, tweet: dict[str, Any], text: str | None) -> str | None:
        if not text:
            return None
        normalized = text
        for media in tweet.get("legacy", {}).get("extended_entities", {}).get("media", []):
            media_url = media.get("url")
            if media_url:
                normalized = normalized.replace(f" {media_url}", "")
                normalized = normalized.replace(media_url, "")

        for source in self._url_entities_from_tweet(tweet):
            for url_entry in source:
                short_url = url_entry.get("url")
                expanded_url = (
                    url_entry.get("expanded_url")
                    or url_entry.get("expanded")
                    or url_entry.get("expandedUrl")
                    or short_url
                )
                if short_url and expanded_url:
                    normalized = normalized.replace(str(short_url), str(expanded_url))

        normalized = re.sub(r"[ \t]+\n", "\n", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip() or None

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
