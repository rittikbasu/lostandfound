from __future__ import annotations

import hashlib
import json
import re
import urllib.parse

from .models import (
    BookmarkEmbeddingDocument,
    BookmarkRecord,
    EmbeddingDocumentMetadata,
    EmbeddingMediaRef,
    ExternalLink,
    MediaItem,
)

WHITESPACE_RE = re.compile(r"\s+")
TRACKING_QUERY_KEYS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "taid",
}
EMBEDDING_DOCUMENT_PREP_VERSION = "content-v2"


def build_embedding_document(record: BookmarkRecord) -> BookmarkEmbeddingDocument:
    content_text = _build_content_text(record)
    media = _collect_media(record)
    payload_for_hash = {
        "prep_version": EMBEDDING_DOCUMENT_PREP_VERSION,
        "bookmark_id": record.bookmark_id,
        "tweet_id": record.tweet_id,
        "tweet_url": record.tweet_url,
        "published_at": record.published_at,
        "author": record.author.model_dump(mode="json"),
        "tweet_text": record.tweet_text,
        "tweet_full_text_expanded": record.tweet_full_text_expanded,
        "quote_tweet": record.quote_tweet.model_dump(mode="json") if record.quote_tweet else None,
        "article_preview": record.article_preview.model_dump(mode="json") if record.article_preview else None,
        "external_links": [link.model_dump(mode="json") for link in record.external_links],
        "media": [item.model_dump(mode="json") for item in record.media],
        "content_text": content_text,
    }
    source_hash = hashlib.sha256(
        json.dumps(payload_for_hash, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    metadata = EmbeddingDocumentMetadata(
        tweet_id=record.tweet_id,
        tweet_url=record.tweet_url,
        published_at=record.published_at,
        author_display_name=record.author.display_name,
        author_handle=record.author.handle,
        quote_tweet_id=record.quote_tweet.tweet_id if record.quote_tweet else None,
        quote_tweet_url=record.quote_tweet.url if record.quote_tweet else None,
        has_article=bool(record.article_preview and record.article_preview.full_content),
        has_quote=record.quote_tweet is not None,
        parent_media_count=len(record.media),
        quote_media_count=len(record.quote_tweet.media) if record.quote_tweet else 0,
        external_urls=_external_urls(record.external_links),
    )
    return BookmarkEmbeddingDocument(
        document_id=f"bookmark:{record.bookmark_id}",
        bookmark_id=record.bookmark_id,
        source_hash=source_hash,
        content_text=content_text,
        media=media,
        metadata=metadata,
    )


def _build_content_text(record: BookmarkRecord) -> str:
    sections: list[str] = []
    parent_text = _normalize_text(record.tweet_full_text_expanded or record.tweet_text)
    if record.author.display_name or record.author.handle:
        author_parts = [part for part in (record.author.display_name, record.author.handle) if part]
        sections.append(f"Author: {' '.join(author_parts)}")
    if record.published_at:
        sections.append(f"Published: {record.published_at}")
    if parent_text:
        sections.append(f"Tweet:\n{parent_text}")

    if record.quote_tweet:
        quote_parts = [
            part
            for part in (
                record.quote_tweet.author.display_name,
                record.quote_tweet.author.handle,
            )
            if part
        ]
        if quote_parts:
            sections.append(f"Quoted author: {' '.join(quote_parts)}")
        if record.quote_tweet.text:
            sections.append(f"Quoted tweet:\n{_normalize_text(record.quote_tweet.text)}")

    if record.article_preview and record.article_preview.full_content:
        sections.append(f"Article:\n{_normalize_text(record.article_preview.full_content)}")

    if record.external_links:
        sections.append(_render_external_links(record.external_links, sections))

    if record.media:
        sections.append(_render_media_summary("Media", record.media))
    if record.quote_tweet and record.quote_tweet.media:
        sections.append(_render_media_summary("Quoted media", record.quote_tweet.media))

    return "\n\n".join(section for section in sections if section).strip()


def _collect_media(record: BookmarkRecord) -> list[EmbeddingMediaRef]:
    refs: list[EmbeddingMediaRef] = []
    refs.extend(_media_refs(record.media, role="parent"))
    if record.quote_tweet:
        refs.extend(_media_refs(record.quote_tweet.media, role="quote"))
    return refs


def _media_refs(items: list[MediaItem], role: str) -> list[EmbeddingMediaRef]:
    refs: list[EmbeddingMediaRef] = []
    for item in items:
        refs.append(
            EmbeddingMediaRef(
                role=role,
                kind=item.kind,
                url=item.url,
                preview_url=item.preview_url,
                alt_text=item.alt_text,
                duration_ms=item.duration_ms,
            )
        )
    return refs


def _render_external_links(links: list[ExternalLink], existing_sections: list[str]) -> str:
    rendered: list[str] = []
    existing_text = "\n".join(existing_sections)
    seen_targets: set[str] = set()
    for link in links:
        target = link.resolved_url or link.url
        if not target:
            continue
        normalized_target = _normalize_url_for_display(target)
        if normalized_target in seen_targets:
            continue
        if (normalized_target and normalized_target in existing_text) or target in existing_text:
            seen_targets.add(normalized_target)
            continue
        display = link.display_text or target
        display = _normalize_link_display(display, normalized_target)
        rendered.append(f"- {display}: {normalized_target or target}")
        if normalized_target:
            seen_targets.add(normalized_target)
    if not rendered:
        return ""
    return "External links:\n" + "\n".join(rendered)


def _render_media_summary(label: str, items: list[MediaItem]) -> str:
    rendered: list[str] = []
    for item in items:
        summary_parts = [item.kind]
        if item.alt_text:
            summary_parts.append(f"alt={item.alt_text}")
        if item.duration_ms:
            summary_parts.append(f"duration_ms={item.duration_ms}")
        target = item.url or item.preview_url
        if target:
            summary_parts.append(target)
        rendered.append("- " + ", ".join(summary_parts))
    if not rendered:
        return ""
    return f"{label}:\n" + "\n".join(rendered)


def _external_urls(links: list[ExternalLink]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for link in links:
        target = link.resolved_url or link.url
        if not target or target in seen:
            continue
        seen.add(target)
        urls.append(target)
    return urls


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.rstrip() for line in normalized.splitlines())
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def _normalize_url_for_display(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if not parsed.scheme or not parsed.netloc:
        return url
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    filtered_pairs = [(key, value) for key, value in query_pairs if key.lower() not in TRACKING_QUERY_KEYS]
    normalized_query = urllib.parse.urlencode(filtered_pairs, doseq=True)
    normalized = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, normalized_query, parsed.fragment))
    return normalized


def _normalize_link_display(display: str, normalized_target: str | None) -> str:
    trimmed = (display or "").strip()
    if not trimmed:
        return normalized_target or display
    return trimmed
