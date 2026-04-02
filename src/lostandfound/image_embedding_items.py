from __future__ import annotations

import hashlib
import json

from .models import BookmarkRecord, ImageEmbeddingItem, MediaItem


def build_image_embedding_items(record: BookmarkRecord) -> list[ImageEmbeddingItem]:
    items: list[ImageEmbeddingItem] = []
    items.extend(_build_items_for_media(record, record.media, role="parent"))
    if record.quote_tweet:
        items.extend(_build_items_for_media(record, record.quote_tweet.media, role="quote"))
    return items


def _build_items_for_media(
    record: BookmarkRecord,
    media_items: list[MediaItem],
    *,
    role: str,
) -> list[ImageEmbeddingItem]:
    items: list[ImageEmbeddingItem] = []
    image_position = 0
    for media in media_items:
        if media.kind != "image":
            continue
        source_url = media.url or media.preview_url
        if not source_url:
            continue
        media_id = f"bookmark:{record.bookmark_id}:{role}:image:{image_position}"
        payload_for_hash = {
            "bookmark_id": record.bookmark_id,
            "role": role,
            "position": image_position,
            "source_url": source_url,
            "preview_url": media.preview_url,
            "alt_text": media.alt_text,
            "tweet_id": record.tweet_id,
            "tweet_url": record.tweet_url,
        }
        source_hash = hashlib.sha256(
            json.dumps(payload_for_hash, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        items.append(
            ImageEmbeddingItem(
                media_id=media_id,
                bookmark_id=record.bookmark_id,
                source_hash=source_hash,
                role=role,
                position=image_position,
                source_url=source_url,
                preview_url=media.preview_url,
                alt_text=media.alt_text,
                tweet_id=record.tweet_id,
                tweet_url=record.tweet_url,
                author_display_name=record.author.display_name,
                author_handle=record.author.handle,
            )
        )
        image_position += 1
    return items
