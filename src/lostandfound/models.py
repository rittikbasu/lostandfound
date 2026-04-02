from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Author(BaseModel):
    display_name: str | None = None
    handle: str | None = None
    is_verified: bool | None = None


class Engagement(BaseModel):
    comments: int | None = None
    reposts: int | None = None
    likes: int | None = None
    bookmarks: int | None = None
    views: int | None = None


class MediaItem(BaseModel):
    kind: Literal["image", "video", "gif", "unknown"] = "unknown"
    url: str | None = None
    preview_url: str | None = None
    alt_text: str | None = None
    duration_ms: int | None = None


class ArticlePreview(BaseModel):
    title: str | None = None
    subtitle: str | None = None
    url: str | None = None
    full_content: str | None = None


class ExternalLink(BaseModel):
    display_text: str | None = None
    url: str | None = None
    resolved_url: str | None = None


class QuoteTweet(BaseModel):
    tweet_id: str | None = None
    url: str | None = None
    author: Author = Field(default_factory=Author)
    text: str | None = None
    media: list[MediaItem] = Field(default_factory=list)


class BookmarkRecord(BaseModel):
    schema_version: int = 2
    bookmark_id: str
    tweet_id: str | None = None
    tweet_url: str | None = None
    published_at: str | None = None
    author: Author = Field(default_factory=Author)
    tweet_text: str | None = None
    tweet_full_text_expanded: str | None = None
    quote_tweet: QuoteTweet | None = None
    article_preview: ArticlePreview | None = None
    external_links: list[ExternalLink] = Field(default_factory=list)
    media: list[MediaItem] = Field(default_factory=list)
    engagement: Engagement = Field(default_factory=Engagement)
    scraped_at: str | None = None
    source_view: Literal["list", "status"] = "list"
    needs_status_fetch: bool = False
    missing_fields: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)


class EmbeddingMediaRef(BaseModel):
    role: Literal["parent", "quote"] = "parent"
    kind: Literal["image", "video", "gif", "unknown"] = "unknown"
    url: str | None = None
    preview_url: str | None = None
    alt_text: str | None = None
    duration_ms: int | None = None


class EmbeddingDocumentMetadata(BaseModel):
    tweet_id: str | None = None
    tweet_url: str | None = None
    published_at: str | None = None
    author_display_name: str | None = None
    author_handle: str | None = None
    quote_tweet_id: str | None = None
    quote_tweet_url: str | None = None
    has_article: bool = False
    has_quote: bool = False
    parent_media_count: int = 0
    quote_media_count: int = 0
    external_urls: list[str] = Field(default_factory=list)


class BookmarkEmbeddingDocument(BaseModel):
    schema_version: int = 1
    document_id: str
    bookmark_id: str
    source_hash: str
    content_text: str
    media: list[EmbeddingMediaRef] = Field(default_factory=list)
    metadata: EmbeddingDocumentMetadata = Field(default_factory=EmbeddingDocumentMetadata)


class ImageEmbeddingItem(BaseModel):
    schema_version: int = 1
    media_id: str
    bookmark_id: str
    source_hash: str
    role: Literal["parent", "quote"] = "parent"
    position: int = 0
    source_url: str
    preview_url: str | None = None
    alt_text: str | None = None
    tweet_id: str | None = None
    tweet_url: str | None = None
    author_display_name: str | None = None
    author_handle: str | None = None


class BrowserSnapshot(BaseModel):
    origin: str
    refs: dict[str, dict[str, str]]
    snapshot: str
