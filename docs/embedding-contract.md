# Embedding Contract

This file defines the normalized document format that sits between bookmark
scraping and embedding generation.

## Goal

Each bookmarked item should become one stable retrieval document that:

- preserves the parent tweet's meaning
- includes quoted child tweet content when present
- can reference parent and quoted media without downloading it yet
- can be regenerated incrementally when the source bookmark changes

## One Bookmark -> One Document

For now, each bookmark produces exactly one embedding document:

- `document_id`: `bookmark:<bookmark_id>`
- `bookmark_id`: original bookmark primary key
- `source_hash`: SHA-256 hash of the bookmark fields that affect retrieval
- `content_text`: normalized text used for text-first retrieval
- `media`: structured media references for later multimodal embedding
- `metadata`: non-embedded fields useful for filtering and result rendering

## content_text Layout

`content_text` is assembled in this order:

1. parent author
2. parent published timestamp
3. parent tweet text
4. quoted author
5. quoted tweet text
6. X-native article body, if available
7. external links
8. compact summaries of parent media and quoted media

This keeps the retrieval text human-readable and deterministic while still
including the strongest semantic signals from quote tweets and article bodies.

## media

The `media` array is a staging format for the multimodal pipeline.

Current status:

- text documents are embedded and searchable now
- image media can now be normalized and embedded into a separate image index
- video media is still preserved as refs only

Each media item stores:

- `role`: `parent` or `quote`
- `kind`: `image`, `video`, `gif`, or `unknown`
- `url`
- `preview_url`
- `alt_text`
- `duration_ms`

## Incremental Rebuild Rule

Embedding documents should be rebuilt when `source_hash` changes.

This lets us:

- resync bookmarks without reprocessing unchanged records
- regenerate embedding docs after scraper improvements
- later regenerate embeddings only for changed documents

## Current Commands

Build or refresh embedding documents:

```bash
uv run lostandfound embed build-docs
```

Generate local vectors for those documents:

```bash
uv run lostandfound embed generate
```

Current behavior: vector generation uses the local text path of
`Qwen3-VL-Embedding-2B` on MLX. The `media` refs are preserved in the document
contract so a later pass can add true image/video embeddings without changing
the rest of the pipeline.

Build image embedding items:

```bash
uv run lostandfound embed build-image-items
```

Generate image vectors:

```bash
uv run lostandfound embed generate-images
```

Inspect one normalized document:

```bash
uv run lostandfound embed show-doc <bookmark_id>
```

Run exact local search:

```bash
uv run lostandfound search "swiftui mac menubar app"
```
