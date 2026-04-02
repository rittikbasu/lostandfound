# Lost & Found

Local search and retrieval for X bookmarks.

## Browser Automation

This project uses `agent-browser` with a project-local daemon home so browser
automation does not depend on global state.

Use the wrapper script instead of calling `agent-browser` directly:

```bash
./scripts/agent-browser open https://example.com
./scripts/agent-browser snapshot -i --json
```

The wrapper sets:

- `AGENT_BROWSER_HOME=./.agent-browser-home`
- `--session lostandfound`

Persistent browser defaults live in `agent-browser.json`.

For authenticated X scraping, launch Chromium with remote debugging so the
project can attach to your logged-in browser session:

```bash
"/Applications/Chromium.app/Contents/MacOS/Chromium" --remote-debugging-port=9222
```

The current extraction workflow and X-specific scraper rules are documented in
`docs/extraction-playbook.md`.

The bookmark-to-embedding normalization contract is documented in
`docs/embedding-contract.md`.

## Python App

Install `uv` if you do not already have it:

```bash
brew install uv
```

Sync the project environment:

```bash
uv sync
```

Initialize the local database:

```bash
uv run lostandfound init-db
```

Start from a clean local DB and immediately run the first full sync:

```bash
uv run lostandfound setup
```

Bookmark data is stored locally in SQLite at `data/lostandfound.sqlite3`.

Sanity-check browser automation through the Python CLI:

```bash
uv run lostandfound browser open https://example.com
uv run lostandfound browser snapshot
```

Extract the currently visible X bookmarks with the list-first strategy:

```bash
uv run lostandfound scrape visible-bookmarks
```

This now prefers the bookmarks page's own GraphQL timeline payload and only
falls back to accessibility-tree parsing when the network payload is missing.

Only open tweet status pages for incomplete records:

```bash
uv run lostandfound scrape visible-bookmarks --enrich-missing --max-status-fetches 3
```

Crawl down the bookmarks feed and persist batches incrementally:

```bash
uv run lostandfound sync --max-scrolls 50
```

The feed crawler now prefers cursor-based pagination from X's bookmarks GraphQL
response and uses the browser only to stay authenticated. It also blocks heavy
media asset requests during feed ingestion so the browser does less work while
XHR/GraphQL requests remain available. A full sync now always does both:

- a shallow feed crawl over the full bookmarks timeline
- a targeted deep pass only for records whose required fields are still missing

If the crawl reaches a provable end condition, stale rows not seen in the fresh
run are deleted safely from SQLite.

The lower-level scraper entrypoint remains available:

```bash
uv run lostandfound scrape bookmarks --max-scrolls 50
```

Fetch full content only for stored X-native article bookmarks:

```bash
uv run lostandfound scrape enrich-articles --limit 10
```

Selectively enrich stored bookmarks from status pages:

```bash
uv run lostandfound scrape enrich-bookmarks --limit 10
```

Force-refresh existing rows after improving the extractor:

```bash
uv run lostandfound scrape enrich-bookmarks --limit 15 --force
```

## Embedding Documents

Build embedding-ready documents from the scraped bookmark records:

```bash
uv run lostandfound embed build-docs
```

Generate vectors locally with the default MLX Qwen3-VL embedding model:

```bash
uv run lostandfound embed generate
```

This currently uses Qwen's local text embedding path and carries image/video
URLs forward as structured refs for the later multimodal pass. The first run
will download the model and print batch progress while vectors are written.

Inspect one normalized embedding document:

```bash
uv run lostandfound embed show-doc <bookmark_id>
```

Run local exact top-k search:

```bash
uv run lostandfound search "css animation thinking indicator"
```

By default, search now fuses the text index with the image index when image
vectors exist. To compare against the text-only baseline:

```bash
uv run lostandfound search "css animation thinking indicator" --text-only
```

Show local DB and index health:

```bash
uv run lostandfound stats
```

Keep the model warm for multiple queries in one CLI session:

```bash
uv run lostandfound search --interactive
```

Search output now includes:

- startup timings for loading the index and model
- per-query timings for embedding and exact search
- a simple confidence label based on the top score
- optional image-score fusion with configurable text/image weights

## Image Embeddings

Normalize bookmark image media into embedding-ready image items:

```bash
uv run lostandfound embed build-image-items
```

Generate local image vectors with the same MLX/Qwen model:

```bash
uv run lostandfound embed generate-images
```

For incremental testing on a small subset:

```bash
uv run lostandfound embed generate-images --limit 10
```

Image media is downloaded on demand into the local cache under
`artifacts/downloads/images` and reused across runs.
