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

The benchmark dataset format and evaluation workflow are documented in
`docs/eval-benchmark.md`.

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

Run the benchmark-backed adaptive mode, which falls back to mixed retrieval when
the text-only top score looks weak:

```bash
uv run lostandfound search "css animation thinking indicator" --adaptive
```

To compare against the plain text-only baseline:

```bash
uv run lostandfound search "css animation thinking indicator"
```

To force the current image-fusion mode:

```bash
uv run lostandfound search "css animation thinking indicator" --image-fusion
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
- optional adaptive routing between text-only and mixed retrieval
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

## Benchmarking

Create an editable benchmark dataset template:

```bash
uv run lostandfound eval init-template
```

Run the benchmark against the current local index:

```bash
uv run lostandfound eval run data/eval/benchmark.json --summary-only
```

Compare text-only, fusion, and adaptive search:

```bash
uv run lostandfound eval run data/eval/benchmark.json --mode text_only --mode fused --mode adaptive --adaptive-threshold 0.66
```

Optionally save the full JSON report:

```bash
uv run lostandfound eval run data/eval/benchmark.json --write-report artifacts/evals/latest.json
```

Sweep text/image fusion weights on the current benchmark:

```bash
uv run lostandfound eval sweep-fusion data/eval/benchmark.json --summary-only
```

## Retrieval Decision

Retrieval modes:

- `text_only`: query and rank using only the text document index
- `fused`: combine text and image scores with fixed weights
- `mixed`: use the multimodal text+image index directly
- `adaptive`: use `text_only` first and fall back to `mixed` only when the top
  text score is weak

The current default retrieval strategy is `adaptive`:

- run `text_only` first
- if the top text score is weak, fall back to `mixed` text+image retrieval

This choice is benchmarked, not intuitive.

Core metrics:

- `MRR@10`: how high the first relevant result appears on average
- `nDCG@10`: how well the whole top-10 ranking is ordered, using graded
  relevance labels

On the current `32`-query benchmark:

| Mode | Notes | MRR@10 | nDCG@10 |
| --- | --- | ---: | ---: |
| `text_only` | strongest plain-text baseline | `0.9084` | `0.8845` |
| `fused` | best sweep result at `text=0.95`, `image=0.05` | `0.8868` | `0.8680` |
| `mixed` | standalone multimodal retriever | `0.6285` | `0.5720` |
| `adaptive` | `text_only` + fallback to `mixed` at `0.66` | `0.9479` | `0.9201` |

Why this happens:

- most bookmark queries are still text-memory queries, so `text_only` remains the strongest baseline
- pure score-fusion gives image evidence too much influence, even at low weights
- `mixed` helps on some visual queries, but it is not strong enough to be the main retriever
- `adaptive` gets the best of both: strong text retrieval by default, visual fallback when the text signal is weak

Current recommendation:

- default search mode: `adaptive`
- fallback threshold: `0.66`
- do not use `fused` as the default
- do not use `mixed` as the default

The current benchmark categories are:

- `tooling`: product, library, framework, or implementation lookups
- `lexical`: exact-term or phrase-heavy queries
- `semantic`: broader memory-style meaning queries
- `visual`: image-led queries where the picture is the main cue
- `quote_tweet`: queries where the remembered content may live in the quoted child tweet
- `ai`: model, tooling, or AI-product specific queries
- `books`: book-cover or book-recommendation retrieval
- `typography`: font, type specimen, and visual text-style queries
