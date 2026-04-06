# Lost & Found

Local search and retrieval for X bookmarks.

## Browserless X Auth

Bookmark sync is browserless. The CLI reads your logged-in X session cookies
from a supported Chromium-family browser on macOS and calls X's bookmarks
GraphQL endpoint directly.

Supported browsers:

- Arc
- Chromium
- Google Chrome
- Brave

By default the CLI auto-detects installed browsers, prefers your default
browser if it is Chromium-based, scans profiles for a logged-in X session, and
remembers the successful browser/profile for later runs in `data/x-session.json`.
If the preferred browser has multiple logged-in X profiles, it asks you to
choose once. You can override that with `--browser`, `--chrome-user-data-dir`, and
`--chrome-profile-directory`.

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

Check cookie auth and first-page extraction:

```bash
uv run lostandfound doctor
```

The first cookie-backed run may trigger a macOS Keychain prompt so the CLI can
read the browser's Safe Storage key and decrypt the X session cookies. Choose
`Always Allow` if you want future runs to stop prompting. The CLI persists only
the selected browser/profile and Safe Storage item metadata; it does not store
the decrypted X cookies on disk.

Crawl down the bookmarks feed and persist batches incrementally:

```bash
uv run lostandfound sync --max-scrolls 50
```

The feed crawler uses cursor-based pagination from X's bookmarks GraphQL
response. Article content comes from the same payload, so the normal sync path
does not need a second browser-based enrichment pass.

If the crawl reaches a provable end condition, stale rows not seen in the fresh
run are deleted safely from SQLite.

The lower-level scraper entrypoint remains available:

```bash
uv run lostandfound scrape bookmarks --max-scrolls 50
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

Compare Matryoshka-style lower-dimension truncation on the current benchmark:

```bash
uv run lostandfound eval sweep-dimensions data/eval/benchmark.json --summary-only
```

When comparing approaches, focus on:

- ranking quality: `MRR@10`, `ideal hit rate@10`, `nDCG@10`
- average query time
- total in-memory vector footprint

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
- `ideal hit rate@10`: how often at least one grade `3` result appears in the top 10
- `nDCG@10`: how well the whole top-10 ranking is ordered, using graded
  relevance labels

Why we track all three:

- `MRR@10` tells us whether the first good result shows up quickly
- `ideal hit rate@10` tells us whether the best answer is present at all
- `nDCG@10` tells us whether the whole results page is ordered well, not just the first hit

On the current `32`-query benchmark:

| Mode | Notes | MRR@10 | Ideal Hit Rate@10 | nDCG@10 |
| --- | --- | ---: | ---: | ---: |
| `text_only` | strongest plain-text baseline | `0.9084` | `1.0000` | `0.8845` |
| `fused` | best sweep result at `text=0.95`, `image=0.05` | `0.8868` | `1.0000` | `0.8680` |
| `mixed` | standalone multimodal retriever | `0.6285` | `0.5938` | `0.5720` |
| `adaptive` | `text_only` + fallback to `mixed` at `0.66` | `0.9479` | `1.0000` | `0.9201` |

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

Dimension note:

- `eval sweep-dimensions` is a useful Matryoshka-style proxy because Qwen3-VL-Embedding supports user-defined output dimensions from `64` to `2048`
- the current sweep truncates stored/query vectors to the first `N` dimensions and renormalizes them
- that makes the sweep directionally useful for storage/quality tradeoffs, but it is still not the same as regenerating a native lower-dimension index

The current benchmark categories are:

- `tooling`: product, library, framework, or implementation lookups
- `lexical`: exact-term or phrase-heavy queries
- `semantic`: broader memory-style meaning queries
- `visual`: image-led queries where the picture is the main cue
- `quote_tweet`: queries where the remembered content may live in the quoted child tweet
- `ai`: model, tooling, or AI-product specific queries
- `books`: book-cover or book-recommendation retrieval
- `typography`: font, type specimen, and visual text-style queries

## Dimension Sweep

Current benchmark command:

```bash
uv run lostandfound eval sweep-dimensions data/eval/benchmark.json --summary-only
```

The current sweep is a truncation proxy over the stored vectors, so it is useful
for directional storage/quality decisions but is still not the same as
regenerating a native lower-dimension index.

On the current `32`-query benchmark:

| Dims | Bytes / Vector | Text MRR@10 | Text nDCG@10 | Adaptive MRR@10 | Adaptive nDCG@10 | Mixed MRR@10 | Mixed nDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2048` | `8192` | `0.9084` | `0.8845` | `0.9479` | `0.9201` | `0.6285` | `0.5720` |
| `1536` | `6144` | `0.9068` | `0.8870` | `0.9180` | `0.8983` | `0.6102` | `0.5599` |
| `1024` | `4096` | `0.8834` | `0.8653` | `0.8951` | `0.8784` | `0.6112` | `0.5618` |
| `768` | `3072` | `0.8802` | `0.8568` | `0.8958` | `0.8767` | `0.6057` | `0.5614` |
| `512` | `2048` | `0.8945` | `0.8635` | `0.8906` | `0.8622` | `0.5625` | `0.5307` |
| `256` | `1024` | `0.8472` | `0.8377` | `0.8722` | `0.8553` | `0.5703` | `0.5370` |

Current recommendation:

- keep `2048` dimensions for the shipped `adaptive` mode
- `1536` is the only lower-dimension option that looks remotely acceptable, and
  only for a storage-optimized `text_only` variant
- `1024` and below are clear quality regressions on this benchmark
