# Extraction Playbook

This file is the project log for browser automation and X bookmark extraction.
It exists to record what actually works, what breaks, and the rules the scraper
should follow so the workflow stays deterministic.

## Browser Session

- Use Chromium, not Arc.
- Launch Chromium with remote debugging enabled:

```bash
"/Applications/Chromium.app/Contents/MacOS/Chromium" --remote-debugging-port=9222
```

- `agent-browser.json` is configured to attach to `9222`.
- Use the project wrapper so the browser home and session stay local to this
  repo:

```bash
./scripts/agent-browser open https://x.com/i/bookmarks
./scripts/agent-browser snapshot -i --json
```

## Reliable Commands

- Open bookmarks:

```bash
./scripts/agent-browser open https://x.com/i/bookmarks
```

- Snapshot current page:

```bash
./scripts/agent-browser snapshot -i --json
```

- Do not depend on `wait --load networkidle` for X. The page behaves like a
  long-lived SPA and often never reaches a clean global idle state.
- Use short explicit waits after navigation or clicks:

```bash
./scripts/agent-browser wait 1500
```

## Confirmed X Page Structure

### Bookmarks List View

- The bookmarks route is `https://x.com/i/bookmarks`.
- The bookmarks page's own GraphQL request is now the primary feed source:

```text
https://x.com/i/api/graphql/.../Bookmarks?variables={"count":20,...}
```

- Visible bookmark cards appear as `role="article"` entries in the snapshot.
- The scraper should prefer the bookmarks GraphQL payload because it already
  contains:
  - canonical tweet IDs
  - timestamps
  - likes/reposts/replies/bookmarks/views
  - quote tweet structure
  - quoted child tweet media
  - expanded external URLs
  - image URLs
  - video variants, thumbnails, and duration
- After the first bookmarks request is captured, subsequent pages should be
  fetched by replaying the same Bookmarks GraphQL endpoint with the next bottom
  cursor, not by forcing more UI scrolls.
- Each article usually contains:
  - author display name
  - handle
  - post date
  - visible tweet text
  - visible external links
  - media placeholder or image link
  - engagement counts for replies, reposts, likes, bookmarks, and views
- The search box appears as `Search Bookmarks`.

### Detail View

- Canonical extraction should happen on the tweet status page, not only on the
  list card.
- Status-page enrichment should be API-first:
  - inspect X's own `TweetResultByRestId` response first
  - fall back to `TweetDetail` if needed
  - use DOM extraction only if the API response still leaves holes
- The API payload exposes cleaner data for:
  - full tweet text
  - precise timestamp
  - bookmark count
  - image URLs
  - video URLs, thumbnails, and durations
  - X-native article previews when present
  - quoted tweet structure

## Confirmed Edge Cases

- Clicking a media-heavy card from bookmarks can land on `/photo/1` instead of
  the canonical tweet status page.
- If that happens, normalize the URL by stripping the `/photo/<n>` suffix and
  reopen the canonical status URL.
- For many video posts, the snapshot shows `The media could not be played.
  Reload`.
- This is a browser codec issue in the current Chromium build, not a missing X
  media asset. X still exposes the real video variants in `TweetResultByRestId`,
  so the scraper should read video URLs and thumbnails from the API payload
  instead of depending on the rendered player.
- Some long tweets expose `Show more` controls that must be clicked to expand
  the text.
- Some X-native articles appear only as previews on the card and require a
  clickthrough to capture the full content.
- External cards are not articles. They should stay as external links only and
  must not be opened or content-fetched during ingestion.

## Scraper Rules

1. Use the bookmarks page only. Do not open individual tweets during the hot
   path unless the record is still incomplete afterward.
2. Use the bookmarks GraphQL payload as the primary extraction source of truth.
3. Use the accessibility snapshot as a fallback and validation layer, not the
   primary data source.
4. Store the feed-level text, media, and metrics immediately.
5. Recover underlying link targets from list view with:

```bash
./scripts/agent-browser get attr @e110 href
```

6. If a link is a `t.co` short URL, resolve it outside X with a redirect-following
   HTTP request. Do not open the status page just to recover the final external
   URL.
7. Open the canonical status page only when the bookmarks payload still leaves
   a record incomplete.
   Current enrichment triggers:
   - missing canonical status URL
   - missing tweet text
   - missing quoted child tweet or quoted child media
   - missing real media URLs for media entities already signaled by the feed
8. Extract cleaned structured JSON only. Do not store raw HTML or DOM dumps.
9. Save media URLs and preview URLs during scraping, but keep media download and
   embedding as a separate phase.
10. Treat replies and conversation as optional enrichment, not part of the core
    bookmark record in v1.
11. Normalize tweet text during feed or status enrichment:
    - replace external `t.co` links with expanded URLs
    - strip media-only `t.co` tails once real media URLs are stored separately
12. During feed crawling, block heavyweight asset domains such as
    `pbs.twimg.com` and `video.twimg.com` so the browser is not spending time
    rendering media we already have as structured URLs in the feed payload.
13. Only X-native article pages are eligible for article-body enrichment.
    External links remain in `external_links` and are never opened.

## Resume Behavior

- Bookmark data is persisted incrementally to SQLite as each batch is discovered.
- If a run stops midway, previously persisted bookmarks are not lost.
- A later run does not restore the exact scroll pixel position.
- Instead, it reopens bookmarks from the top, recognizes already-stored
  bookmark IDs, skips them logically, and continues scrolling until it reaches
  unseen cards.
- This is the safer resume strategy for X because scroll position is brittle but
  stored bookmark IDs are durable.

## Enrichment Strategy

- Feed crawling stays list-first.
- Feed crawling now uses cursor-based bookmarks pagination whenever the initial
  Bookmarks request and its bottom cursor are available.
- Full sync is now two-phase in one command:
  - shallow full feed crawl first
  - deep targeted enrichment second
- Status-page revisits are a second phase, not part of the hot path.
- Stored bookmarks are enriched selectively based on heuristics such as:
  - clearly incomplete list-view records
  - article-style cards
  - malformed stored text that still looks like a date/header artifact
- Safe stale-row deletion is only allowed after a crawl-complete terminal
  condition such as `timeline_end`, `repeated_cursor`, or `repeated_page`.
- When the extractor improves, use a forced migration refresh so older DOM-based
  rows are rewritten from the API path:

```bash
./.venv/bin/lostandfound scrape enrich-bookmarks --limit 15 --force
```

- Use:

```bash
./.venv/bin/lostandfound scrape enrich-bookmarks --limit 10
```

## Known Good Example

- Bookmark card:
  - Thomas Ricouard
  - `@Dimillian`
  - `Mar 24`
  - `github.com/Dimillian/Skil`
- Bookmark click initially opened:
  - `https://x.com/Dimillian/status/2036342545714708801/photo/1`
- Canonical status URL:
  - `https://x.com/Dimillian/status/2036342545714708801`
- Canonical page exposed:
  - full tweet text
  - `7:21 AM · Mar 24, 2026`
  - `9` replies
  - `11` reposts
  - `216` likes
  - `249` bookmarks
  - `16.5K+` views
  - resolved GitHub link
  - real `pbs.twimg.com` image URL from the status payload
