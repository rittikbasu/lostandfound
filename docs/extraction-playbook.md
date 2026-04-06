# Extraction Playbook

This file is the project log for browserless X bookmark extraction. It exists
to record what actually works, what breaks, and the rules the scraper should
follow so the workflow stays deterministic.

## Browserless Session

- Read `ct0` and `auth_token` from a supported Chromium-family browser on
  macOS.
- Supported browsers:
  - Arc
  - Chromium
  - Google Chrome
  - Brave
- Prefer the user's default browser if it is Chromium-based.
- Scan profiles for a logged-in X session instead of assuming `Default`.
- Persist the successful browser/profile choice for later runs.
- Fail clearly if the selected profile is not logged into X.
- Do not require remote debugging, DOM inspection, or browser automation.

## Confirmed X Page Structure

### Bookmarks List View

- The bookmarks route is `https://x.com/i/bookmarks`.
- The bookmarks page's own GraphQL request is now the primary feed source:

```text
https://x.com/i/api/graphql/.../Bookmarks?variables={"count":20,...}
```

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
- X-native article bodies are also available in the same payload when the right
  article field toggles are enabled.
- Subsequent pages should be fetched by replaying the same Bookmarks GraphQL
  endpoint with the next bottom cursor.

### Detail View

- For the current corpus, the bookmarks payload is sufficient.
- A separate status-detail pass is optional future fallback work, not part of
  the normal sync path.

## Confirmed Edge Cases

- Some older DB rows contain browser-era HTML-escaped text such as `&amp;` or
  `&lt;`. The browserless payload often returns cleaner decoded text.
- Some older DB rows were more truncated than the current payload.
- Directly fetching an X article page HTML shell is not sufficient. The correct
  source is the bookmarks GraphQL payload with article field toggles enabled.
- External cards are not articles. They should stay as external links only and
  must not be opened or content-fetched during ingestion.

## Scraper Rules

1. Use the bookmarks GraphQL timeline only.
2. Use the bookmarks GraphQL payload as the primary extraction source of truth.
3. Store the feed-level text, media, metrics, quote tweet data, and article
   content immediately.
4. If a link is a `t.co` short URL, resolve it outside X with a redirect-following
   HTTP request. Do not open the status page just to recover the final external
   URL.
5. Extract cleaned structured JSON only. Do not store raw HTML or DOM dumps.
6. Save media URLs and preview URLs during scraping, but keep media download and
   embedding as a separate phase.
7. Treat replies and conversation as optional future enrichment, not part of the core
    bookmark record in v1.
8. Normalize tweet text during feed extraction:
    - replace external `t.co` links with expanded URLs
    - strip media-only `t.co` tails once real media URLs are stored separately
9. Only X-native article data from GraphQL is eligible for article-body
   extraction. External links remain in `external_links` and are never opened.

## Resume Behavior

- Bookmark data is persisted incrementally to SQLite as each batch is discovered.
- If a run stops midway, previously persisted bookmarks are not lost.
- A later run restarts from the top of the timeline and uses bookmark IDs plus
  cursor pagination to determine progress.

## Enrichment Strategy

- Feed crawling uses cursor-based bookmarks pagination.
- Full sync is now a single browserless pass.
- For the current corpus, no second status-detail pass is required.
- Safe stale-row deletion is only allowed after a crawl-complete terminal
  condition such as `timeline_end`, `repeated_cursor`, or `repeated_page`.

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
  - real `pbs.twimg.com` image URL from the bookmarks payload
