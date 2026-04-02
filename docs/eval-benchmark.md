# Benchmark Eval

Use a graded relevance dataset to measure retrieval quality against the current
local index.

The dataset is plain JSON with one or more labeled queries:

```json
{
  "schema_version": 1,
  "name": "bookmark-search-eval",
  "description": "Real queries from how I remember my saved bookmarks.",
  "queries": [
    {
      "query_id": "css-thinking-indicator",
      "query": "css doodle thinking indicator animation",
      "category": "visual",
      "notes": "Should strongly prefer the bookmarked quote tweet about the thinking indicator.",
      "labels": [
        {
          "bookmark_id": "2039167975387967930",
          "grade": 3,
          "note": "Ideal hit."
        },
        {
          "bookmark_id": "2036342545714708801",
          "grade": 1,
          "note": "Only somewhat related if it appears."
        }
      ]
    }
  ]
}
```

Grades:

- `3`: ideal result
- `2`: clearly relevant
- `1`: somewhat relevant
- `0`: known distractor or intentionally weak match

Suggested query categories:

- `lexical`: exact-term or phrase-heavy queries
- `semantic`: broader memory-style meaning queries
- `visual`: image-led queries where the picture is the main cue
- `quote_tweet`: queries where the remembered content may live in the quoted child tweet
- `article`: long-form or article-body retrieval
- `tooling`: product, library, framework, or implementation lookups
- `inspiration`: aesthetic or open-ended creative references

The benchmark runner reports:

- `hit_rate_at_k`: how often any labeled relevant result appears in the top-k
- `strong_hit_rate_at_k`: how often a grade `2` or `3` result appears in the top-k
- `recall_at_k`: how much of the labeled relevant set appears in the top-k
- `strong_recall_at_k`: how much of the strong relevant set appears in the top-k
- `mrr_at_k`: how high the first relevant result appears on average
- `strong_mrr_at_k`: how high the first strong relevant result appears on average
- `ndcg_at_k`: how well the whole top-k ranking is ordered using graded relevance
- per-category breakdowns
- failure cases where no strong match appears near the top

Recommended workflow:

1. Create the template:
   `uv run lostandfound eval init-template`
2. Edit the generated JSON with real queries and graded labels.
3. Run the benchmark:
   `uv run lostandfound eval run data/eval/benchmark.json --summary-only`
4. Compare modes:
   `uv run lostandfound eval run data/eval/benchmark.json --mode text_only --mode fused --mode adaptive --adaptive-threshold 0.66`

Current practical guidance:

- `text_only` is still the safest lexical/semantic baseline.
- `fused` can help a little, but usually only at low image weights.
- `mixed` should be treated as an experiment, not the default.
- `adaptive` is the best current mode on this benchmark: it keeps text-only as
  the default path, but switches to mixed retrieval only when the text-only top
  score falls below a chosen threshold.
