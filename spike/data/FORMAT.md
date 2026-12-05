# Spike data format (all data seats follow this)

App: Creator's House, a revenue dashboard for an independent musician. Home screen = a rose chart,
one wedge per revenue stream. Tools: `spike/data/tools.json` (4 tools). Chart data: `spike/data/chart_fixture.json`.

## Action rows (JSONL, one object per line)

```json
{"query": "show me what spotify paid me", "answers": [{"name": "open_stream", "arguments": {"stream_id": "streaming"}}], "group": "os-streaming-03", "kind": "positive", "tags": ["slang"]}
```

- `query`: what a user types or says to the app. Vary length, tone, slang, typos, word order, voice-style
  phrasing ("uh can you pull up my gigs"). English only.
- `answers`: list with exactly one call for positives; `[]` for every non-positive kind.
  Argument values MUST be from the enums in tools.json. No extra keys.
- `group`: paraphrase-group id. Rows that are rewordings of the same intent share a group
  (e.g. 3–5 rows per group). Groups are what the train/val split is made from.
  Prefix groups with your seat id so ids never collide (e.g. `h1-…`, `h2-…`, `gold-…`).
- `kind`, one of:
  - `positive`: maps to exactly one tool call.
  - `offtopic`: nothing to do with the dashboard ("write me a chorus", "what's the weather"). `[]`.
  - `nearmiss`: sounds like the app but no tool fits ("delete my YouTube stream", "add a new income source",
    "export a PDF of my earnings", "what is a rose chart"). `[]`.
  - `missing_arg`: wants open_stream / highlight_category but names no stream or category
    ("open one of my streams", "highlight a category"). `[]` (the app would ask a follow-up).
- `tags`: free labels, e.g. `slang`, `typo`, `label_wording` (uses the on-screen label like
  "Bandcamp / Direct Sales" or "Licensing / Sync"), `voice`, `short`, `long`.

Rules:
- One intent per row. No mixed intents ("refresh and open youtube"): do not write those.
- "streaming" (stream id) vs "stream" (category): "my streaming money" → open_stream streaming;
  "everything in the stream category" / "streaming and youtube together" → highlight_category stream.
- Do not copy wording from any other seat's file. Do not read other data files in `spike/data/`
  except tools.json, chart_fixture.json and this FORMAT.md.

## Q&A rows (Qwen only)

```json
{"query": "what share of my income is youtube?", "answer_spec": {"type": "stream_share", "stream_id": "youtube"}, "group": "qa-share-yt-01", "kind": "qa"}
```

Never write the numeric answer: a script computes it from the chart data (and from perturbed copies).
`answer_spec.type`, one of:
- `stream_share` {stream_id} – percent of total
- `stream_amount` {stream_id} – money amount
- `category_total` {category} – money amount
- `category_share` {category} – percent of total
- `total` {} – total money
- `top_stream` {} / `bottom_stream` {} – which stream earns most / least
- `rank_of_stream` {stream_id} – 1 = highest
- `compare` {a, b} – which of two streams earns more, and the difference in money
- `count_streams` {category?} – how many streams (optionally in one category)
