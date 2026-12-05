# House AI data format (all data seats follow this)

App: Creator's House, a Mac app where one independent creator runs their work. The "house AI" is a small local model that turns the owner's short typed command into ONE tool call, or refuses/asks. Tools: `tools.json` in this folder (8 tools; read it first, including every enum).

The owner types terse, lowercase, imperative messages, often without punctuation ("approve T347", "whats next", "what are approved?", "pull up all approved tasks", "git status"). Typos, slang and fragments are normal. Card ids look like T471 (letter T plus 2-4 digits); a project may be named in short form ("creators house", "librosa", "bhagdori").

## Rows (JSONL, one object per line)

{"query": "pull up approved cards for creators house", "answers": [{"name": "list_cards", "arguments": {"project": "creators_house", "status": "APPROVED"}}], "group": "SEAT-list-03", "kind": "positive", "tags": ["short"]}

- `query`: what the owner types. English only. Vary length, tone, word order, typos.
- `answers`: exactly one call for positives; `[]` for every non-positive kind. Argument values MUST obey tools.json (enum values exact, no extra keys, omit optional args the query does not state). Card ids upper-case `T` + digits ("card 471" -> "T471").
- `group`: paraphrase-group id (3-5 rewordings of one intent share a group). Prefix groups with your seat id.
- `kind`:
  - `positive`: maps to exactly one tool call.
  - `offtopic`: nothing to do with the House ("say hi", "git status", "write me a poem", "what's the weather"). `[]`.
  - `nearmiss`: sounds like House/queue work but NO tool fits ("delete T471", "drop T415", "what's the revenue this month", "schedule a task", "open the art room", "clear all test data", "push it and close session"). `[]`.
  - `missing_arg`: wants a tool but a required argument is absent or too vague ("approve", "show card", "open", "set T471", "status T471" with no value, "open one of my rooms"). `[]`. Also include `"target_tool": "<tool name>"` (or `null` when the intent itself is unclear, e.g. "show me").
- `tags`: free labels (`short`, `typo`, `slang`, `voice`, `long`, `id_form`, ...).

Rules:
- One intent per row. No mixed intents ("approve T1 and T2", "refresh and open revenue"): do not write those.
- Do not paraphrase-copy the examples in this file; invent your own wordings.
- Do not read any other file in `spike/data/` (or anywhere in the repo) unless your brief names it. Write only the output file your brief names.
