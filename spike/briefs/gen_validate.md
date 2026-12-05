Create ONE file: spike/gen_validate.py (Python 3.10+, standard library only). Do not edit any other file. Do NOT branch, commit, push or open a PR.

Purpose: validate teacher-written JSONL rows, dedupe against the golden set, split by paraphrase group, compute Q&A answers from chart data, write model-ready files.

Inputs (paths relative to spike/, overridable by --data-dir, default "data"):
- tools.json: list of 4 tool objects {name, description, parameters:{type, properties:{<arg>:{type, enum?, description}}, required:[...]}}.
- chart_fixture.json: {"currency":"USD", "categories":[{"id","label",...}], "streams":[{"id","label","sublabel","category_id","icon","gross_minor"}]} (10 streams, 4 categories; gross_minor is integer cents).
- Training files: every data/train_*.jsonl. Rows whose kind is "qa" are Q&A rows; others are action rows.
- Golden file: data/golden_raw.jsonl (mix of action rows and qa rows).

Action row: {"query":str, "answers":list, "group":str, "kind":"positive"|"offtopic"|"nearmiss"|"missing_arg", "tags":list(optional)}.
Valid when: query non-empty str; kind in that set; positive => exactly 1 answer, answer {"name","arguments"} only, name in tools, arguments keys == the tool's properties keys that are required (and no others), each value in that property's enum when enum exists; non-positive => answers == [].
Q&A row: {"query", "answer_spec":{"type",...}, "group", "kind":"qa"}. Valid types and their keys:
stream_share{stream_id}, stream_amount{stream_id}, category_total{category}, category_share{category}, total{}, top_stream{}, bottom_stream{}, rank_of_stream{stream_id}, compare{a,b} (two different stream ids), count_streams{category optional}. Ids must exist in the chart.

compute_answer(spec, chart) -> dict {"value": number|str|list, "unit": "percent"|"money"|"stream"|"count"|"compare", "text": str}:
- total = sum gross_minor. Money is dollars = minor/100, formatted "$1,234.56".
- stream_share / category_share: percent = round(100*part/total, 1); text e.g. "YouTube Revenue is 17.0% of your total revenue."
- stream_amount / category_total / total: unit money, value dollars (float, 2dp); text "Licensing / Sync earned $1,200.00." / "Your Network streams earned $5,820.00." / "Your total revenue is $24,810.00."
- top_stream / bottom_stream: value stream id; text "Your top stream is Streaming ($8,420.00)."
- rank_of_stream: unit count, value int rank (1 = largest gross; ties broken by id); text "Merchandise is #8 of 10 streams."
- compare: unit compare, value [winner_id, diff_dollars]; text "Streaming earned $4,210.00 more than YouTube Revenue."
- count_streams: unit count; text "You have 4 Network streams." / "You have 10 revenue streams."
Labels come from the chart (stream label, category label).

perturb(chart, seed): deep copy; each stream gross_minor = max(1000, round(gross_minor * U(0.4, 1.6))) with random.Random(seed). Deterministic.

Pipeline (main):
1. Load + validate all rows. Invalid rows -> data/rejects.jsonl with a "reason" field. Print counts per file.
2. normalize(q) = lowercase, strip punctuation, collapse whitespace. Drop exact normalized duplicates within training (keep first). Token-set Jaccard >= 0.8 between a TRAINING row and ANY golden row (same row type) -> drop the training row (golden wins); count these as "near_dup_dropped" and write them to data/near_dups.jsonl with the matching golden query.
3. Split training action rows by group: deterministic (random.Random(42) shuffle of sorted unique group ids), 90% of groups -> train, 10% -> val. Same for training Q&A rows.
4. Give every output row a stable "id": "<split>-<index:04d>".
5. Action outputs: each row = {"id","query","tools":<full tools.json list>,"answers","group","kind","tags"}. Files: data/train_actions.jsonl, data/val_actions.jsonl, data/test_actions.jsonl (test = ALL golden action rows; no golden row ever enters train/val).
6. Q&A outputs: each row = {"id","query","chart":<chart dict>,"expected":compute_answer(...),"group","answer_spec"}.
   - train/val: each Q&A row emitted twice: once with the original chart, once with perturb(chart, seed=hash-stable int from the row's group+query, e.g. int(hashlib.md5(...).hexdigest()[:8],16)).
   - test: each golden Q&A row emitted once; rows at even index use the original chart, odd index use perturb(chart, seed=10_000+index).
   Files: data/train_qa.jsonl, data/val_qa.jsonl, data/test_qa.jsonl.
7. Write data/split_report.json: counts per file, per kind, per tool, per answer_spec type, rejects, near_dup_dropped.
8. Exit code 1 if rejects > 5% of all input rows, or if any golden row is invalid; print why.

--selftest flag: run built-in unittest cases (no files needed, build a tiny in-memory chart with 3 streams in 2 categories) that check BEHAVIOUR: invalid enum value rejected; positive with 2 answers rejected; negative with an answer rejected; compute_answer stream_share returns correct rounded percent; compare returns the right winner and diff; rank ties broken by id; perturb deterministic for same seed and differs for different seed; jaccard near-dup drops the training row not the golden row; group split never puts one group in both train and val. Exit 0 only if all pass.

Verify (run from spike/): `python3 gen_validate.py --selftest` must print OK and exit 0. Paste its output in your final message.
