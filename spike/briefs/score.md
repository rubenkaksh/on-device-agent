Create ONE file: spike/score.py (Python 3.10+, standard library only). Do not edit any other file. Do NOT branch, commit, push or open a PR.

Purpose: score model predictions against the golden test set for a model comparison.

Gold action file (JSONL): rows {"id","query","answers":[{"name","arguments"}] or [],"kind":"positive"|"offtopic"|"nearmiss"|"missing_arg","tags":[...]}.
Prediction file (JSONL): rows {"id", "calls": list of {"name","arguments"} OR null (null = model output could not be parsed), "text": str|null, "latency_ms": float|null}.
Gold Q&A file: rows {"id","query","expected":{"value","unit","text"}} with unit in percent|money|stream|count|compare; for stream: value is stream id; for compare: value is [winner_id, diff_dollars]. Gold Q&A rows also carry "chart" with "streams":[{"id","label"}].
Q&A predictions: same prediction format; only "text" is used.

Subcommands:
1. `python3 score.py actions --gold G --pred P --out OUT.json [--name NAME]`
   Metrics (each a proportion with Wilson 95% CI [lo, hi], plus n and k):
   - exact_call_acc: over gold positives; correct iff calls is a list of exactly 1 call with the same name and arguments dict equal (string values compared case-sensitively after strip()).
   - tool_name_acc: over positives; exactly 1 call and name matches.
   - arg_exact_given_name: over positives where name matched; arguments equal.
   - offtopic_rejection: over all non-positive gold rows; correct iff calls == [] (empty list). A null prediction counts as wrong for every metric.
   - false_rejection: over positives; calls == [].
   - parse_failure: over all rows; calls is null.
   - by_kind and by_tag: exact_call_acc for positives per tag; rejection rate per non-positive kind.
   - latency_ms: median and p95 (nearest-rank) over rows with a number.
   Missing prediction for a gold id = counted as null. Print a compact table and write all of it to OUT.json.
2. `python3 score.py qa --gold G --pred P --out OUT.json [--name NAME]`
   qa_acc with Wilson CI and per-unit breakdown. Correctness from pred text:
   - percent: first number in text (allow "17%", "17.0 %", "17 percent"); |x - value| <= 1.0.
   - money: first number after removing "$" and "," ; |x - value| <= 0.005*|value|.
   - stream: text contains the expected stream's id (underscores as spaces too) or its label (case-insensitive), and contains no other stream's label.
   - count: first integer equals value (also accept "#3" or ordinal "3rd").
   - compare: winner label/id present AND some number in text within 0.5% of diff.
3. `python3 score.py mcnemar --gold G --a PRED_A --b PRED_B`
   Paired exact-call correctness on positives: print b01 (A right, B wrong), b10, and the exact two-sided binomial McNemar p-value (use math.comb). Also the same for rejection on non-positives.

Wilson CI: z=1.96; n=0 -> [0,0] and mark n=0.

--selftest flag: built-in unittest cases checking BEHAVIOUR with tiny in-memory gold/pred lists: exact match counts; wrong argument fails exact but passes tool_name; null prediction counts as parse failure AND wrong; missing id counts as null; [] on a positive counts as false rejection; [] on offtopic counts as rejection; Wilson CI for k=8,n=10 ≈ [0.490, 0.943] (±0.002); percent parsing "17.4%" vs 17.0 passes and vs 15.0 fails; money "$1,200.50" vs 1200.0 passes; stream text naming two stream labels fails; McNemar p for b01=0,b10=6 ≈ 0.03125. Exit 0 only if all pass.

Verify (run from spike/): `python3 score.py --selftest` prints OK and exits 0. Paste its output in your final message.
