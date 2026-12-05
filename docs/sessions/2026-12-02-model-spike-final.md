# Needle 3 vs Qwen3-1.7B on the Creator's House rose chart: final write-up (2026-12-02)

Spike branch `spike/needle-vs-qwen-rosechart`, work in `spike/`. Nothing committed. Numbers: `spike/results/RESULTS.md`; decisions and history: `docs/sessions/2026-12-01-model-spike-decisions.md`.
All latency and RAM figures are from a Mac M4 16 GB, greedy decoding. **Not verified: on device.**

## Verdict

**UPDATE after Opus condition B (second fresh held-out set, scored once): Qwen v2 rejects 85.1% [79.5, 89.4] there, so the 90% bar is NOT confirmed. Strict-rule outcome: no winner. Qwen v2 is still the clear leader and the only viable candidate (Needle 14.9% rejection, 51.4% exact on the same set). Pooled rejection over all three sets: 288/327 = 88.1% [84.1, 91.2]; weak spots: missing-arg 77.5%, near-miss 85.5%. See "Condition B" at the end.**

**Qwen3-1.7B (tuned, v2) was the provisional, post-hoc winner before that check (Opus-high: approved with conditions, see docs/reviews/2026-12-02-training-chain-opus-high-verdict.md).** Under the protocol as pre-registered (golden set only, scored once) the result was "no winner"; the winner status comes from the data fix and the held-out check. The row labelled "Off-topic rejection" counts all non-positive kinds (off-topic, near-miss, missing-arg). It beats Needle 3 by 31 pp on exact-call accuracy (needed >5 pp) and clears the 90% off-topic-rejection bar unfused (91.7%, CI 82-96). Fused into one model it scores 86.7%, below the bar; that 3-row difference is not significant. Needle fails the bar at 33% however it is trained here (4 or 10 epochs).

| | Needle 3 base | Needle 3 tuned (10 ep) | Qwen base | Qwen tuned v1 | **Qwen tuned v2** |
|---|---|---|---|---|---|
| Exact call (160 positives) | 28.7% | 56.2% [49,64] | 45.0% | 76.9% | **87.5% [82,92]** |
| Off-topic rejection (60) | 80.0% (gated) | 33.3% (counted, ungated) | 85.0% | 86.7% | **91.7% [82,96]** |
| False rejection of real commands | 48.1% | 0.0% | 32.5% | 10.0% | 3.1% |
| Median / p95 latency | 43 / 75 ms | 34 / 42 ms | 1719 / 4719 ms | 884 / 939 ms | 1297 / 1398 ms |
| Model file | 35.3 MB | 63.4 MB | 939 MB | 939 MB + 20 MB adapter | 939 MB + 19 MB adapter (fused: 948 MB) |
| Peak memory (process, this Mac) | 23 MB (RSS) | 153 MB (RSS) | ~2.0 GB | ~2.6 GB | ~2.6 GB (footprint) |

Needle's counted score is the ungated variant (pre-registered): local LoRA tuning leaves the confidence head untrained, so gating is not usable. Gated tuned Needle rejects 60% of off-topic rows but wrongly refuses 25% of real commands. RAM figures for Needle and Qwen come from different measures and are indicative only.

McNemar (paired, golden set): Qwen v2 vs Needle 10 ep, exact call p = 2e-13, rejection p = 6e-10. Qwen v2 vs v1, exact call p = 5e-4; rejection change not significant (p = 0.55).

## How the winner was reached

1. Same 4 tools (open_stream, highlight_category, refresh_dashboard, open_dashboard), same queries, golden set the only test set, unparseable output counts as wrong, training rows within 0.8 token-Jaccard of a golden row dropped.
2. Needle first, then Qwen v1: Qwen led by 33 pp but rejected only 86.7%, because it called a tool on vague requests ("open one of my streams", 3/10 handled).
3. More Needle training (4 to 10 epochs) lifted exact calls 12 pp but rejection stayed at 33%.
4. Qwen v2: added 104 teacher rows (80 vague missing-argument queries, 24 contrast positives) and retrained with the same hyperparameters. Golden: missing-arg 3/10 to 10/10, rejection 91.7%.
5. Validity check: those rows were written after the teacher had read the golden missing-arg failures, so the golden gain is test-informed. A fresh Haiku seat that saw only the format and tool files wrote 120 new queries (105 kept after dropping 15 duplicates). On them v2 rejects 93.1% (95% CI 85 to 97; missing-arg 24/28 vs 5/28 for v1), with 33/33 positives right and 0/33 false rejections. It holds on one fresh 105-row set (missing-arg 86%, CI lower bound below 90%).

## Q&A: is Qwen worth ~1 GB more?

Needle cannot answer questions about the chart (actions only, by design). Qwen can, scored on 40 questions against values computed from the chart data:

| | Q&A accuracy |
|---|---|
| Qwen base | 15% (6/40) |
| Qwen tuned v1 | 47.5% (19/40) |
| Qwen tuned v2 | 65% (26/40) [50,78] |

By type for v2: counts 7/8, which-stream 7/8, money 9/12, percent 3/8, compare 0/4. A 65% score is not trustworthy for money or percentages. **Judgment, not measured:** the 1 GB (about 15x Needle's file, about 2.6 GB at run time) is justified by action accuracy alone only if 56% (Needle) is unacceptable, which it very likely is. For numbers the app should compute them itself and use the model only to pick the question, so the Q&A score should not be what decides shipping.

## Caveats

- One seed, one Needle configuration (lr 3e-4, batch 8, LoRA rank 16, 10 epochs), one Qwen configuration (540 iterations, best checkpoint by validation loss).
- Needle was not retrained on the 104 new rows and was not run on the held-out set. The gap is too large for that to change the verdict, but the comparison is not perfectly even.
- Qwen v2 near-miss rejection regressed on golden (19/20 to 15/20) but held at 27/28 on the held-out set.
- The held-out positives are simpler than golden, so its exact accuracy (100%) is not comparable to the golden 87.5%.
- The tuned Needle file is 35.3 MB (base) vs 63.4 MB (tuned): the published base stores 115 tensors at 2 bits and the local build can only write 4 bits. Precision, not tuning, adds the size, so the base-to-tuned accuracy gain (28.7% to 56.2%) mixes tuning with higher precision. A clean split needs a 4-bit base run.
- Qwen outputs are parsed strictly (`<tool_call>` format); no lenient re-parse was needed (0 parse failures).
- Nothing was measured on a phone. Latency and memory on device are open.

## Pending

1. Phone-class check (latency and memory) of Qwen v2 and tuned Needle.
2. Fix Qwen near-miss regression if it matters (add near-miss contrast rows).
3. Commit the spike branch (owner decision; nothing committed yet). Needle Flutter integration stays owner-written.

## Size and memory (Opus-reviewed 2026-12-02)

See `docs/reviews/2026-12-02-needle-size-evidence.md`, `docs/reviews/2026-12-02-qwen-memory-evidence.md`, `docs/reviews/2026-12-02-size-capability-opus-verdict.md`.
- Needle +28.1 MB = 115 tensors re-exported from 2 bits to 4 bits when a LoRA is merged (minus 37 KB of dropped confidence-head tensors).
- Qwen +0.64 GB = unfused LoRA adapter at run time (weights only +20 MB); fusing returns peak to 1.65 GB. Fused golden rejection 86.7% (below the 90% bar, within noise of 91.7%); re-run the held-out set on the fused model before choosing it.

## Conditions before this is final (Opus high)
A. Score the held-out set on fused v2, or name unfused as the build to ship (cheap). B. A second fresh held-out set with 150+ non-positive rows, v2 frozen, scored once (medium). D. Confirm Needle decodes greedily (cheap). E. Score Needle on its own training non-positive rows to tell toolchain failure from generalisation failure (cheap). Without the test-informed rows v2 is exactly 90.0% (45/50) on golden; pooled with held-out 92.4% [87,96], roughly 70-75% confidence the true rate is at least 90%.

## Opus conditions A, D, E: results (2026-12-02)

- **A. Fused v2 on the 105-row held-out set:** exact 32/33, rejection 58/72 = 80.6% [70,88] (missing-arg 20/28, near-miss 22/28, off-topic 16/16) vs unfused 67/72 = 93.1%. Paired: 9 rows rejected only by unfused, 0 the other way, McNemar p = 0.004. Fusing (re-quantizing to 4 bit) hurts rejection. **Ship unfused** (2.6 GB peak) or re-fuse differently (de-quantized fuse, not tested); the fused 1.65 GB build does not clear the bar.
- **D. Needle decoding:** two runs on 60 golden rows gave identical calls and confidence on 60/60 (deterministic; consistent with greedy; the CLI default is temperature 0).
- **E. Needle on rows it trained on** (166 rows of the original 344-row training set: 74 positives, 92 non-positives): exact 64.9%, rejection 21/92 = 22.8% (missing-arg 0/13, near-miss 14/40, off-topic 7/39). Needle's training data included 96 no-call rows (28%), so this is not missing negatives: Needle does not learn the no-call behaviour here even on its own training rows (underfitting or a limit of the gated design), not just a generalisation failure.

## Condition B: second fresh held-out set (2026-12-02)

230 rows (35 positives, 195 non-positives), fresh Haiku seat, near-duplicates dropped, Qwen v2 unfused frozen, scored once.
- Qwen v2: exact 35/35, rejection 166/195 = 85.1% [79.5, 89.4] (missing-arg 62/80 = 77.5%, near-miss 65/76 = 85.5%, off-topic 39/39), false rejection 0/35.
- Needle 10 ep ungated: exact 18/35 = 51.4%, rejection 29/195 = 14.9% (missing-arg 0/80).
- Evidence ranking for v2 rejection: golden 91.7% (test-informed), held-out 1 93.1%, held-out 2 85.1%; pooled 88.1% [84.1, 91.2]. The more varied, harder set is below the bar; the lead over Needle is not in doubt.
- Reading: the missing-arg and near-miss data are still too thin. Next options: (a) another fresh-seat data round for those kinds, retrain, validate on a third untouched set; (b) accept "no strict-rule winner, Qwen preferred" and ship unfused; (c) change the bar (owner decision, post-hoc).

## Decision (owner, 2026-12-02): ship unfused
Ship Qwen3-1.7B v2 unfused: 4-bit MLX base (939 MB) + adapter `spike/models/qwen-adapter/best` (19 MB), peak ~2.6 GB on this Mac. Shipped with the known gaps above (rejection 88.1% pooled, missing-arg weakest) and no phone measurement. Follow-ups if wanted: missing-arg/near-miss data round, phone-class memory/latency check.
