# Needle 3 vs Qwen3-1.7B on the Creator's House rose chart (2026-12-02)
Golden test set: 220 action rows (160 positive, 30 off-topic, 20 near-miss, 10 missing-arg) + 40 Q&A. Mac M4 16 GB, greedy decoding.
All latency/RAM numbers: not verified: on device. 95% Wilson CIs in brackets.

| Run | Exact call | Off-topic rejection | False rejection | Parse fail | Median / p95 ms | Peak RAM | File |
|---|---|---|---|---|---|---|---|
| Needle base (shipped, gated) | 28.7% [22,36] | 80.0% | 48.1% | 1.8% | 43 / 75 | 23 MB | 35.3 MB |
| Needle tuned, counted (ungated) | 43.8% [36,52] | 33.3% | 0.0% | 5.5% | 40 / 52 | 21 MB | 63.4 MB |
| Needle tuned, gated (info) | 37.5% | 66.7% | 32.5% | 5.5% | 40 / 52 | 21 MB | 63.4 MB |
| Needle tuned 10 epochs, counted (ungated) | 56.2% [49,64] | 33.3% | 0.0% | 0.0% | 34 / 42 | 153 MB (process RSS via /usr/bin/time; not comparable to other rows) | 63.4 MB |
| Needle tuned 10 epochs, gated (info) | 46.9% | 60.0% | 25.0% | 0.0% | 34 / 42 | | 63.4 MB |
| Qwen base | 45.0% [38,53] | 85.0% | 32.5% | 0% | 1719 / 4719 | 1.97 GB | 939 MB |
| Qwen tuned (iter 240) | 76.9% [70,83] | 86.7% [76,93] | 10.0% | 0% | 884 / 939 | 2.60 GB | 939 MB + 20 MB adapter |
| Qwen tuned v2 (iter 540, +h4 vague-arg data) | 87.5% [82,92] | 91.7% [82,96] | 3.1% | 0% | 1297 / 1398 | 2.59 GB unfused, 1.96 GB fused (process footprint) | same adapter size |

Qwen tuned Q&A: 47.5% (19/40) vs base 15% (128 tokens). Weak: compare 0/4, percent 2/8.
McNemar tuned Qwen vs tuned Needle: exact call b01=62 b10=9, p=7e-11; rejection p=4e-9.
Qwen tuned rejection by kind: off-topic 30/30, near-miss 19/20, missing-arg 3/10 (it calls a tool instead of asking).

Rule: exact call decides (Qwen leads by 33 pp, >5 pp); both tuned models need >=90% rejection. Needle 33%: fails. Qwen 86.7% overall: fails by 3.3 pp (CI spans 90); without missing-arg rows it is 49/50.
Verdict by the strict rule: no winner yet; Qwen is the only candidate and its shortfall is only the missing-arg rows.
Caveats: one Needle config (4 epochs, lr 3e-4, batch 8, max-len 640, 172 steps, final loss 0.056); one seed; Qwen strict parse.


Needle 10 epochs (430 steps, final loss 0.026): exact 56.2% (+12 pp vs 4 epochs), rejection still 33.3% (ungated). McNemar Qwen vs Needle e10: exact b01=42 b10=9, p=3e-6; rejection p=4e-9. Qwen still leads by 20.7 pp (>5 pp); Needle still fails the 90% bar; verdict unchanged: no winner under the strict rule, Qwen ahead on accuracy. Gated Needle e10 rejects 60% but falsely rejects 25% of real commands.

Qwen v2 (data fix): exact 87.5% (+10.6 pp vs v1), rejection 55/60 = 91.7%: missing-arg 10/10 (was 3/10), off-topic 30/30, near-miss 15/20 (was 19/20, a regression). False rejection 3.1%. Q&A 65% (26/40, was 47.5%). McNemar v2 vs Needle e10: exact p=2e-13; v2 vs v1: exact p=5e-4, rejection p=0.55 (not significant). Rule: Qwen v2 leads by 31 pp and clears the 90% bar; Needle (33%) does not => Qwen v2 wins under the strict rule.
CAVEAT (validity): the h4 training rows were written AFTER the teacher read the 10 golden missing-arg queries and Qwen v1 failures on them. Near-dup filter (Jaccard 0.8) dropped only 1 extra row, but phrasing overlaps in style, so the missing-arg 10/10 and the 90% pass are test-informed, not clean. The 91.7% sits 1.7 pp over the bar with a CI of [82,96]. Needle was not retrained on h4. A clean confirmation needs fresh held-out missing-arg queries written without seeing the golden set.
CLEAN HELD-OUT CHECK (Qwen v2, 105 rows written by a fresh Haiku seat that saw only FORMAT.md + tools.json; 15 of 120 rows dropped as >=0.8 token-Jaccard duplicates of train/val/golden; file data/heldout_clean.jsonl): v2 exact 33/33 positives (100%, CI [90,100], easier than golden); rejection 67/72 = 93.1% [85,97] (missing-arg 24/28 = 85.7%, near-miss 27/28, off-topic 16/16); false rejection 0/33. v1 on the same file: exact 93.9%, rejection 66.7% (missing-arg 5/28). Confirms the data fix generalises: missing-arg 18% -> 86% on unseen phrasing. v2's rejection clears 90% on point estimate (93.1%) but the CI lower bound (85%) does not; positives here are simpler than golden, so exact accuracy is not comparable to the golden 87.5%. Needle not run on this set.

## Second fresh held-out set (Opus condition B, scored once, Qwen v2 frozen), 2026-12-02

Fresh Haiku seat (read only FORMAT.md + tools.json), 240 rows, 230 kept after near-duplicate filter (35 positives, 195 non-positives: 80 missing-arg, 76 near-miss, 39 off-topic). File: data/heldout2_clean.jsonl.

| | Exact call | Non-positive rejection | missing-arg | near-miss | off-topic | False rejection |
|---|---|---|---|---|---|---|
| Qwen v2 (unfused) | 35/35 | 166/195 = 85.1% [79.5, 89.4] | 62/80 = 77.5% | 65/76 = 85.5% | 39/39 | 0/35 |
| Needle 10 ep (ungated) | 18/35 = 51.4% [36, 67] | 29/195 = 14.9% [10.6, 20.5] | 0/80 | 22/76 | 7/39 | 0/35 |

Qwen v2 does NOT clear the 90% rejection bar on this set (CI upper bound 89.4%). Pooled over golden + both held-out sets: 288/327 = 88.1%.
Files: results/qwen_v2_heldout2.score.txt, results/needle_e10_heldout2_ungated.score.txt.
