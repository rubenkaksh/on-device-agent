# Training chain verdict (Opus review seat, high effort, 2026-12-02)

Spot-checked `score.py:141-201`, `briefs/score.md:16`, `run_needle.py` and the training labels. All match the evidence.

## 1. Verdict

- **"Qwen v2 wins": APPROVED WITH CONDITIONS.** The >5 pp margin holds without relying on the test. v1, trained on the same action rows as Needle, already led by 20.7 pp (p=3e-6). The 90% bar is met only on point estimates and only by the unfused build. Its clean support is one 105-row set whose CI dips below 90. Call v2 "provisional winner" until A-C are done.
- **"Needle is a fair baseline": APPROVED WITH CONDITIONS.** It is fair as "Needle 3 as locally tunable today, one config". It is not Needle's ceiling.

## 2. Training setup

- **Rank.** Needle uses rank 16; Qwen uses rank 8, scale 20, on 16 of 28 layers. This favours the tiny Needle, so it is not a concern.
- **Epochs.** Qwen v1 ran ~1.4 epochs to its pick, v2 ~2.8. Needle ran 10 with no val or checkpoint pick (small handicap), but its epoch count was chosen after seeing the test (small advantage). Net about even.
- **Loss curves.** v1 val bottoms at iter 240, then wanders between 0.14 and 0.20: mild overfit or noise, and the pick handled it. v2 val is still falling at 540, so it is under-trained if anything. Needle's train loss reached 0.026. Its exact score rose 12 pp from e4 to e10, so there is no harmful overfit. Rejection stayed flat at 33%, which looks structural.
- **Label parity.** Needle got 96/344 empty-answer rows, the same action rows as Qwen v1.

## 3. Data and test exposure

- **Near-duplicates.** 34 pairs at >=0.6 and 7 at >=0.7 Jaccard are mostly category labels in a tiny vocabulary. They raise both models' absolute scores equally; they are not a fairness issue.
- **Golden is not clean for v2.** h4 was written after reading the golden missing-arg failures ("open a stream" vs golden "open a revenue stream"). Missing-arg 10/10 and part of the +10.6 pp exact gain are test-informed. The exact gain does not matter for the verdict; the bar does. **Without the missing-arg rows, v2 scores 45/50 = 90.0% on golden.**
- **Held-out rescues it partly.** The held-out set comes from a fresh seat and was deduplicated against train, which makes it harder. v2 scores 67/72 = 93.1% [85,97]. Pooled with golden: 122/132 = 92.4% [87,96]. Missing-arg alone: 24/28 = 86% [69,94].
- **Honest statement.** Unfused v2 rejects about 92-93% of requests that should get no tool call. The chance that the true rate is >=90% is roughly 70-75% (from the clean set), not 95%. The pre-registered protocol (golden only, scored once) gave **no winner** at v1. v2 and the held-out set are post-hoc, and the write-up must say so.

## 4. Scoring

- **Rejection metric.** It counts all non-positive kinds, as pre-registered in `briefs/score.md:16` before any result. This is stricter on Qwen: counting off-topic rows only, v1 would score 30/30. Fair.
- **Strict parsing** applies to both; Needle e10 has 0% parse failures, so it cost nothing.
- **Ungated Needle** was chosen before tuned scoring. Gated Needle also fails the bar (60%), so the choice does not change the verdict.
- **2-bit vs 4-bit.** This confounds only Needle base vs tuned; tuned vs tuned is 4-bit on both sides.
- **Not shown:** `run_needle.py` sets no temperature, so greedy decoding parity for Needle is unconfirmed.

## 5. Discrepancies

1. **Epochs.** Resolved by the logs: 172 steps = 43x4 and 430 = 43x10. The decisions file's lines 28, 118 and 121 are stale. Cosmetic.
2. **Val 33 vs 50, near-dups 35/1 vs 36/4.** These reconcile: 104 h4 rows = 83 train + 17 val + 4 dropped. The re-shuffle may also have moved older rows between train and val. Minor.
3. **Docstring, log bytes.** Cosmetic.
4. **Material.** The "Off-topic rejection" label hides that it includes near-miss and missing-arg rows. The 0.8 dedupe compares same-type rows only; say so.

## 6. Conditions

| # | Fix | Cost | Needed for APPROVED |
|---|---|---|---|
| A | Score the held-out set on fused v2, or name unfused as the ship build | cheap | yes, Qwen |
| B | Second fresh held-out set: a new seat without h4/golden access, >=150 non-positives, v2 frozen, scored once | medium | yes, Qwen |
| C | Reword the write-up: "provisional, post-hoc"; relabel the rejection column; give ~92% with a CI below 90; state that the pre-registered result was no winner | cheap | yes, Qwen |
| D | Confirm Needle's decoding is greedy | cheap | yes, Needle |
| E | Score Needle e10 on its own training non-positives. Low rejection there means a toolchain failure, not a generalisation failure | cheap | yes, Needle |
| F | Retrain Needle on h4 and run it on the held-out set | medium | no (the gap is too large to flip) |
| G | Repeat Qwen v2 with another seed | medium | no (only if retraining) |
| H | Run a 4-bit Needle base | cheap | no (only for the base-to-tuned claim) |
