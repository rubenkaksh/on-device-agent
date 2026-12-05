# Opus review: is tonight's training worth it? (2026-12-01)

Input: `docs/reviews/2026-12-01-training-worth-it-evidence.md` plus my own read-only checks: Needle `cli.py` defaults
(`--lr 1e-4`, `--batch-size 16`, `--max-len 1024`), `needle/model/finetune.py` (`fit_max_len`, `render_example`), a token count over
`data/needle/train.jsonl` with Needle's own tokenizer (**max 640, median 610, min 594 tokens; target max 22 tokens; 0 rows over 768**),
and `ps -p 38710` (`bash -c sleep 36860; caffeinate -is ./night_run.sh`, so edits made before 23:00 take effect).

## 1. Verdict

- **(a) Needle LoRA: GO WITH CHANGES.** Training is the only route to a winner that is not Qwen. The zero-shot misses are
  the confidence gate (false rejection 48%) and casual or indirect wording (slang 1/37, indirect 1/36), and in-domain LoRA fixes exactly that.
  Under the winner rule, if tuned Needle lands within 5 pp of tuned Qwen, Needle wins on size (35 MB vs 939 MB) and latency (43 ms vs 1.7 s
  median, Mac, not verified: on device). Plausible, estimate: a 121M tool-call model tuned on its exact 4-tool schema gets to 75-90% exact.
  The real risk is the >=90% rejection bar. Decision 5 means tuned Needle runs with no confidence gate, and ungated base rejection is 6.7%.
  It has to learn to emit `[]` from 96 negative rows (28% of train), and that is unproven. The current config is likely to underfit:
  every row is padded to 1024 when the longest is 640 (about 37% of the compute is padding), and it makes only 66 updates at lr 1e-4.
- **(b) Qwen QLoRA: GO (pipeline edits only, hparams unchanged).** No model qualifies today: rejection is 85% for Qwen and 80% for Needle
  gated, both under 90%. Without a tuned Qwen number the rule cannot run. lr 1e-4, 16 of 28 layers, batch 4 and ~3.1 epochs are sound
  for 700 rows. Estimated ~1 h including predictions.
- **Could the result change the decision? Yes, either way.** Qwen does not dominate: it leads on exact call by 16 pp zero-shot, but costs
  ~27x more disk, ~40x more latency and 1.97 GB peak RAM. Today nothing passes the 90% bar, so "no winner" is the status quo. Caveat: the CI
  on 160 positive rows is about ±7 pp, so a gap near 5 pp needs the McNemar test, not the point estimate.

## 2. Must-do edits before 23:00 (in order of value)

**E1. `spike/train_needle.sh`: drop the padding, get more updates, raise lr.** Measured longest row = 640 tokens, so `--max-len 640` gives seq 640
with nothing truncated (`fit_max_len` returns min(1024, 640)). Batch 8, 4 epochs gives 172 updates instead of 66 (2.6x). Compute is
4x640 / 3x1024 = 0.83 of the old run, so roughly 3.4 h at the user's measured rate (estimate; thermals may stretch it).
lr 3e-4 is a judgment call the owner may reverse: 1e-4 over a short cosine schedule is low for LoRA on about 20 target tokens per row.
- old: `$N finetune data/needle/train.jsonl --checkpoint "$BASE" --epochs "${EPOCHS:-3}" --val-split 0 --seed 42 \`
- new: `$N finetune data/needle/train.jsonl --checkpoint "$BASE" --epochs "${EPOCHS:-4}" --batch-size 8 --lr 3e-4 --max-len 640 --val-split 0 --seed 42 \`
- old: `echo "hparams: epochs=${EPOCHS:-3} lora_rank=16 alpha=32 seed=42 lr=default batch=default train_rows=`
- new: `echo "hparams: epochs=${EPOCHS:-4} lora_rank=16 alpha=32 seed=42 lr=3e-4 batch=8 max_len=640 train_rows=`

**E2. `spike/night_run.sh`: replace the whole file** (old = the current 25 lines) with the version below. It fixes five things:
Qwen runs first, so a cheap, sure result lands by about 00:00 (estimate) whatever Needle's thermals do. A failed train no longer kills the other model:
today a Needle failure `exit 1`s and Qwen never runs. Predict failures set a flag, and `NIGHT_RUN_OK` is printed only when nothing failed.
Q&A runs at 128 tokens, with a base re-run at 128 so the Q&A comparison is fair; 64 truncated base answers. The test splits are scored at the end, once each (fix A).
```bash
#!/bin/bash
# Night pipeline (Opus review 2026-12-01): Qwen QLoRA -> ckpt by val loss -> predict; Needle LoRA -> predict; score test once.
# A failed stage is logged and the next model still runs. Stops before each training stage if results/night_HOLD exists.
cd "$(dirname "$0")"
S=results/night_status.txt; FAIL=0
log() { echo "$(date '+%F %T') $*" | tee -a "$S"; }
fail() { log "$1 FAILED"; FAIL=1; }
hold() { [ -f results/night_HOLD ] && { log "HOLD file present, stopping before: $1"; exit 3; }; return 0; }
export NEEDLE_TELEMETRY=0
T="/usr/bin/time -l"; Q=.venv-mlx/bin/python
hold qwen_train; log "qwen train start"
if bash train_qwen.sh > results/qwen_train_full.log 2>&1 && $Q pick_qwen_ckpt.py >> "$S" 2>&1; then
  A=models/qwen-adapter/best
  for split in val test; do
    $T $Q run_qwen.py predict --adapter $A --gold data/${split}_actions.jsonl --out results/raw/qwen_tuned_${split}.jsonl > results/raw/qwen_tuned_${split}.log 2>&1 || fail "qwen predict $split"
    $T $Q run_qwen.py predict --qa --max-tokens 128 --adapter $A --gold data/${split}_qa.jsonl --out results/raw/qwen_tuned_${split}_qa.jsonl > results/raw/qwen_tuned_${split}_qa.log 2>&1 || fail "qwen qa predict $split"
  done
  $T $Q run_qwen.py predict --qa --max-tokens 128 --gold data/test_qa.jsonl --out results/raw/qwen_base_qa128.jsonl > results/raw/qwen_base_qa128.log 2>&1 || fail "qwen base qa128"
else fail "qwen train/pick"; fi
log "qwen stage done"
hold needle_train; log "needle train start (EPOCHS=${EPOCHS:-4})"
if EPOCHS=${EPOCHS:-4} bash train_needle.sh > results/needle_train_full.log 2>&1; then
  for split in val test; do
    $T .venv-needle/bin/python run_needle.py predict --weights models/needle3-tuned.cact --gold data/${split}_actions.jsonl --out results/raw/needle_tuned_${split}.jsonl > results/raw/needle_tuned_${split}.log 2>&1 || fail "needle predict $split"
  done
else fail "needle train"; fi
for n in qwen_tuned_test needle_tuned_test needle_tuned_test_ungated; do
  [ -f results/raw/$n.jsonl ] && { python3 score.py actions --gold data/test_actions.jsonl --pred results/raw/$n.jsonl --out results/$n.score.json --name $n > results/$n.score.txt 2>&1 || fail "score $n"; }
done
for n in qwen_tuned_test_qa qwen_base_qa128; do
  [ -f results/raw/$n.jsonl ] && { python3 score.py qa --gold data/test_qa.jsonl --pred results/raw/$n.jsonl --out results/$n.score.json --name $n > results/$n.score.txt 2>&1 || fail "score $n"; }
done
if [ $FAIL = 0 ]; then log "NIGHT_RUN_OK"; else log "NIGHT_RUN_DONE_WITH_FAILURES (see FAILED lines)"; fi
```

**E3. Pre-register the Needle variant (append to `docs/sessions/2026-12-01-model-spike-decisions.md`, end of file), before any tuned score exists:**
`- Opus 2026-12-01: tuned Needle's counted score = the ungated file (needle_tuned_test_ungated), per decision 5 (no confidence head; local LoRA builds report confidence None). Gated is reported for info only. Needle base keeps the shipped-gated number as baseline.`
Why: the run writes both files. Choosing between them after seeing test scores would be selection on the test set.

## 3. Checked, no edit tonight (and why)

- **Qwen without the `<tool_call>` wrapper (test-0005):** raw `text` is saved for base and tuned runs, so re-parse both in the morning with a lenient
  fallback (a bare JSON object whose `name` is one of the 4 tools) and report strict and lenient side by side. Strict stays the counted
  number (fix E: unparseable = wrong; the app's parser is strict). It is mostly moot for tuned Qwen, which trains on wrapped targets.
- **Val set has no offtopic/missing_arg rows:** this only feeds Qwen's checkpoint pick. Val loss is a blend of action and Q&A tokens, which is
  acceptable for 9 candidates. Rebuilding splits tonight would change the train set both models share, which is riskier than the gain.
  Rejection is judged on the test set, as the rule says.
- **Needle null vs [] (80 vs 77):** the 3 null rows are positives, wrong for exact-call either way, so the decision metrics are unaffected. In the
  results table, report false rejection as `[]` or null (80/160 = 50.0%) and footnote it.
- **Qwen iters/lr/layers:** keep. If the best checkpoint is iter 540 with val loss still falling, Qwen was undertrained. Note it and
  do not re-run unless Qwen loses by 5 pp or less.

## 4. Night risks and first morning checks

- **Thermal:** a fanless M4 (Air) throttles on hours of CPU-bound JAX, so Needle may take 4-5 h instead of about 3.4 h (estimate). Qwen-first ordering
  protects the Qwen result. `caffeinate -s` holds only on AC: keep it plugged in with the lid open.
- **Memory (16 GB):** the Needle run at batch 8 / seq 640 needs less than the killed run, which ran fine. Qwen QLoRA peak is estimated at 4-7 GB. Close
  Chrome, Xcode and simulators before 23:00.
- **Disk (9 GiB, 3 GiB stop):** adapters plus 9 Qwen checkpoints come to under 0.5 GB (estimate). The unknown is whether `needle finetune` writes
  per-epoch checkpoints to a default `--checkpoint-dir`, so check `df -g ~` first.
- **Morning, in order:** (1) `cat spike/results/night_status.txt`: look for OK or FAILED lines. (2) The `results/*.score.txt` tables: apply the rule
  (counted Needle = ungated; >=90% rejection; >5 pp margin; McNemar). (3) `results/needle_train.log`: did the loss fall well below its
  ~1.0 start? A flat loss means underfit, not "Needle can't". (4) `results/hparams.txt` best Qwen iter and val-loss curve. (5) The lenient
  Qwen re-parse. (6) `df -g ~` and the Needle wall time against the estimate.

## 5. One line for the owner

**Worth it because** neither model qualifies today (both under 90% rejection). One night decides between a 35 MB / 43 ms model and a
939 MB / 1.7 s one, and with E1 the Needle run gets 2.6x more updates for less compute than the plan you cut.
