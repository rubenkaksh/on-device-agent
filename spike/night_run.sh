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
