#!/bin/bash
# Needle 3 local LoRA finetune + 4-bit builds (decision 5, review fix D). One model trains at a time.
set -euo pipefail
cd "$(dirname "$0")"
guard() { free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -ge 3 ] || { echo "ABORT: <3 GiB free"; exit 2; }; }
export NEEDLE_TELEMETRY=0
N=.venv-needle/bin/needle
BASE=models/needle3/checkpoints/needle3.safetensors
guard
.venv-needle/bin/python run_needle.py build-data
[ -f models/needle3-base-local.cact ] || $N build "$BASE" --out models/needle3-base-local.cact
guard
$N finetune data/needle/train.jsonl --checkpoint "$BASE" --epochs "${EPOCHS:-4}" --batch-size 8 --lr 3e-4 --max-len 640 --val-split 0 --seed 42 \
   --lora-rank 16 --lora-alpha 32 --out models/needle3-adapter.safetensors 2>&1 | tee results/needle_train.log
guard
$N build "$BASE" --lora models/needle3-adapter.safetensors --out models/needle3-tuned.cact
echo "hparams: epochs=${EPOCHS:-4} lora_rank=16 alpha=32 seed=42 lr=3e-4 batch=8 max_len=640 train_rows=$(wc -l < data/needle/train.jsonl)" >> results/hparams.txt
ls -la models/*.cact
echo NEEDLE_TRAIN_OK
