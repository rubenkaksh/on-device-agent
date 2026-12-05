#!/bin/bash
# House AI v3 (grad-checkpoint added after Metal OOM at iter 1): Qwen3-1.7B 4-bit QLoRA, same hparams as spike v2 (rank 8 default, 16 layers, batch 4, lr 1e-4), fresh adapter on 8 House tools.
set -euo pipefail
cd "$(dirname "$0")"
guard() { free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -ge 3 ] || { echo "ABORT: <3 GiB free"; exit 2; }; }
guard
ITERS=${ITERS:?set ITERS}
rm -rf models/qwen-adapter-house
.venv-mlx/bin/python -m mlx_lm lora --model models/qwen3-1.7b-4bit --train --data data/house/mlx --mask-prompt \
  --fine-tune-type lora --num-layers 16 --batch-size 4 --learning-rate 1e-4 --iters "$ITERS" \
  --steps-per-eval 60 --val-batches -1 --save-every 60 --max-seq-length 2048 --grad-checkpoint --seed 42 \
  --adapter-path models/qwen-adapter-house 2>&1 | tee results/house_train.log
echo "hparams: house qwen lora layers=16 batch=4 lr=1e-4 iters=$ITERS seed=42 train_rows=$(wc -l < data/house/mlx/train.jsonl)" >> results/hparams.txt
guard
echo HOUSE_TRAIN_OK
