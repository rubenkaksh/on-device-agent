#!/bin/bash
# Qwen3-1.7B 4-bit QLoRA via mlx_lm.lora (decision 4: no bf16, no fuse). Checkpoint chosen by val loss.
set -euo pipefail
cd "$(dirname "$0")"
guard() { free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -ge 3 ] || { echo "ABORT: <3 GiB free"; exit 2; }; }
guard
.venv-mlx/bin/python run_qwen.py build-data
ITERS=${ITERS:-540}
.venv-mlx/bin/python -m mlx_lm lora --model models/qwen3-1.7b-4bit --train --data data/mlx --mask-prompt \
  --fine-tune-type lora --num-layers 16 --batch-size 4 --learning-rate 1e-4 --iters "$ITERS" \
  --steps-per-eval 60 --val-batches -1 --save-every 60 --max-seq-length 2048 --seed 42 \
  --adapter-path models/qwen-adapter 2>&1 | tee results/qwen_train.log
echo "hparams: qwen lora layers=16 batch=4 lr=1e-4 iters=$ITERS seed=42 train_rows=$(wc -l < data/mlx/train.jsonl)" >> results/hparams.txt
guard
echo QWEN_TRAIN_OK
