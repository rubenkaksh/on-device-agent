#!/bin/bash
# House AI v3: train, pick best checkpoint by val loss, predict golden/heldout/real_heldout once, score. Logs HOUSE_V3_DONE.
cd "$(dirname "$0")"; S=results/night_status.txt; Q=.venv-mlx/bin/python
echo "$(date) house v3 start" >> $S
bash house_train.sh > results/house_train_full.log 2>&1 && $Q pick_house_ckpt.py >> results/house_pick.log 2>&1 || { echo "$(date) house v3 train/pick FAILED" >> $S; exit 1; }
A=models/qwen-adapter-house/best
for s in golden heldout real_heldout; do
  $Q run_house.py --adapter $A --gold data/house/$s.jsonl --out results/raw/house_v3_$s.jsonl > results/raw/house_v3_$s.log 2>&1 || echo "$(date) house v3 predict $s FAILED" >> $S
  python3 score.py actions --gold data/house/$s.jsonl --pred results/raw/house_v3_$s.jsonl --out results/house_v3_$s.score.json --name house_v3_$s > results/house_v3_$s.score.txt 2>&1
done
echo "$(date) HOUSE_V3_DONE" >> $S
