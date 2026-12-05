#!/bin/bash
cd "$(dirname "$0")"; export NEEDLE_TELEMETRY=0; S=results/night_status.txt
echo "$(date) needle e10 start" >> $S
EPOCHS=10 bash train_needle.sh > results/needle_train_e10_full.log 2>&1 || { echo "$(date) needle e10 train FAILED" >> $S; exit 1; }
cp results/needle_train.log results/needle_train_e10.log
for split in val test; do
  /usr/bin/time -l .venv-needle/bin/python run_needle.py predict --weights models/needle3-tuned.cact --gold data/${split}_actions.jsonl --out results/raw/needle_e10_${split}.jsonl > results/raw/needle_e10_${split}.log 2>&1 || echo "$(date) needle e10 predict $split FAILED" >> $S
done
for n in needle_e10_test needle_e10_test_ungated; do python3 score.py actions --gold data/test_actions.jsonl --pred results/raw/$n.jsonl --out results/$n.score.json --name $n > results/$n.score.txt 2>&1; done
echo "$(date) NEEDLE_E10_DONE" >> $S
