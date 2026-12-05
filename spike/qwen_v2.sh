#!/bin/bash
# Qwen v2: same hparams, data now includes train_h4_missing.jsonl (vague-arg rows + contrast positives)
cd "$(dirname "$0")"; S=results/night_status.txt; T="/usr/bin/time -l"; Q=.venv-mlx/bin/python
echo "$(date) qwen v2 start" >> $S
bash train_qwen.sh > results/qwen_v2_train_full.log 2>&1 && $Q pick_qwen_ckpt.py >> results/qwen_v2_pick.log 2>&1 || { echo "$(date) qwen v2 train/pick FAILED" >> $S; exit 1; }
cp results/qwen_train.log results/qwen_train_v2.log
A=models/qwen-adapter/best
for split in val test; do
  $T $Q run_qwen.py predict --adapter $A --gold data/${split}_actions.jsonl --out results/raw/qwen_v2_${split}.jsonl > results/raw/qwen_v2_${split}.log 2>&1 || echo "$(date) qwen v2 predict $split FAILED" >> $S
done
$T $Q run_qwen.py predict --qa --max-tokens 128 --adapter $A --gold data/test_qa.jsonl --out results/raw/qwen_v2_test_qa.jsonl > results/raw/qwen_v2_test_qa.log 2>&1 || echo "$(date) qwen v2 qa FAILED" >> $S
python3 score.py actions --gold data/test_actions.jsonl --pred results/raw/qwen_v2_test.jsonl --out results/qwen_v2_test.score.json --name qwen_v2_test > results/qwen_v2_test.score.txt 2>&1
python3 score.py qa --gold data/test_qa.jsonl --pred results/raw/qwen_v2_test_qa.jsonl --out results/qwen_v2_test_qa.score.json --name qwen_v2_test_qa > results/qwen_v2_test_qa.score.txt 2>&1
echo "$(date) QWEN_V2_DONE" >> $S
