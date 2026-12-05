#!/bin/bash
cd "$(dirname "$0")"
T="/usr/bin/time -l"; Q=.venv-mlx/bin/python; A=models/qwen-adapter/best; S=results/night_status.txt
for split in val test; do
  $T $Q run_qwen.py predict --adapter $A --gold data/${split}_actions.jsonl --out results/raw/qwen_tuned_${split}.jsonl > results/raw/qwen_tuned_${split}.log 2>&1 || echo "$(date) qwen predict $split FAILED" >> $S
  $T $Q run_qwen.py predict --qa --max-tokens 128 --adapter $A --gold data/${split}_qa.jsonl --out results/raw/qwen_tuned_${split}_qa.jsonl > results/raw/qwen_tuned_${split}_qa.log 2>&1 || echo "$(date) qwen qa $split FAILED" >> $S
done
$T $Q run_qwen.py predict --qa --max-tokens 128 --gold data/test_qa.jsonl --out results/raw/qwen_base_qa128.jsonl > results/raw/qwen_base_qa128.log 2>&1 || echo "$(date) qwen base qa128 FAILED" >> $S
for n in qwen_tuned_test; do python3 score.py actions --gold data/test_actions.jsonl --pred results/raw/$n.jsonl --out results/$n.score.json --name $n > results/$n.score.txt 2>&1; done
for n in qwen_tuned_test_qa qwen_base_qa128; do python3 score.py qa --gold data/test_qa.jsonl --pred results/raw/$n.jsonl --out results/$n.score.json --name $n > results/$n.score.txt 2>&1; done
echo "$(date) QWEN_PREDICT_DONE (best iter 240)" >> $S
