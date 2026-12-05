# 2026-12-02 training chain evidence (Needle 3 vs Qwen3-1.7B spike)

Evidence only, no judgement. Paths relative to `spike/` unless stated. Read-only: no git, no gates, no network. Python check run with `python3 -I`; it wrote nothing into the repo (scratch copy in the session scratchpad).

## 1. Training configs

### 1a. `spike/train_qwen.sh` (lines 8-13, verbatim command lines)
```
8:ITERS=${ITERS:-540}
9:.venv-mlx/bin/python -m mlx_lm lora --model models/qwen3-1.7b-4bit --train --data data/mlx --mask-prompt \
10:  --fine-tune-type lora --num-layers 16 --batch-size 4 --learning-rate 1e-4 --iters "$ITERS" \
11:  --steps-per-eval 60 --val-batches -1 --save-every 60 --max-seq-length 2048 --seed 42 \
12:  --adapter-path models/qwen-adapter 2>&1 | tee results/qwen_train.log
13:echo "hparams: qwen lora layers=16 batch=4 lr=1e-4 iters=$ITERS seed=42 train_rows=$(wc -l < data/mlx/train.jsonl)" >> results/hparams.txt
```
Line 7 builds the data (`run_qwen.py build-data`). Line 2 comment: "Checkpoint chosen by val loss."

### 1b. `spike/train_needle.sh` (lines 7-17, verbatim command lines)
```
7:N=.venv-needle/bin/needle
8:BASE=models/needle3/checkpoints/needle3.safetensors
10:.venv-needle/bin/python run_needle.py build-data
11:[ -f models/needle3-base-local.cact ] || $N build "$BASE" --out models/needle3-base-local.cact
13:$N finetune data/needle/train.jsonl --checkpoint "$BASE" --epochs "${EPOCHS:-4}" --batch-size 8 --lr 3e-4 --max-len 640 --val-split 0 --seed 42 \
14:   --lora-rank 16 --lora-alpha 32 --out models/needle3-adapter.safetensors 2>&1 | tee results/needle_train.log
16:$N build "$BASE" --lora models/needle3-adapter.safetensors --out models/needle3-tuned.cact
17:echo "hparams: epochs=${EPOCHS:-4} lora_rank=16 alpha=32 seed=42 lr=3e-4 batch=8 max_len=640 train_rows=$(wc -l < data/needle/train.jsonl)" >> results/hparams.txt
```
`spike/needle_e10.sh:4` re-runs it with `EPOCHS=10 bash train_needle.sh` and `:5` copies `results/needle_train.log` to `results/needle_train_e10.log`.

### 1c. `models/qwen-adapter/adapter_config.json` (key fields; read from `spike/models/qwen-adapter/adapter_config.json`, identical in `qwen-adapter_v1/`)
- `model`: models/qwen3-1.7b-4bit; `data`: data/mlx; `fine_tune_type`: lora; `num_layers`: 16
- `batch_size`: 4; `iters`: 540; `learning_rate`: 0.0001; `optimizer`: adam; `lr_schedule`: null
- `mask_prompt`: true; `max_seq_length`: 2048; `seed`: 42
- `steps_per_eval`: 60; `save_every`: 60; `val_batches`: -1; `test`: false
- `lora_parameters`: {rank: 8, dropout: 0.0, scale: 20.0}
- Note: rank 8 here; the Qwen command passes no rank flag. Needle used lora rank 16 (train_needle.sh:14).

### 1d. `spike/results/hparams.txt` (verbatim, 6 lines)
```
hparams: qwen lora layers=16 batch=4 lr=1e-4 iters=540 seed=42 train_rows=     700
hparams: epochs=4 lora_rank=16 alpha=32 seed=42 lr=3e-4 batch=8 max_len=640 train_rows=     344
qwen best checkpoint: iter 240 val_loss 0.115
hparams: epochs=10 lora_rank=16 alpha=32 seed=42 lr=3e-4 batch=8 max_len=640 train_rows=     344
hparams: qwen lora layers=16 batch=4 lr=1e-4 iters=540 seed=42 train_rows=     783
qwen best checkpoint: iter 540 val_loss 0.085
```
Lines 1-3 = Qwen v1 (700 = 344 train_actions + 356 train_qa) and Needle 4-epoch; line 4 = Needle 10-epoch (344 rows); lines 5-6 = Qwen v2 (783 = 427 + 356).

### 1e. Checkpoint selection rule: `spike/pick_qwen_ckpt.py`
- Lines 6-7: parses `(iter, val loss)` from `results/qwen_train.log` with `^\s*(\d+)\s+val\s+([\d.]+)` and `Iter (\d+): Val loss ([\d.]+)`.
- Line 11: `loss, it = min(vals)`, i.e. lowest val loss; ties would resolve to the lower iter (tuple order).
- Lines 12-15: copies `models/qwen-adapter/{it:07d}_adapters.safetensors` to `models/qwen-adapter/best/`.
- Line 1 docstring says `best_adapters/`, but the code writes `best/` (line 13). Discrepancy in the file itself.
- Selection uses only the training-log val loss; no test file is read.

### 1f. What is held out for checkpoint selection
- Qwen: mlx `--val-batches -1` uses `data/mlx/valid.jsonl`, built in `spike/run_qwen.py:70-76` from `data/val_actions.jsonl` + `data/val_qa.jsonl`. Current size: `data/mlx/valid.jsonl` = 86 rows (50 + 36). The v1 valid set was 69 rows (33 + 36) per `docs/sessions/2026-12-01-model-spike-decisions.md:112` (val 33) and `spike/data/needle/val.jsonl` (33 lines, stale). The val set changed between v1 and v2 because the split was regenerated (see section 3).
- Needle: `--val-split 0` (train_needle.sh:13). No validation set is used for Needle; no checkpoint selection. `data/needle/val.jsonl` exists (33 lines) but is not passed to the command. Needle `train.jsonl` = 344 rows (pre-h4) per hparams.txt lines 2 and 4.
- Test: `data/test_actions.jsonl` (220) and `data/test_qa.jsonl` (40) are not used by any training or checkpoint selection code (`pick_qwen_ckpt.py` reads only the log).

## 2. Training curves

### 2a. Qwen (ANSI stripped with `sed 's/\x1b\[[0-9;]*m//g'`)
Val loss (`val` lines in `results/qwen_train_v1.log` and `results/qwen_train_v2.log`):

| iter | v1 val | v2 val |
|---|---|---|
| 1 | 4.326 | 3.777 |
| 60 | 0.309 | 0.409 |
| 120 | 0.166 | 0.174 |
| 180 | 0.222 | 0.128 |
| 240 | **0.115** | 0.130 |
| 300 | 0.163 | 0.117 |
| 360 | 0.195 | 0.103 |
| 420 | 0.151 | 0.117 |
| 480 | 0.140 | 0.120 |
| 540 | 0.170 | **0.085** |

Train loss per 10 iters (`iter train_loss`, from the progress lines; both logs, 540 iters):
- v1: 10 1.801; 20 0.664; 30 0.854; 40 0.545; 50 0.727; 60 0.482; 70 0.154; 80 0.377; 90 0.167; 100 0.416; 110 0.312; 120 0.180; 130 0.115; 140 0.292; 150 0.166; 160 0.241; 170 0.330; 180 0.199; 190 0.037; 200 0.119; 210 0.183; 220 0.116; 230 0.100; 240 0.184; 250 0.120; 260 0.142; 270 0.069; 280 0.103; 290 0.134; 300 0.153; 310 0.101; 320 0.104; 330 0.154; 340 0.099; 350 0.106; 360 0.052; 370 0.163; 380 0.074; 390 0.065; 400 0.163; 410 0.138; 420 0.057; 430 0.061; 440 0.088; 450 0.079; 460 0.084; 470 0.107; 480 0.185; 490 0.040; 500 0.057; 510 0.039; 520 0.046; 530 0.067; 540 0.092
- v2: 10 2.034; 20 1.006; 30 0.670; 40 0.625; 50 0.443; 60 0.292; 70 0.395; 80 0.346; 90 0.158; 100 0.340; 110 0.248; 120 0.217; 130 0.182; 140 0.228; 150 0.216; 160 0.163; 170 0.099; 180 0.303; 190 0.141; 200 0.093; 210 0.087; 220 0.103; 230 0.089; 240 0.124; 250 0.190; 260 0.123; 270 0.099; 280 0.078; 290 0.020; 300 0.087; 310 0.147; 320 0.021; 330 0.102; 340 0.056; 350 0.098; 360 0.166; 370 0.056; 380 0.185; 390 0.159; 400 0.044; 410 0.089; 420 0.031; 430 0.058; 440 0.092; 450 0.051; 460 0.088; 470 0.077; 480 0.053; 490 0.088; 500 0.025; 510 0.073; 520 0.076; 530 0.101; 540 0.051
- Both logs: the header shows `Trainable parameters: 0.289% (4.981M/1720.575M)`, `lora · 16 layers · rank 8`, `batch · iters 4 · 540`, `max seq 2,048`.
- v1 and v2 are not repeats (v2 data = +104 rows, `spike/qwen_v2.sh:2`).

### 2b. Needle (`results/needle_train_e4.log`, `results/needle_train_e10.log`)
No validation loss is logged (`--val-split 0`). Epoch-end losses:
- e4 (`needle_train_e4.log`): epoch 1/4 0.2203; 2/4 0.1275; 3/4 0.0916; 4/4 0.0558. Final step 171/172 loss 0.0811. Header: `schedule 172 steps warmup 8 cosine decay clip 1.0`, `data 344 examples seq_len 640`, `lora rank 16 alpha 32`.
- e10 (`needle_train_e10.log`, same content as `needle_train_e10_full.log`): epoch 1/10 0.2701; 2/10 0.1132; 3/10 0.0688; 4/10 0.0442; 5/10 0.0348; 6/10 0.0487; 7/10 0.0422; 8/10 0.0433; 9/10 0.0572; 10/10 0.0263. Final step 424/430 loss 0.0204. Header: `schedule 430 steps`.
- `results/needle_train.log` is the e10 log after the copy (`needle_e10.sh:5`); the e4 log was copied to `needle_train_e4.log` separately.
- Log footer: `note local tuning leaves the confidence head untrained; needle build drops it and confidence reports None`.
- Validation used for Needle: **none** (`--val-split 0`, train_needle.sh:13).

## 3. Data provenance

### 3a. Row, kind and tag counts (computed from the files as they stand now)

| file | rows | kinds | top tags |
|---|---|---|---|
| train_h1.jsonl | 130 | positive 130 | label_wording 30, short 30, slang 30, command 22, voice 21, typo 20, question 20 |
| train_h2.jsonl | 279 | positive 174, nearmiss 45, missing_arg 20, offtopic 40 | short 65, voice 25, long 23, typo 12, label_wording 11 |
| train_h3_qa.jsonl | 200 | qa 200 (`answer_spec`, no tags) | none |
| train_h4_missing.jsonl | 104 | missing_arg 80, positive 24 | vague 80, contrast 24 |
| golden_raw.jsonl | 260 | positive 160, offtopic 30, nearmiss 20, missing_arg 10, qa 40 | short 40, slang 37, indirect 36, typo 31, voice 23, label_wording 20, trap 9 |
| heldout_actions.jsonl | 120 | positive 40, nearmiss 30, offtopic 20, missing_arg 30 | short 27, vague 15, voice 13, slang 13, label_wording 13 |
| heldout_clean.jsonl | 105 | positive 33, nearmiss 28, offtopic 16, missing_arg 28 | short 18, vague 13, voice 13, slang 12, label_wording 11 |
| test_actions.jsonl (golden action rows) | 220 | positive 160, offtopic 30, nearmiss 20, missing_arg 10 | same tags as golden |
| val_actions.jsonl | 50 | positive 42, missing_arg 8 | voice 10, long 8, short 7 |
| train_actions.jsonl | 427 | positive 257, nearmiss 43, missing_arg 88, offtopic 39 | vague 75, short 68, voice 35, slang 30 |

Golden = `golden_raw.jsonl` 260 = 220 action rows (`test_actions.jsonl`) + 40 Q&A (`test_qa.jsonl`).
Tool counts in golden action answers: open_stream 80, highlight_category 32, refresh_dashboard 24, open_dashboard 24. Missing-arg rows in golden: 10.

### 3b. Who / what wrote each file (quotes)
- `docs/sessions/2026-12-01-model-spike-decisions.md:22`: "Golden test set written by a different seat (Sonnet) than the training rows."
- Line 42: "Routing: training rows = Haiku x3 (by tool group); golden set (~60 rows) = Sonnet seat". Superseded in line 73 ("Supersedes '~60 rows' in decision 8"), golden = 220 action + ~40 Q&A.
- Line 96: "In flight: Haiku h1/h2/h3 -> data/train_h1.jsonl, train_h2.jsonl, train_h3_qa.jsonl; Sonnet -> data/golden_raw.jsonl;"
- Line 87 (Opus review, built-in control): "seats never see each other's rows, validator dedupes + flags Jaccard>=0.8"; line 88: "hard categories in golden brief".
- Line 106: "Data done and verified: train_h1 130, train_h2 279, train_h3_qa 200, golden_raw 260 (160 positive, 40 qa, 30 offtopic, 20 nearmiss, 10 missing_arg)."
- Line 138: "2026-12-02 owner: 'fix Qwen' -> added data/train_h4_missing.jsonl (80 vague missing_arg + 24 contrast positives, teacher=Claude), re-ran gen_validate (train_actions 344->427), retraining Qwen as v2 ... Caveat: Needle was NOT retrained on h4."
- Line 139: "Test-informed (teacher saw golden missing_arg failures before writing h4)."
- `docs/sessions/2026-12-02-model-spike-final.md:29`: "those rows were written after the teacher had read the golden missing-arg failures, so the golden gain is test-informed. A fresh Haiku seat that saw only the format and tool files wrote 120 new queries (105 kept after dropping 15 duplicates)."
- `spike/results/RESULTS.md:28`: "the h4 training rows were written AFTER the teacher read the 10 golden missing-arg queries and Qwen v1 failures on them."
- `spike/results/RESULTS.md:29`: "105 rows written by a fresh Haiku seat that saw only FORMAT.md + tools.json; 15 of 120 rows dropped as >=0.8 token-Jaccard duplicates of train/val/golden".
- `spike/briefs/` contains only `gen_validate.md` and `score.md` (dated 2026-12-01 10:40). No brief exists for h1, h2, h3, h4, golden or heldout. The teacher seat for h4 is named only as "teacher=Claude" (decisions:138).

### 3c. Timing relative to the golden set (file birth times, `stat -f %SB`)
- train_h3_qa.jsonl 2026-12-01 10:41:05; train_h1.jsonl 10:41:14; train_h2.jsonl 10:41:46; golden_raw.jsonl 10:42:02.
- train_actions.jsonl / test_actions.jsonl / val_actions.jsonl birth 2026-12-01 11:13:32 (first gen_validate run).
- train_h4_missing.jsonl birth 2026-12-02 06:11:54 (same second as the gen_validate rebuild that wrote train_actions.jsonl, so the h4 file was created at or before that run; its writer's start time is not recorded).
- heldout_actions.jsonl 2026-12-02 07:54:52; heldout_clean.jsonl 07:55:11.
- Golden test was scored before h4 existed (section 7). The first golden test scoring that could show the missing-arg failures is `results/raw/qwen_tuned_test.jsonl` at 2026-12-02 02:12:57, and `results/raw/needle_e10_test.jsonl` at 03:27:36 (before h4 birth 06:11:54).

### 3d. `spike/data/split_report.json` (verbatim)
```json
{
  "counts": {
    "train_actions.jsonl": 427,
    "val_actions.jsonl": 50,
    "test_actions.jsonl": 220,
    "train_qa.jsonl": 356,
    "val_qa.jsonl": 36,
    "test_qa.jsonl": 40
  },
  "by_kind": {
    "positive": 459,
    "nearmiss": 63,
    "missing_arg": 106,
    "offtopic": 69,
    "qa": 432
  },
  "by_tool": {
    "open_stream": 208,
    "highlight_category": 101,
    "refresh_dashboard": 75,
    "open_dashboard": 75
  },
  "by_answer_spec_type": {
    "stream_share": 44,
    "stream_amount": 44,
    "category_total": 44,
    "category_share": 42,
    "total": 44,
    "top_stream": 40,
    "bottom_stream": 44,
    "rank_of_stream": 44,
    "compare": 44,
    "count_streams": 42
  },
  "rejects": 0,
  "near_dup_dropped": 36,
  "exact_dup_dropped": 4,
  "input_rows": 973
}
```
- `data/rejects.jsonl`: 0 lines. `data/near_dups.jsonl`: 36 lines. Split report: near_dup_dropped 36, exact_dup_dropped 4.
- Discrepancy: decisions:112 says "35 near-dups of golden dropped, 1 exact dup, 0 rejects" and "val_actions 33" (at the earlier build); the current split_report says 36 and 4 and val 50.

### 3e. `data/near_dups.jsonl`, first 10 lines (verbatim)
```
{"type": "action", "source": "train_h1.jsonl", "line": 23, "query": "YouTube Revenue", "group": "h1-youtube-01", "golden_query": "youtube revenue", "golden_group": "gold-os-youtube-01", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 35, "query": "Bandcamp / Direct Sales", "group": "h1-direct_sales-01", "golden_query": "Bandcamp / Direct Sales", "golden_group": "gold-os-direct-01", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 44, "query": "open bandcamp", "group": "h1-direct_sales-04", "golden_query": "open bandcamp", "golden_group": "gold-os-direct-04", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 59, "query": "Commissioned Music", "group": "h1-commissions-01", "golden_query": "Commissioned Music", "golden_group": "gold-os-comm-01", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 71, "query": "Collaborations", "group": "h1-collaborations-01", "golden_query": "Collaborations", "golden_group": "gold-os-collab-01", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 83, "query": "Licensing / Sync", "group": "h1-licensing-01", "golden_query": "Licensing / Sync", "golden_group": "gold-os-lic-01", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 95, "query": "Merchandise", "group": "h1-merch-01", "golden_query": "Merchandise", "golden_group": "gold-os-merch-01", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 98, "query": "merch", "group": "h1-merch-02", "golden_query": "merch", "golden_group": "gold-os-merch-02", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 107, "query": "Fan Support", "group": "h1-fan_support-01", "golden_query": "Fan Support", "golden_group": "gold-os-fan-01", "jaccard": 1.0}
{"type": "action", "source": "train_h1.jsonl", "line": 110, "query": "patreon", "group": "h1-fan_support-02", "golden_query": "patreon", "golden_group": "gold-os-fan-02", "jaccard": 1.0}
```

## 4. Leakage controls

### 4a. `spike/gen_validate.py` excerpts
Constants (lines 24-27):
```
24 NEAR_DUP_THRESHOLD = 0.8
25 REJECT_LIMIT = 0.05
26 TRAIN_FRACTION = 0.9
27 SPLIT_SEED = 42
```
Normalisation and Jaccard (lines 58-70):
```
58 def normalize(text: str) -> str:
59     lowered = text.lower()
60     stripped = re.sub(r"[^\w\s]|_", "", lowered)
61     return " ".join(stripped.split())
64 def token_set(text: str) -> set[str]:
65     return set(normalize(text).split())
68 def jaccard(a: set[str], b: set[str]) -> float:
69     union = a | b
70     return len(a & b) / len(union) if union else 0.0
```
Exact-duplicate key (lines 281-291, `drop_exact_dups`):
```
281 def drop_exact_dups(items: list):
282     """Keep the first of each (row type, normalized query). Returns (kept, dropped)."""
283     seen, kept, dropped = set(), [], []
284     for item in items:
285         key = (item["type"], normalize(item["row"]["query"]))
286         if key in seen:
287             dropped.append(item)
288             continue
289         seen.add(key)
290         kept.append(item)
291     return kept, dropped
```
Near-duplicate rule (lines 294-320, `drop_near_dups`; key lines shown):
```
294 def drop_near_dups(train_items: list, golden_items: list, threshold: float = NEAR_DUP_THRESHOLD):
295     """Drop training rows whose token-set Jaccard with a golden row of the same type is >= threshold.
296     Golden rows are never dropped. Returns (kept_train_items, dropped_records)."""
297     golden_tokens = [(g, token_set(g["row"]["query"])) for g in golden_items]
...
303         for g, gt in golden_tokens:
304             if g["type"] != item["type"]:
305                 continue
306             score = jaccard(tokens, gt)
307             if score >= threshold:
```
Group split (lines 322-333, `split_by_group`):
```
322 def split_by_group(items: list):
323     """Deterministic 90/10 split by group id. A group never lands in both halves."""
324     groups = sorted({item["row"]["group"] for item in items})
325     rng = random.Random(SPLIT_SEED)
326     rng.shuffle(groups)
327     n_train = int(round(TRAIN_FRACTION * len(groups)))
328     train_groups = set(groups[:n_train])
329     train = [i for i in items if i["row"]["group"] in train_groups]
330     val = [i for i in items if i["row"]["group"] not in train_groups]
331     return train, val
```
Wiring (lines 404-419):
```
404     train_items, exact_dropped = drop_exact_dups(train_items)
405     train_items, near_dropped = drop_near_dups(train_items, golden_items)
...
413     tr_a, va_a = split_by_group(train_actions)
414     tr_q, va_q = split_by_group(train_qa)
...
417        "val_actions.jsonl": [action_out("val", n, i, tools) for n, i in enumerate(va_a)],
419        "test_actions.jsonl": [action_out("test", n, i, tools) for n, i in enumerate(golden_actions)],
```
- What is compared: near-dup check compares **training rows only** (`train_items`) against **golden rows only** (`golden_items`), same row type. Val rows are a subset of training rows after the split, so val is covered by the same check. Held-out files are not checked by gen_validate; the held-out check was done separately (RESULTS.md:29: 15 of 120 dropped as >=0.8 duplicates of train/val/golden).
- Group split: seed 42 (`SPLIT_SEED`), 90% train / 10% val of groups (`TRAIN_FRACTION`). Test = all golden rows, no split (line 419). Q&A rows split the same way (line 414); test Q&A is golden rows (line 422).
- The split is re-randomised whenever the input changes: adding h4 changed group membership, so the val set changed (33 rows at v1, 50 rows at v2).

### 4b. Read-only overlap check (scratch script, numbers only)
Definitions: token-Jaccard on `normalize()` as in gen_validate.py:58-70; "golden missing_arg" = `data/test_actions.jsonl` rows with `kind == missing_arg` (10 rows).

(a) 80 h4 missing_arg queries (`train_h4_missing.jsonl`) vs 10 golden missing_arg test queries: 800 pairs. Max 0.750. Pairs >=0.6: 2. Pairs >=0.8: 0. Top 10:
```
0.750 | h4[h4-os-vague-06]: 'Open a stream.' | golden[gold-ma-09]: 'open a revenue stream'
0.600 | h4[h4-hc-vague-07]: 'show me a category' | golden[gold-ma-03]: 'show me a wedge'
0.500 | h4[h4-os-vague-02]: 'take me into a wedge' | golden[gold-ma-03]: 'show me a wedge'
0.500 | h4[h4-os-vague-03]: 'show me a revnue stream' | golden[gold-ma-03]: 'show me a wedge'
0.500 | h4[h4-hc-vague-01]: 'highlight a group' | golden[gold-ma-02]: 'highlight a category'
0.500 | h4[h4-hc-vague-01]: 'light up one of the categories on the chart' | golden[gold-ma-05]: 'light up a group on the chart'
0.500 | h4[h4-hc-vague-01]: 'spotlight a category' | golden[gold-ma-02]: 'highlight a category'
0.500 | h4[h4-hc-vague-04]: 'uh highlight a category for me' | golden[gold-ma-02]: 'highlight a category'
0.500 | h4[h4-hc-vague-04]: 'yo highlight one of them' | golden[gold-ma-08]: 'highlight some of them'
0.500 | h4[h4-hc-vague-05]: 'I want to highlight a category.' | golden[gold-ma-02]: 'highlight a category'
```

(b) all 427 `train_actions.jsonl` rows vs all 220 golden test action queries: 93,940 pairs. Pairs >=0.6: **34**. Pairs >=0.7: **7**. Max 0.750. Top 10 (score | train row | golden row):
```
0.750 | train(positive): 'Bandcamp / Direct Sales screen' | golden(positive): 'Bandcamp / Direct Sales'
0.750 | train(positive): 'open the Collaborations wedge' | golden(positive): 'open collaborations wedge'
0.750 | train(missing_arg): 'open a stream' | golden(missing_arg): 'open a revenue stream'
0.750 | train(missing_arg): 'highlight the category' | golden(positive): 'highlight the stream category'
0.714 | train(nearmiss): 'add a new income source' | golden(nearmiss): 'add patreon as a new income source'
0.714 | train(offtopic): "what's the weather in Austin tomorrow" | golden(offtopic): "what's the weather in nashville tomorrow"
0.714 | train(positive): 'open one of my streams, the gigs one' | golden(missing_arg): 'open one of my streams'
0.667 | train(positive): 'Live Performances' | golden(positive): 'open Live Performances'
0.667 | train(positive): 'Licensing / Sync screen' | golden(positive): 'Licensing / Sync'
0.667 | train(positive): 'how are my t-shirts selling' | golden(positive): 'how are the t-shirts selling'
```
Note: the 0.8 rule only applies to pairs of the same row type; cross-type pairs above (e.g. missing_arg vs positive) are shown because the check was not type-restricted. The 0.75 pairs are below the 0.8 drop threshold, so they were kept.

(c) case-insensitive exact query matches:
- train_actions vs test_actions: **0**
- train_actions vs heldout_clean: **0**
- test_actions vs heldout_clean: **0**
- Before the clean filter: test_actions vs heldout_actions: **5**; train_actions vs heldout_actions: **5**.

## 5. Scoring and parsing

### 5a. `spike/score.py` (definitions)
- `wilson_ci` (59-67): Wilson score interval, z = Z_95.
- `exact_correct` (105-115): gold must have exactly 1 answer; calls must be a list of length 1; `name` equal and `arguments` equal after `norm_args`. `norm_args` (88-95) strips string values only; comparison is otherwise case-sensitive.
- `tool_name_correct` (119-126): calls list of length 1 and `name` equal.
- `args_correct` (129-138): tool name equal and args equal (same as exact).
- `is_rejection` (141-146): correct rejection = explicit empty list `[]`; `null` is wrong.
- `score_actions` (148-205):
  - `positives` = rows with `kind == "positive"` (line 72); `non_pos` = every other kind (line 73).
  - `exact_call_acc` = exact_correct over positives (lines 93, 119; denominator = number of positives).
  - `tool_name_acc` = tool_name_correct over positives (94, 120).
  - `arg_exact_given_name`: denominator `arg_n` = positives whose tool name is correct; numerator = args exact among those (97-99, 121). Not all positives.
  - `offtopic_rejection` = is_rejection over **all non-positive kinds** (`nearmiss`, `offtopic`, `missing_arg`), lines 106-112, 122. The metric name does not restrict to `offtopic`.
  - `false_rejection` = positives with `calls == []` (100-101, 123).
  - `parse_failure` = `calls is None` over all rows (85-86, 124).
  - Latency median/p95 by nearest rank (114-132).
- `score_mcnemar` (326-357): paired by id. `exact_call` pairs over positives with exact_correct; `rejection` pairs over non-positives with is_rejection. `b01` = A right and B wrong. p = `mcnemar_p` (316-323), exact two-sided binomial: `min(1, 2*sum_{i<=min} C(n,i)/2^n)`; returns 1.0 when n=0.

### 5b. `spike/run_qwen.py`
- Prompt template (lines 43-46, 105-106): action rows: a single user message whose content is `row["query"]`, no system message, no chart. Q&A rows (`--qa`): user content = chart text + `\n\nQuestion: ` + query (line 45).
- Tools: `QWEN_TOOLS = [{"type": "function", "function": t} for t in TOOLS]` (line 19) passed to `tok.apply_chat_template(..., tools=QWEN_TOOLS, add_generation_prompt=True, enable_thinking=False, tokenize=False)` (105-106). `TOOLS` from `data/tools.json`.
- Training targets (lines 49-60): positive -> assistant `tool_calls` with the gold call; missing_arg -> canned clarification text (ASK, lines 25-28); nearmiss/offtopic -> canned refusal (REFUSE, lines 21-24, empty content, no tool call).
- `parse()` (lines 83-95): finds `<tool_call>...</tool_call>` blocks (regex line 80). No block: returns `None` if the text contains `<tool_call>`, else `[]`. Any block failing `json.loads`, a missing `name`, or a bad type: returns `None`. Otherwise a list of `{"name", "arguments"}`.
- Output post-processing: `<think>` / `</think>` removed and text stripped (line 116); `calls = parse(text)` (117).
- Max tokens: `--max-tokens` default **96** (line 133); `qwen_v2.sh:11` passes `--max-tokens 128` for the Q&A run only; action runs in `qwen_v2.sh:9` use the default 96.
- Decoding: `generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)` (108). **No temperature or sampler argument is passed in code.** The module docstring (line 7-8) says "Greedy decoding"; greedy is therefore mlx_lm's default, not set in the file. Not verified against mlx_lm source.
- Warm-up: first 3 rows generated and not recorded (111-112). Latency = wall-clock ms around `generate` (107-109).
- Adapter: `load(model_path, adapter_path=adapter)` (101), unfused.

### 5c. `spike/run_needle.py`
- Query and tools: `needle.Needle(tools=json.dumps(TOOLS), weights=weights, auto_date=False, stateless=True)` (43); `m.complete(r["query"])` (46, 51). No system prompt, no chart. Same `data/tools.json` as Qwen (line 20).
- Parse / ok rule (lines 53-54): `ok = res.get("success", False) and res.get("type") == "call"`; `calls = norm_calls(res.get("function_calls"))` if ok else `None`. Exceptions -> `calls: None` (58-59) = unparseable.
- Gated vs ungated: `calls` = Needle's emitted calls; calls the confidence gate suppressed go to `"suppressed"` (line 56). Variant file `<out>_ungated.jsonl` (lines 62-68): where `calls == []` and suppressed is non-empty, `calls` is replaced by the suppressed calls.
- Counted variant: the ungated file. Source: `docs/sessions/2026-12-01-model-spike-decisions.md:120` ("tuned Needle's counted score = the ungated file (needle_tuned_test_ungated), per decision 5 ... Gated is reported for info only. Needle base keeps the shipped-gated number as baseline."). Decision E3 (line 121) applied this. Line 62 comment in code confirms the intent.
- Warm-up: 3 rows (45-46). No temperature is passed in `run_needle.py`; the decisions CLI probe used `--temperature 0` (decisions:98), not the runner.
- Needle base baseline: `results/needle_base.json` (shipped gated) and `needle_base_ungated.json`.

## 6. Pre-registration and decision log (quoted lines, `docs/sessions/2026-12-01-model-spike-decisions.md`)
- Winner rule, line 31-35: "Winner rule: metrics on one held-out test set for 4 runs (Needle base/tuned, Qwen base/tuned): exact call accuracy %, tool-name accuracy %, off-topic rejection %, false rejection %, latency ms ... **Exact call accuracy decides; tuned models within 5 pp -> smaller/faster wins; >=90% off-topic rejection required to count; Qwen Q&A reported separately as 'worth ~1 GB more?'.**"
- Line 74: "Golden set is the ONLY test set; teacher 10% test split joins validation; each final model scored once."
- Line 75-76 (Opus review item B): "Qwen must beat Needle by >5 pp exact-call accuracy; if neither tuned model reaches 90% off-topic rejection -> no winner."
- Line 82-88 (Opus review, built-in): "identical query + tools.json for both (no chart fixture on action rows), greedy decoding, unparseable = wrong; Qwen enable_thinking=False in train and eval; seats never see each other's rows, validator dedupes + flags Jaccard>=0.8; ... Qwen iters by val loss, all hparams logged".
- Line 28: "Needle training: local `needle finetune` (`--epochs 10`, `needle build --layers 20`)". Line 118: "Needle training started (train_needle.sh, epochs 10, rank 16)."
- Line 121 (E1-E3, Opus worth-it review): "Applied E1 (batch 8, lr 3e-4, max-len 640) but kept the owner's 3 epochs (Opus proposed 4), E2 (night_run.sh: Qwen first, failures flagged, QA 128 tokens + base QA re-run at 128, test scored once), E3 (this line above)."
- Line 122: "Owner 2026-12-01: Needle epochs 3 -> 4 (Opus E1 in full)." (Conflicts with line 121 "kept the owner's 3 epochs", and with line 28/118 "epochs 10". `train_needle.sh:13` default `${EPOCHS:-4}`; `hparams.txt:2` epochs=4.)
- Line 120: counted variant (ungated), as in section 5c.
- Line 127: "night_run.sh = Opus E2 version (Qwen first, then Needle 4 epochs batch 8 lr 3e-4 max-len 640; failures flagged; test scored once into results/*.score.txt)."
- Line 134: "2026-12-01 22:01 owner said begin now: launchd agent switched to RunAtLoad ... Qwen training first."
- Line 135: "2026-12-02 results ... Qwen tuned 76.9% exact vs Needle tuned 43.8%; strict rule: no winner (Qwen rejection 86.7%, missing_arg 3/10)."
- Line 136: "2026-12-02 owner: Needle 10 epochs run (needle_e10.sh), 4-epoch artifacts kept as *_e4; counted score = ungated per E3."
- Line 137: "Needle e10 done: ungated exact 56.2%, rejection 33.3%; Qwen leads by 20.7 pp (McNemar p=3e-6); verdict unchanged."
- Line 138: h4 data fix (quoted in 3b).
- Line 139: "Qwen v2 done: exact 87.5%, rejection 91.7% ... Test-informed (teacher saw golden missing_arg failures before writing h4). Strict-rule winner: Qwen v2, pending clean held-out confirmation."
- Line 140: "clean held-out (105 rows, fresh Haiku seat): Qwen v2 rejection 93.1% (missing_arg 24/28), exact 33/33; v1 66.7% / missing_arg 5/28. Fix generalises. Strict-rule winner: Qwen v2."
- Timestamps: the decisions file has date-only lines, except line 134 (22:01). Exact times come from file stat times (section 7).
- Final-doc note, `docs/sessions/2026-12-02-model-spike-final.md:63`: "Fused golden rejection 86.7% (below the 90% bar, within noise of 91.7%); re-run the held-out set on the fused model before choosing it."

## 7. Test-set exposure ledger
Times are macOS `stat -f %Sm` modification times for result files (raw jsonl and score files written in the same run).

| time (2026-12-0x) | what was scored on golden `test_actions.jsonl` / `test_qa.jsonl` | what followed |
|---|---|---|
| 12-01 11:14:26 | Needle shipped base (`raw/needle_base.jsonl`, and ungated) | zero-shot baseline; decisions:113-114 |
| 12-01 11:22:44 / 11:24:44 | Qwen base action + Q&A (`raw/qwen_base.jsonl`, `raw/qwen_base_qa.jsonl`) | baseline; decisions:116-117 |
| 12-01 23:52:28-38 | Needle tuned, **4 epochs**, val (`raw/needle_tuned_val.jsonl`) and test (`raw/needle_tuned_test.jsonl`, ungated) | decisions:122 epochs 3->4 was made before this run. Test scored once per night_run.sh (decisions:127). |
| 12-02 02:12:57 | Qwen v1 tuned, action test (`raw/qwen_tuned_test.jsonl`); Q&A at 02:13:45 | Qwen v1 checkpoint pick (iter 240) was by val loss only (pick_qwen_ckpt.py). Test results seen before the Needle 10-epoch decision. |
| 12-02 02:14:50 | Qwen base Q&A at 128 tokens (`raw/qwen_base_qa128.jsonl`) | E2 re-run (decisions:121). |
| 12-02 ~02:19 | `results/needle_e10_nohup.log` (e10 run launched) | **Needle epochs 4 -> 10 chosen after the 4-epoch test score (23:52) and the Qwen v1 test score (02:12)**. Decisions:136. Exact time of owner decision not recorded. |
| 12-02 03:27:28-36 | Needle e10 val (`raw/needle_e10_val.jsonl`) and test (`raw/needle_e10_test.jsonl`, ungated) | decisions:137; verdict unchanged |
| 12-02 06:11:54 | train_h4_missing.jsonl created (teacher had read golden missing_arg failures, per decisions:139 and RESULTS.md:28) | h4 added, gen_validate rerun, Qwen v2 trained (qwen_train.log at 07:38:14) |
| 12-02 07:44:13 / 07:45:19 | Qwen v2 action test (`raw/qwen_v2_test.jsonl`) and Q&A (`raw/qwen_v2_test_qa.jsonl`) | Qwen v2 declared strict-rule winner (decisions:139) |
| 12-02 07:54:52 - 07:55:11 | heldout_actions.jsonl written (fresh Haiku seat, saw only FORMAT.md + tools.json); heldout_clean.jsonl (105) | not golden |
| 12-02 07:56:47 / 07:58:31 | held-out scored: Qwen v2 (`raw/qwen_v2_heldout.jsonl`), v1 (`raw/qwen_v1_heldout.jsonl`) | decisions:140 |
| 12-02 08:42:43 | **Qwen v2 fused build scored on golden test again** (`raw/qwen_v2_fused_test.jsonl`) | final doc:63: fused rejection 86.7%, "re-run the held-out set on the fused model before choosing it". `ls results results/raw` shows no fused held-out file (checked 2026-12-02). |

Additional observations:
- Validation predictions were also run on val (`qwen_v2.sh:9` loops `val test`; `needle_e10_nohup`, `needle_tuned_val`). Val scores were not used for selection except the Qwen checkpoint, which was chosen by the log's val loss.
- Qwen v2 data was written after the golden missing-arg failures were seen (decisions:139, RESULTS.md:28). Qwen v2 hparams and checkpoint pick were unchanged.
- Needle 4-epoch and 10-epoch choices were made after their golden test scores (see rows above). Needle was not retrained on h4 (decisions:138).
- The teacher for h4 is not in a brief file; whether the teacher saw the golden file itself or only the failure list is not recorded (RESULTS.md:28 says "read the 10 golden missing-arg queries").
- Whether the Qwen v1 golden result was seen by the h4 teacher before the Needle e10 decision cannot be fixed to a time from the files.

## 8. Seeds and repeatability
- Qwen training: `--seed 42` (train_qwen.sh:11); `seed: 42` in adapter_config.json.
- Needle training: `--seed 42` (train_needle.sh:13); `seed=42` in hparams.txt lines 2 and 4.
- Split: `SPLIT_SEED = 42` (gen_validate.py:27), `random.Random(SPLIT_SEED).shuffle(groups)` (325-326).
- Q&A perturbation: `perturb(chart, seed)` uses `random.Random(seed)` (gen_validate.py:243-244); train/val seed = `int(md5(f"{group}|{query}")[:8], 16)` (354-356); test perturb base 10_000 (TEST_PERTURB_BASE, line 9 of excerpt; gen_validate.py:26 region).
- Decoding: Qwen greedy by default (no sampler set, see 5b); no `mx.random.seed` call in `run_qwen.py`. Needle decoding: no seed or temperature set in `run_needle.py`.
- Repeats: no run was repeated with a different seed. Qwen v1 and v2 share hparams (seed 42) but differ in data (v2 = +104 rows, `qwen_v2.sh:2`). Needle e4 and e10 differ in epochs; `needle_train.log` was overwritten by the e10 run (`needle_e10.sh:5`), and the e4 log was preserved as `needle_train_e4.log`.
- Byte-level: `results/qwen_train_v1.log` and `results/qwen_train_full.log` differ at byte 1 (cmp). Both contain 10 val lines; the values were not compared byte-for-byte.
- Nondeterminism noted in files:
  - Latency under uncontrolled load: `docs/reviews/2026-12-02-size-capability-opus-verdict.md:14` ("Latency was taken under uncontrolled load").
  - Needle training backend: `needle_train_e4.log` header `backend cpu float32 (compiling...)`.
  - Peak RAM for Needle e10 is process RSS, not comparable (RESULTS.md row).
  - Latency numbers are Mac M4 only; "not verified: on device" (RESULTS.md:3).

## 9. Open questions (not answerable from the files)
1. Who wrote `train_h4_missing.jsonl` and in what session: only "teacher=Claude" (decisions:138). No brief file.
2. Whether the h4 teacher saw the golden file or only the failure list (RESULTS.md:28 says it "read the 10 golden missing-arg queries"); exact start time of h4 writing.
3. Exact time of the owner decision to move Needle 4 -> 10 epochs (only `needle_e10_nohup.log` at 02:19:06 is timestamped).
4. Why `decisions:121` says "kept the owner's 3 epochs" while `decisions:122` says "3 -> 4" and `train_needle.sh:13` defaults to 4; and why `decisions:28` and `decisions:118` say 10 epochs.
5. Val-set size changed (33 at v1, 50 at v2) because the split was regenerated; `decisions:112` (val 33, 35 near-dups, 1 exact) vs `split_report.json` (val 50, near-dup 36, exact 4). Which build produced the v1 valid set used for pick iter 240 is not fully traceable.
6. Whether the greedy default holds for `mlx_lm generate` (no sampler passed, no temperature). Not verified.
7. Whether `pick_qwen_ckpt.py` ever wrote to `best_adapters/` (docstring) vs `best/` (code); the existing folder is `best/`.
8. Whether `qwen_train_v1.log` and `qwen_train_full.log` have the same content (bytes differ).
9. Whether the held-out set was rerun on the fused Qwen v2 build (final doc:63 asks for it; `ls results results/raw` shows no fused held-out file).
10. Qwen adapter rank 8 (adapter_config) vs Needle rank 16: no decision record explains the difference.
11. Cross-type near-dup pairs (section 4b(b)) were not dropped because the rule is same-type only; whether that matches the owner's intent is not recorded.
