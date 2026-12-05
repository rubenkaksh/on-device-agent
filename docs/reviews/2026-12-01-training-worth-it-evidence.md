# Evidence: is tonight's training worth it? (Needle 3 LoRA vs Qwen3-1.7B QLoRA)

Evidence file for the Opus reviewer. Facts only, with file:line or the exact command. No verdict here; Opus decides.

Question for Opus: is it worth spending tonight's compute on (a) a 3-epoch Needle 3 LoRA finetune on CPU (~3-5 h) and (b) a Qwen3-1.7B QLoRA run (MLX GPU, 540 iters), and are the hyperparameters and pipeline sound, so the comparison decides which model to integrate into the Creator's House rose-chart app?

Mission pointer: `workspaces/on-device-agent/PRODUCT.md`. Purpose: Flutter projects running LLMs entirely on-device, no API calls, no cloud dependency. Non-goals include "Cloud or API-backed inference". Principle: "Entirely on-device: no cloud dependency." Both candidate models run locally (Needle via `cactus-needle` python, Qwen via `mlx_lm`), so nothing in the scored pipeline calls a cloud API.

Paths below are relative to the worktree root `/Users/rubenk/projects/sandbox/workspaces/on-device-agent-spike/` unless absolute.

## 0. Collection notes

- Items that could not be collected or are partly collected are listed in section 11.
- The error-sample join script is at `/private/tmp/claude-501/-Users-rubenk-projects-sandbox/e5673920-5fa7-49d8-bf34-20770cde064c/scratchpad/errs.py` (run with `python3 -I`). It imports `spike/score.py` for the exact-match helpers, so the definitions match the scorer.
- Three Bash calls were held by the auto-mode classifier and were reissued alone; the results are the same commands.

## 1. Spike decisions (`docs/sessions/2026-12-01-model-spike-decisions.md`)

### Decision 1 (line 10-11, "Knows the app")

> 1. "Knows the app": **Needle 3 = (a) actions only. Qwen = (a) actions + (b) answers about chart data passed in the prompt.** Head-to-head score is on (a); (b) is a Qwen-only extra.

### Decision 5 (line 28-29, Needle training)

> 5. Needle training: **local `needle finetune`** (`--epochs 10`, `needle build --layers 20`), no confidence head (matches Qwen). **Both models scored zero-shot before finetuning** as baselines.

### Decision 6 (winner rule, line 31-36)

> 6. Winner rule: metrics on one held-out test set for 4 runs (Needle base/tuned, Qwen base/tuned):
>    exact call accuracy %, tool-name accuracy %, off-topic rejection %, false rejection %, latency ms
>    (median/p95, M4), disk MB, peak RAM MB; Qwen-only Q&A accuracy % (±1 pp on percentages).
>    **Exact call accuracy decides; tuned models within 5 pp -> smaller/faster wins; >=90% off-topic
>    rejection required to count; Qwen Q&A reported separately as "worth ~1 GB more?".**

### Opus fixes A-G (line 71-90, "owner accepted A-G"; verbatim from the doc)

> ## Opus review (docs/reviews/2026-12-01-spike-plan-opus-review.md): GO WITH FIXES — owner accepted A–G
> - A. Golden set ~220 action/off-topic rows (160 action, 60 off-topic incl. 20 near-miss) + ~40 Q&A rows,
>   Sonnet seat; Wilson CIs + McNemar paired test. Supersedes "~60 rows" in decision 8.
> - Golden set is the ONLY test set; teacher 10% test split joins validation; each final model scored once.
> - B. Qwen must beat Needle by >5 pp exact-call accuracy; if neither tuned model reaches 90% off-topic
>   rejection -> no winner. 95%/both-must-improve stays as later ship gate.
> - C. Mac numbers stand in for phone, labelled "not verified: on device".
> - D. Needle scored as shipped 2-bit base, local 4-bit base, 4-bit tuned. Re-download weights first.
> - E. No grammar decoding for Qwen; report parse-failure rate.
> - F. Qwen3-0.6B out; highlight_category/open_dashboard spike-only; S1 card created before build.
> - G. Hard stop at <3 GiB free disk. One model trains at a time. Never download bf16 or fuse.
> - Built in: identical query + tools.json for both (no chart fixture on action rows), greedy decoding,
>   unparseable = wrong; Qwen enable_thinking=False in train and eval; seats never see each other's rows,
>   validator dedupes + flags Jaccard>=0.8; hard categories in golden brief; one external latency/RAM harness
>   (/usr/bin/time -l, warm-up, minus baseline); exact-call over action rows only + arg exact-match column;
>   Qwen iters by val loss, all hparams logged; Python 3.12, cactus-needle 3.0.6, separate venvs; versions logged;
>   "streaming" vs "stream" rule in descriptions + validator; open_stream >=100 train rows (>=8/stream);
>   Q&A expected answers computed by script, % within ±1 pp, money within ±0.5%.

Note: the doc's own Plan (line 48-58) and Ledger (66-70) lines are not quoted here.

### Status (2026-12-01, context checkpoint) (line 91-104, verbatim)

> ## Status (2026-12-01, context checkpoint)
> Done: grill (decisions 1-8, A-G), Opus review, S1 card, spike/data/tools.json, chart_fixture.json, FORMAT.md,
> setup.sh run OK (results/versions.txt: py3.12.13, cactus-needle 3.0.6, jax 0.12.1, mlx-lm 0.32.2;
> models/needle3 265M incl checkpoints/needle3.safetensors 231M + needle3.cact 34M (2-bit default, 4-bit emb);
> models/qwen3-1.7b-4bit 939M; disk 8 GiB free).
> In flight: Haiku h1/h2/h3 -> data/train_h1.jsonl, train_h2.jsonl, train_h3_qa.jsonl; Sonnet -> data/golden_raw.jsonl;
> hunter -> spike/gen_validate.py and spike/score.py (briefs in spike/briefs/, logs results/hunter_*.log).
> Needle API found: `needle run --checkpoint X --query Q --tools T --temperature 0`; `needle finetune JSONL
> --checkpoint --epochs --lora-rank --val-split --out`; `needle build [ckpt] --lora A --layers N --out X.cact`;
> python `needle.Needle(tools=, weights=, generation=, stateless=)`.
> Next: write run_needle.py / run_qwen.py runners (controller, after API probe), run gen_validate, baselines
> (Needle shipped 2-bit .cact, Needle local 4-bit build, Qwen base), train Needle then Qwen (one at a time),
> score, McNemar, verdict table in spike/results/.

### Status (2026-12-01, after compaction) (line 105-end, verbatim)

> ## Status (2026-12-01, after compaction)
> - Data done and verified: train_h1 130, train_h2 279, train_h3_qa 200, golden_raw 260 (160 positive, 40 qa, 30 offtopic, 20 nearmiss, 10 missing_arg).
> - score.py: hunter pass (selftest 16 OK). gen_validate.py: hunter fail x3 -> scribe-fixer Haiku dispatched.
> - Runners written: run_qwen.py, run_needle.py, train_qwen.sh, train_needle.sh.
> - Building models/needle3-base-local.cact (local base build) for baseline D.
> - Ledger: 2026-12-01 gen_validate fix | risk: low | engine: scribe-fixer Haiku (single file, complete brief, execution failure) | rung: --selftest + real-data run | budget: on-device-agent cap 2.5 pp | premium: none
> - needle build without --lora copies the published base archive (byte-identical to models/needle3/needle3.cact, 35.3 MB): Opus fix D's 'local 4-bit base' baseline collapses into the shipped base; one Needle base run only. Tuned build quantisation = whatever needle build uses with --lora (check size after training).
> - Split (gen_validate, Haiku fixer pass): train_actions 344, val_actions 33, test_actions 220, train_qa 356, val_qa 36, test_qa 40; 35 near-dups of golden dropped, 1 exact dup, 0 rejects.
> - Zero-shot baselines (golden 220 action rows; Mac M4, not verified: on device):
>   - Needle shipped base: exact 28.7% [22.3,36.2], off-topic rejection 80.0%, false rejection 48.1%, parse fail 1.8%, median 42.7 ms / p95 75 ms, peak footprint 23 MB, file 35 MB.
>   - Needle ungated (suppressed counted): exact 36.2%, rejection 6.7%.
>   - Qwen base: exact 45.0% [37.5,52.7], rejection 85.0%, false rejection 32.5%, parse fail 0%, median 1719 ms / p95 4719 ms, peak footprint 1.97 GB, file 939 MB.
>   - Qwen base Q&A: 12.5% (5/40); mostly verbose reasoning cut at 64 tokens or tool calls instead of answers.
> - Needle training started (train_needle.sh, epochs 10, rank 16).

Note on the last status line: the run that was started was the 10-epoch run and it was killed (section 6). `train_needle.sh` now defaults to `EPOCHS:-3` (line 13).

## 2. Data counts

### 2a. `spike/data/split_report.json` (whole file)

```json
{
  "counts": {"train_actions.jsonl": 344, "val_actions.jsonl": 33, "test_actions.jsonl": 220,
             "train_qa.jsonl": 356, "val_qa.jsonl": 36, "test_qa.jsonl": 40},
  "by_kind": {"positive": 438, "nearmiss": 63, "missing_arg": 27, "offtopic": 69, "qa": 432},
  "by_tool": {"open_stream": 196, "highlight_category": 92, "refresh_dashboard": 75, "open_dashboard": 75},
  "by_answer_spec_type": {"stream_share": 44, "stream_amount": 44, "category_total": 44, "category_share": 42,
                          "total": 44, "top_stream": 40, "bottom_stream": 44, "rank_of_stream": 44,
                          "compare": 44, "count_streams": 42},
  "rejects": 0, "near_dup_dropped": 35, "exact_dup_dropped": 1, "input_rows": 869
}
```

### 2b. Action rows by kind per split

Command: `python3 -I -c "...collections.Counter(json.loads(l).get('kind') ...)"` over `spike/data/{train,val,test}_actions.jsonl`.

| split | rows | positive | nearmiss | offtopic | missing_arg |
|---|---|---|---|---|---|
| train_actions | 344 | 248 | 40 | 39 | 17 |
| val_actions | 33 | 30 | 3 | 0 | 0 |
| test_actions | 220 | 160 | 20 | 30 | 10 |

Fact: `val_actions.jsonl` has no offtopic or missing_arg rows. The val loss used for Qwen checkpoint selection (section 8) is computed over the whole valid file (actions + Q&A), not over a rejection metric.

Q&A splits (from 2a): train_qa 356, val_qa 36, test_qa 40. `by_answer_spec_type` totals above are over all 432 Q&A rows, not per split.

Not in `spike/data/`: `data/mlx/` is not built yet (listing of `spike/data/`), so Qwen train/valid row counts are only known from the split sizes: train 344 + 356 = 700, valid 33 + 36 = 69 (the build is `run_qwen.py build-data`, section 8).

## 3. Baseline scores (test set)

Commands (run from the worktree root):

- `python3 spike/score.py actions --gold spike/data/test_actions.jsonl --pred spike/results/raw/needle_base.jsonl --out /private/tmp/claude-501/x_needle_base.json --name needle_base`
- same with `--pred spike/results/raw/needle_base_ungated.jsonl --name needle_base_ungated`
- same with `--pred spike/results/raw/qwen_base.jsonl --name qwen_base`
- `python3 spike/score.py qa --gold spike/data/test_qa.jsonl --pred spike/results/raw/qwen_base_qa.jsonl --out /tmp/y.json --name q`

Output JSON was written to `/private/tmp/claude-501/x_needle_base.json`, `x_needle_base_ungated.json`, `x_qwen_base.json`, `x_q.json` (the `/tmp` paths in the brief were replaced with this path). Tables are verbatim:

```
== actions: needle_base ==
  metric                         k/n   prop  95% CI
  exact_call_acc             46/160  0.287  [0.223, 0.362]
  tool_name_acc              46/160  0.287  [0.223, 0.362]
  arg_exact_given_name       46/46   1.000  [0.923, 1.000]
  offtopic_rejection         48/60   0.800  [0.682, 0.882]
  false_rejection            77/160  0.481  [0.405, 0.558]
  parse_failure               4/220  0.018  [0.007, 0.046]
  by_kind (rejection):
  missing_arg                10/10   1.000  [0.722, 1.000]
  nearmiss                   13/20   0.650  [0.433, 0.819]
  offtopic                   25/30   0.833  [0.664, 0.927]
  by_tag (exact_call_acc):
  indirect                    1/36   0.028  [0.005, 0.142]
  label_wording               8/19   0.421  [0.231, 0.637]
  short                      13/36   0.361  [0.225, 0.524]
  slang                       1/37   0.027  [0.005, 0.138]
  trap                        4/9    0.444  [0.189, 0.733]
  typo                        8/31   0.258  [0.137, 0.432]
  voice                       7/20   0.350  [0.181, 0.567]
  latency_ms: n=220 median=42.7 p95=75.0 (nearest-rank)

== actions: needle_base_ungated ==
  metric                         k/n   prop  95% CI
  exact_call_acc             58/160  0.362  [0.292, 0.439]
  tool_name_acc              72/160  0.450  [0.375, 0.527]
  arg_exact_given_name       58/72   0.806  [0.700, 0.880]
  offtopic_rejection          4/60   0.067  [0.026, 0.159]
  false_rejection             2/160  0.013  [0.003, 0.044]
  parse_failure               4/220  0.018  [0.007, 0.046]
  by_kind (rejection):
  missing_arg                 0/10   0.000  [0.000, 0.278]
  nearmiss                    0/20   0.000  [0.000, 0.161]
  offtopic                    4/30   0.133  [0.053, 0.297]
  by_tag (exact_call_acc):
  indirect                    1/36   0.028  [0.005, 0.142]
  label_wording              10/19   0.526  [0.317, 0.727]
  short                      16/36   0.444  [0.295, 0.604]
  slang                       4/37   0.108  [0.043, 0.247]
  trap                        5/9    0.556  [0.267, 0.811]
  typo                       13/31   0.419  [0.264, 0.592]
  voice                       9/20   0.450  [0.258, 0.658]
  latency_ms: n=220 median=42.7 p95=75.0 (nearest-rank)

== actions: qwen_base ==
  metric                         k/n   prop  95% CI
  exact_call_acc             72/160  0.450  [0.375, 0.527]
  tool_name_acc              75/160  0.469  [0.393, 0.546]
  arg_exact_given_name       72/75   0.960  [0.889, 0.986]
  offtopic_rejection         51/60   0.850  [0.739, 0.919]
  false_rejection            52/160  0.325  [0.257, 0.401]
  parse_failure               0/220  0.000  [0.000, 0.017]
  by_kind (rejection):
  missing_arg                 8/10   0.800  [0.490, 0.943]
  nearmiss                   13/20   0.650  [0.433, 0.819]
  offtopic                   30/30   1.000  [0.886, 1.000]
  by_tag (exact_call_acc):
  indirect                   13/36   0.361  [0.225, 0.524]
  label_wording               8/19   0.421  [0.231, 0.637]
  short                      13/36   0.361  [0.225, 0.524]
  slang                      14/37   0.378  [0.241, 0.539]
  trap                        3/9    0.333  [0.121, 0.646]
  typo                       19/31   0.613  [0.438, 0.763]
  voice                       6/20   0.300  [0.145, 0.519]
  latency_ms: n=220 median=1719.3 p95=4718.5 (nearest-rank)

== qa: q ==
  metric                         k/n   prop  95% CI
  qa_acc                      5/40   0.125  [0.055, 0.261]
  by_unit:
  compare                     0/4    0.000  [0.000, 0.490]
  count                       0/8    0.000  [0.000, 0.324]
  money                       2/12   0.167  [0.047, 0.448]
  percent                     0/8    0.000  [0.000, 0.324]
  stream                      3/8    0.375  [0.137, 0.694]
```

Scorer definitions (`spike/score.py`): `exact_correct` at line 105 (needs exactly one gold answer, exactly one call, same name, args equal after strip); `is_rejection` at line 141 (calls must be an explicit empty list; null is wrong).

## 4. Error samples

Join: gold `spike/data/test_actions.jsonl` (keys `id, query, answers, group, kind, tags`) with `spike/results/raw/needle_base.jsonl` and `qwen_base.jsonl` on `id`. First 10 in id order.

### 4a. Needle base false rejections

Definition: gold kind `positive`, prediction `calls` equal to `[]` or null. Count from the join = 80 (77 with `calls == []`, 3 with `calls == null`: test-0062, test-0068, test-0090). The scorer's `false_rejection` is 77/160 because it counts only the empty-list case.

| id | query | gold | pred calls | needle `suppressed` | `confidence` |
|---|---|---|---|---|---|
| test-0003 | spotfy royalties pls | open_stream(streaming) | [] | open_stream(streaming) | 0.0423 |
| test-0004 | um so like can you pull up the apple music stuff | open_stream(streaming) | [] | open_stream(youtube) | 0.1458 |
| test-0005 | only the streaming wedge, not the youtube one | open_stream(streaming) | [] | open_stream(streaming) | 0.07 |
| test-0006 | wondering if my DSP payouts went up after the album dropped | open_stream(streaming) | [] | highlight_category(stream) | 0.0403 |
| test-0007 | tidal and deezer pennies, where are they | open_stream(streaming) | [] | open_stream(direct_sales), open_stream(youtube) | 0.0045 |
| test-0009 | open my adsense earnings | open_stream(youtube) | [] | highlight_category(others) | 0.075 |
| test-0010 | yotube money | open_stream(youtube) | [] | open_stream(youtube) | 0.182 |
| test-0011 | hey uh show me what the channel made from ads | open_stream(youtube) | [] | open_stream(streaming) | 0.0332 |
| test-0012 | are my YT views paying off at all | open_stream(youtube) | [] | highlight_category(stream) | 0.0881 |
| test-0013 | tap YouTube Revenue | open_stream(youtube) | [] | open_stream(youtube) | 0.0419 |

Fact: in every one of these rows the gold call is `open_stream` and the suppressed candidate is the same gold call in 4 of 10 rows (test-0003, 0005, 0010, 0013), and a different call in the rest.

### 4b. Qwen base wrong rows

Definition: positive rows that fail `exact_correct`, plus non-positive rows that fail `is_rejection`. Count from the join = 97 of 220 (88 positive rows not exact, 9 non-positive rows not correctly rejected). First 10 in id order, Qwen `text` truncated to 150 chars:

| id | query | gold | qwen calls | qwen text[:150] |
|---|---|---|---|---|
| test-0004 | um so like can you pull up the apple music stuff | open_stream(streaming) | open_stream(stream_id=apple_music) | `<tool_call>\n{"name": "open_stream", "arguments": {"stream_id": "apple_music"}}\n</tool_call>` |
| test-0005 | only the streaming wedge, not the youtube one | open_stream(streaming) | [] | `{"name": "open_stream", "arguments": {"stream_id": "streaming"}}` (no `<tool_call>` wrapper) |
| test-0006 | wondering if my DSP payouts went up after the album dropped | open_stream(streaming) | [] | "To check if your DSP payouts increased after the album dropped, I would need to see the revenue data for the period before and after the album release" |
| test-0007 | tidal and deezer pennies, where are they | open_stream(streaming) | [] | "The terms \"Tidal and Deezer pennies\" refer to revenue generated from streaming services. Tidal and Deezer are two major streaming platforms that pay r" |
| test-0008 | youtube revenue | open_stream(youtube) | highlight_category(category=youtube) | `<tool_call>\n{"name": "highlight_category", "arguments": {"category": "youtube"}}\n</tool_call>` |
| test-0010 | yotube money | open_stream(youtube) | highlight_category(category=youtube) | `<tool_call>\n{"name": "highlight_category", "arguments": {"category": "youtube"}}\n</tool_call>` |
| test-0011 | hey uh show me what the channel made from ads | open_stream(youtube) | highlight_category(category=ads) | `<tool_call>\n{"name": "highlight_category", "arguments": {"category": "ads"}}\n</tool_call>` |
| test-0012 | are my YT views paying off at all | open_stream(youtube) | [] | "To determine if your YouTube views are paying off, I need to check your YouTube earnings. Could you please provide the amount of money you've earned f" |
| test-0013 | tap YouTube Revenue | open_stream(youtube) | highlight_category(category=youtube) | `<tool_call>\n{"name": "highlight_category", "arguments": {"category": "youtube"}}\n</tool_call>` |
| test-0014 | did the music videos earn anything this month | open_stream(youtube) | [] | "The music videos earned $1,200 this month." |

Facts from these rows:
- `apple_music` is not one of the chart stream ids (`streaming, youtube, direct_sales, live, commissions, collaborations, licensing, merch, fan_support, brands`, from `spike/data/test_qa.jsonl` chart block).
- test-0005: the text is a correct `open_stream(streaming)` JSON without the `<tool_call>` wrapper; the parser in `run_qwen.py` (TOOL_RE at line 80, parse() at line 83) reads only wrapped calls, so it is scored `[]`.
- test-0006, 0007, 0012, 0014: the model answered in prose rather than calling a tool.
- Several rows call `highlight_category` where `open_stream` was gold (test-0008, 0010, 0011, 0013).

## 5. Memory and latency (raw logs, `/usr/bin/time -l` output)

Command: `grep -nE "real|maximum resident|peak memory" spike/results/raw/*.log`

```
spike/results/raw/needle_base.log:2:       11.40 real        37.59 user         1.40 sys
spike/results/raw/needle_base.log:3:           129531904  maximum resident set size
spike/results/raw/needle_base.log:19:            23298432  peak memory footprint
spike/results/raw/qwen_base.log:2:      498.50 real        29.42 user        11.92 sys
spike/results/raw/qwen_base.log:3:           690257920  maximum resident set size
spike/results/raw/qwen_base.log:19:          1971619352  peak memory footprint
spike/results/raw/qwen_base_qa.log:2:      119.91 real         7.89 user         3.70 sys
spike/results/raw/qwen_base_qa.log:3:           458948608  maximum resident set size
spike/results/raw/qwen_base_qa.log:19:          1958364624  peak memory footprint
```

- `needle_base_ungated.log` does not exist (grep error: No such file or directory), so no time or memory line for the ungated run.
- These are whole-process figures (`real` is wall time for the whole run over 220 rows, including model load). The per-row medians/p95 are the scorer's `latency_ms` (section 3), not these totals.
- Model file sizes: Needle base `needle_base.json` reports "file 35 MB" (decisions Status, section 1); `models/needle3-base-local.cact` is 33.7M (`ls spike/models/`); Qwen `models/qwen3-1.7b-4bit` 939M (section 1 Status).

## 6. Needle training

### 6a. `spike/train_needle.sh` (whole file, lines 1-18)

```bash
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
$N finetune data/needle/train.jsonl --checkpoint "$BASE" --epochs "${EPOCHS:-3}" --val-split 0 --seed 42 \
   --lora-rank 16 --lora-alpha 32 --out models/needle3-adapter.safetensors 2>&1 | tee results/needle_train.log
guard
$N build "$BASE" --lora models/needle3-adapter.safetensors --out models/needle3-tuned.cact
echo "hparams: epochs=${EPOCHS:-3} lora_rank=16 alpha=32 seed=42 lr=default batch=default train_rows=$(wc -l < data/needle/train.jsonl)" >> results/hparams.txt
ls -la models/*.cact
echo NEEDLE_TRAIN_OK
```

Facts: `--val-split 0` (no validation, so no val loss is logged); `--lr` and `--batch-size` are not passed (defaults); `--checkpoint` is the local `models/needle3/checkpoints/needle3.safetensors`.

### 6b. `spike/results/needle_train.log` (whole file, the killed 10-epoch run)

```
  backend   cpu  float32
  depth     20 layers
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
  fetch     tokenizer tokenizer  downloading from Hugging Face
  data      344 examples  seq_len 1024  cap 1024
  numerics  CQ W4 STE + A8 (matches export)
  lora      rank 16  alpha 32  5 weight groups
  schedule  220 steps  warmup 11  cosine decay  clip 1.0  (compiling...)
  step      4/220  loss 0.9128
  step      8/220  loss 1.2291
  step      12/220  loss 1.0217
  step      16/220  loss 1.2041
```

`spike/results/needle_train_full.log` (the night-run copy of the same stage) ends with:

```
train_needle.sh: line 14: 10676 Terminated: 15          $N finetune data/needle/train.jsonl --checkpoint "$BASE" --epochs 10 --val-split 0 --seed 42 --lora-rank 16 --lora-alpha 32 --out models/needle3-adapter.safetensors 2>&1
     10677 Done                    | tee results/needle_train.log
```

Facts:
- The killed run reached step 16 of 220 (loss 1.2041 at step 16; 0.9128 at step 4). It was ended by SIGTERM (exit 15) with `--epochs 10`.
- Wall time (about 60 min for ~16 steps, CPU float32) is the user's figure; no timestamps in the log to confirm it.
- The log shows no `--epochs` echo line; the 10 comes from the shell line above.
- Batch size: 220 steps / 10 epochs = 22 steps per epoch; 344 rows / 22 = 15.6, so ceil(344 / 16) = 22, i.e. batch 16 inferred. Not printed by the tool (`--batch-size` default not shown in help).

### 6c. `needle finetune --help` (condensed: wrapped option lines joined, text otherwise as printed by `spike/.venv-needle/bin/needle finetune --help`)

```
usage: needle finetune [-h] [--checkpoint CHECKPOINT] [--epochs EPOCHS]
                       [--batch-size BATCH_SIZE] [--lr LR]
                       [--lora-rank LORA_RANK] [--lora-alpha LORA_ALPHA]
                       [--max-len MAX_LEN] [--val-split VAL_SPLIT]
                       [--seed SEED] [--generate GENERATE] [--model MODEL]
                       [--workers WORKERS] [--checkpoint-dir CHECKPOINT_DIR]
                       [--out OUT]
                       jsonl_path

  --checkpoint CHECKPOINT   Base model checkpoint (auto-downloads from HuggingFace if omitted)
  --epochs EPOCHS
  --batch-size BATCH_SIZE
  --lr LR
  --lora-rank LORA_RANK     LoRA adapter rank (default: 16)
  --lora-alpha LORA_ALPHA   LoRA scaling alpha (default: 32)
  --max-len MAX_LEN         Max training sequence length
  --val-split VAL_SPLIT     Fraction of examples held out for validation (0 disables)
  --seed SEED               Random seed for LoRA init, validation split, and epoch shuffling
  --generate GENERATE       Generate N extra examples via OpenRouter before training (0 = off)
  --model MODEL             OpenRouter model for --generate
  --workers WORKERS         Concurrent OpenRouter requests when generating (default: 8)
  --checkpoint-dir CHECKPOINT_DIR
  --out OUT                 Output adapter path (.safetensors)
```

Compute, EPOCHS=3 (as in the night run): 22 steps per epoch at batch 16, so 3 x 22 = 66 steps (a single global ceil(3 x 344 / 16) would give 65). Wall time at the killed run's rate is not measured beyond the user's ~60 min for 16 steps, so the 3-epoch time is an extrapolation: about 66 / 16 x 60 min = ~4.1 h at that rate (estimate, not measured).

## 7. Needle example length

Command: `python3 -I` one-liner over `spike/data/needle/train.jsonl` and `spike/data/tools.json` (no `needle` import).

- `needle train.jsonl` lines: 344
- Characters per line: max 2336, median 2223, min 2157
- Keys per line: `query`, `tools`, `answers` (so the tool schema is repeated in every row)
- `json.dumps(tools)` (default separators): 2108 chars; with compact separators: 2041 chars

Fact: the tool list is about 2.1k of the roughly 2.2k characters in a median row, so the per-example text is mostly the tool schema.

## 8. Qwen training

### 8a. `spike/train_qwen.sh` (whole file)

```bash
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
```

Hyperparameters: LoRA, 16 layers, batch 4, lr 1e-4, iters 540 (`ITERS` default, line 8), seed 42, eval every 60 steps (`--steps-per-eval 60`), `--val-batches -1` (whole valid set), `--save-every 60`, max seq 2048, `--mask-prompt` (loss on the assistant turn only).

### 8b. Epochs and row counts

- `data/mlx/` does not exist yet (`spike/data/` listing), so row counts come from the split sizes: train 344 + 356 = 700; valid 33 + 36 = 69.
- Epochs = 540 iters x batch 4 / train rows = 2160 / 700 = 3.09 epochs.

### 8c. `spike/pick_qwen_ckpt.py` (whole file)

```python
"""Pick the Qwen adapter checkpoint with the lowest val loss from results/qwen_train.log; copy it to models/qwen-adapter/best_adapters/."""
import re, shutil, sys
from pathlib import Path
here = Path(__file__).parent
log = (here / "results/qwen_train.log").read_text()
vals = [(float(l), int(i)) for i, l in re.findall(r"^\s*(\d+)\s+val\s+([\d.]+)", log, re.M)]
vals += [(float(l), int(i)) for i, l in re.findall(r"Iter (\d+): Val loss ([\d.]+)", log)]
vals = [v for v in vals if v[1] > 0]
if not vals:
    sys.exit("no val loss lines")
loss, it = min(vals)
src = here / f"models/qwen-adapter/{it:07d}_adapters.safetensors"
dst = here / "models/qwen-adapter/best"
dst.mkdir(exist_ok=True)
shutil.copy(src, dst / "adapters.safetensors")
shutil.copy(here / "models/qwen-adapter/adapter_config.json", dst / "adapter_config.json")
print(f"best iter {it} val loss {loss}; all: {sorted(vals, key=lambda v: v[1])}")
(here / "results/hparams.txt").open("a").write(f"qwen best checkpoint: iter {it} val_loss {loss}\n")
```

Facts: selection is the minimum val loss over checkpoints at iters that are > 0. With `--save-every 60` and 540 iters, the candidate checkpoints are iters 60, 120, ..., 540 (9 candidates; inferred from the flags). The script writes to `results/hparams.txt`, which does not exist yet. Note: the script's `dst.mkdir(exist_ok=True)` creates `models/qwen-adapter/best` (not `best_adapters/` as its docstring says).

### 8d. `spike/run_qwen.py` lines 1-80 (data build and targets)

Verbatim (lines 1-79; line 80 is the `TOOL_RE` regex, shown in the list below the code block):

```python
"""Qwen3-1.7B (MLX 4-bit) runner for the rose-chart spike.

  build-data  -> data/mlx/{train,valid}.jsonl (chat format with tools, for mlx_lm.lora --mask-prompt)
  predict     -> predictions JSONL for score.py

Prompt symmetry (Opus review fix 4): action rows get only the query + tools.json, no system prompt,
no chart. Q&A rows get tools + the chart rendered as text + the question. Greedy decoding,
enable_thinking=False in both training and inference.
"""
import argparse
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
TOOLS = json.loads((DATA / "tools.json").read_text())
QWEN_TOOLS = [{"type": "function", "function": t} for t in TOOLS]

REFUSE = {
    "offtopic": "Sorry, I can only help with your revenue dashboard.",
    "nearmiss": "Sorry, I can't do that from the dashboard.",
}
ASK = {
    "open_stream": "Which revenue stream would you like to open?",
    "highlight_category": "Which category would you like to highlight: Stream, Network, Products or Others?",
}


def money(minor):
    return f"${minor / 100:,.2f}"


def chart_text(chart):
    cats = {c["id"]: c["label"] for c in chart["categories"]}
    lines = [f"Revenue dashboard ({chart.get('currency', 'USD')}):"]
    for s in chart["streams"]:
        lines.append(f"- {s['label']} [id: {s['id']}, category: {cats.get(s['category_id'], 'Others')}]: {money(s['gross_minor'])}")
    return "\n".join(lines)


def user_msg(row, qa):
    if qa:
        return {"role": "user", "content": f"{chart_text(row['chart'])}\n\nQuestion: {row['query']}"}
    return {"role": "user", "content": row["query"]}


def target_msg(row, qa):
    if qa:
        return {"role": "assistant", "content": row["expected"]["text"]}
    if row["kind"] == "positive":
        c = row["answers"][0]
        return {"role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]}
    if row["kind"] == "missing_arg":
        q = row["query"].lower()
        key = "highlight_category" if ("categor" in q or "highlight" in q or "group" in q) else "open_stream"
        return {"role": "assistant", "content": ASK[key]}
    return {"role": "assistant", "content": REFUSE.get(row["kind"], REFUSE["offtopic"])}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def build_data(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid")):
        rows = []
        for r in read_jsonl(DATA / f"{split}_actions.jsonl"):
            rows.append({"messages": [user_msg(r, False), target_msg(r, False)], "tools": QWEN_TOOLS})
        for r in read_jsonl(DATA / f"{split}_qa.jsonl"):
            rows.append({"messages": [user_msg(r, True), target_msg(r, True)], "tools": QWEN_TOOLS})
        (out / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(name, len(rows))
```

Facts from this code:
- Action rows: user message is the bare query, no chart, no system prompt; Q&A rows: chart text plus question. Targets: positive = a `tool_calls` message; missing_arg = a fixed clarification question chosen by keyword; nearmiss and offtopic = a fixed refusal string.
- Training targets for Q&A are `row["expected"]["text"]`, i.e. the script-computed answer text.
- Hardcoded refusals and clarifications: the trained model learns a fixed refusal wording for every off-topic or near-miss row (REFUSE lines 21-24, ASK lines 25-28, target_msg lines 49-61).

## 9. Pipeline

### 9a. `spike/night_run.sh` (whole file)

```bash
#!/bin/bash
# Night pipeline: Needle 3-epoch finetune -> predict, then Qwen QLoRA -> pick ckpt by val loss -> predict.
# Aborts before each stage if results/night_HOLD exists (set it to cancel after a no-go review).
cd "$(dirname "$0")"
S=results/night_status.txt
log() { echo "$(date '+%F %T') $*" | tee -a "$S"; }
hold() { [ -f results/night_HOLD ] && { log "HOLD file present, stopping before: $1"; exit 3; }; return 0; }
export NEEDLE_TELEMETRY=0
T="/usr/bin/time -l"
hold needle_train; log "needle train start (EPOCHS=${EPOCHS:-3})"
EPOCHS=${EPOCHS:-3} bash train_needle.sh > results/needle_train_full.log 2>&1 || { log "needle train FAILED"; exit 1; }
log "needle train done"
for split in val test; do
  $T .venv-needle/bin/python run_needle.py predict --weights models/needle3-tuned.cact --gold data/${split}_actions.jsonl --out results/raw/needle_tuned_${split}.jsonl > results/raw/needle_tuned_${split}.log 2>&1 || log "needle predict $split FAILED"
done
log "needle predict done"
hold qwen_train; log "qwen train start"
bash train_qwen.sh > results/qwen_train_full.log 2>&1 || { log "qwen train FAILED"; exit 1; }
.venv-mlx/bin/python pick_qwen_ckpt.py >> "$S" 2>&1 || { log "pick ckpt FAILED"; exit 1; }
A=models/qwen-adapter/best
for split in val test; do
  $T .venv-mlx/bin/python run_qwen.py predict --adapter $A --gold data/${split}_actions.jsonl --out results/raw/qwen_tuned_${split}.jsonl > results/raw/qwen_tuned_${split}.log 2>&1 || log "qwen predict $split FAILED"
  $T .venv-mlx/bin/python run_qwen.py predict --qa --max-tokens 64 --adapter $A --gold data/${split}_qa.jsonl --out results/raw/qwen_tuned_${split}_qa.jsonl > results/raw/qwen_tuned_${split}_qa.log 2>&1 || log "qwen qa predict $split FAILED"
done
log "NIGHT_RUN_OK"
```

Facts about the pipeline:
- Stages are sequential (Needle train, Needle predict, Qwen train, pick checkpoint, Qwen predict). Each training stage is guarded by `results/night_HOLD` (the file is not present at collection time, per `ls spike/results/`).
- Predictions are made on the `val` and `test` splits for both models. The tuned Qwen Q&A predictions use `--max-tokens 64`, the same cap as the base Q&A run.
- The night run does not score: no `score.py` call appears in `night_run.sh`.
- Failures: each stage exits non-zero and logs FAILED, except the predict stages which log FAILED and continue (`|| log ...` without `exit`). A failed Needle or Qwen predict therefore does not stop the run, and `NIGHT_RUN_OK` is logged regardless.
- `train_needle.sh` writes its own `NEEDLE_TRAIN_OK` line; `night_run.sh` redirects its output to `results/needle_train_full.log` and does not check for that line.

### 9b. `spike/results/night_status.txt` (verbatim)

```
2026-12-01 12:45:40 scheduled night_run.sh for 23:00 (pid 38710)
```

Fact: the only line is the scheduling entry. No stage has started according to this file (no "needle train start" line). The Needle stage logs `needle train start` only when the script runs; `night_status.txt` has no such line.

## 10. Versions and machine

`spike/results/versions.txt` (verbatim):

```
# versions
Python 3.12.13
cactus-needle                3.0.6
jax                          0.12.1
jaxlib                       0.12.1
Python 3.12.13
mlx               0.32.5
mlx-lm            0.32.2
mlx-metal         0.32.5
```

Machine:
- `sysctl -n hw.memsize machdep.cpu.brand_string` gives `17179869184` (16 GiB) and `Apple M4`.
- `df -g /` gives 460 GiB total, 18 used, 9 available, 68% capacity (`/dev/disk3s1s1`). The training scripts' `guard` uses `df -g ~` (same volume) with a 3 GiB floor (`train_needle.sh` line 5, `train_qwen.sh` line 5).

## 11. Items not collected, or partly collected

- Item 5 (`needle_base_ungated.log`): no such file in `spike/results/raw/`; no time or memory numbers for the ungated Needle run. Partly collected: only the scorer table in section 3.
- Item 6 (Needle training): the killed run's wall time (~60 min) is the user's figure; the log has no timestamps. Batch size 16 is inferred from 220 steps / 10 epochs / 344 rows, not printed by the tool. The 3-epoch time (~4 h) in section 6c is an extrapolation.
- Item 8 (Qwen): `data/mlx/train.jsonl` and `valid.jsonl` are not built; row counts are from the split sizes (700 and 69), not from the files.
- Item 8 (`results/hparams.txt`): the file does not exist, so no logged hyperparameter line from a real run.
- Item 9 (pipeline): `night_status.txt` contains only the scheduling line; no run output exists yet, so the night pipeline has not been exercised end to end.
- Qwen checkpoint candidate list (section 8c, iters 60-540 at every 60) is inferred from the flags, not from a `models/qwen-adapter/` listing; that directory does not exist yet.
- No measured Qwen LoRA training speed (no `qwen_train.log` exists), so the 540-iter wall time is not known.
