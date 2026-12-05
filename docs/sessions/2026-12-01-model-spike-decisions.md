# 2026-12-01: Needle 3 vs Qwen3-1.7B spike — grill decisions

Sources: `docs/sessions/L1-qwen-llamacpp-handoff.md` and `docs/sessions/needle3-distill-handoff.md`
on branch `claude/laughing-einstein-aw7hip`. Target app: creators_house rose chart (`workspaces/creators_house/docs/spec.md`).

## Decisions (owner answers)

0. Alternative to Needle 3: **Qwen3-1.7B** (L1 primary tier). Reason: biggest L1 option that fits phones,
   can do text answers as well as tool calls, mature Mac LoRA path (mlx_lm.lora -> GGUF), Apache 2.0.
1. "Knows the app": **Needle 3 = (a) actions only. Qwen = (a) actions + (b) answers about chart data
   passed in the prompt.** Head-to-head score is on (a); (b) is a Qwen-only extra.
2. Tool schema (both models, 4 fixed tools, offline JSON scoring, no Flutter wiring in the spike):
   - `open_stream(stream_id: enum of the 10 spec ids)`
   - `highlight_category(category: stream|network|products|others)` (not in app yet)
   - `refresh_dashboard()`
   - `open_dashboard()`
   - ~15% off-topic negatives with no tool call.

3. Teacher: **in-session Claude** (Haiku subagents write JSONL; no API key). Python validator gates
   every row. ~470 action rows (>=50 per tool, 10 streams covered, ~15% negatives, 80/10/10 split by
   paraphrase group) + ~200 Qwen-only Q&A rows (answers computed from data, some rows with perturbed
   amounts). Golden test set written by a different seat (Sonnet) than the training rows.

4. Disk: was 4.2 GB free (99%). Cleared Xcode DerivedData + `brew cleanup -s` (no unavailable
   simulators existed). Now 20 GB free. Qwen trains from the 4-bit MLX checkpoint (QLoRA), eval in MLX;
   GGUF conversion only for the winner, after the spike. Mac: M4, 16 GB RAM.

5. Needle training: **local `needle finetune`** (`--epochs 10`, `needle build --layers 20`), no
   confidence head (matches Qwen). **Both models scored zero-shot before finetuning** as baselines.

6. Winner rule: metrics on one held-out test set for 4 runs (Needle base/tuned, Qwen base/tuned):
   exact call accuracy %, tool-name accuracy %, off-topic rejection %, false rejection %, latency ms
   (median/p95, M4), disk MB, peak RAM MB; Qwen-only Q&A accuracy % (±1 pp on percentages).
   **Exact call accuracy decides; tuned models within 5 pp -> smaller/faster wins; >=90% off-topic
   rejection required to count; Qwen Q&A reported separately as "worth ~1 GB more?".**

7. Location: worktree `workspaces/on-device-agent-spike`, branch `spike/needle-vs-qwen-rosechart` from
   `origin/claude/laughing-einstein-aw7hip`. Python in `spike/` with own uv venv: `data/`,
   `gen_validate.py` (row validation + grouped 80/10/10 split), `score.py` (shared scorer = card N6a),
   `train_qwen.sh`, `train_needle.sh`, `results/`. New tasklog card S1 links L1, N6a, N7; S1 result decides
   whether L1 stays a separate track. creators_house is data source only.
8. Routing: training rows = Haiku x3 (by tool group); golden set (~60 rows) = Sonnet seat; scripts =
   cursor junior; installs/training/eval runs = controller (background); verdict = controller (Sonnet).
   Budget: on-device-agent 5 pp this week, stop at 2.5 pp. Scout-first skipped (model survey already in
   L1 handoff). **Owner chose: Opus plan review before building** (split seat: Haiku evidence file ->
   Opus reviews it).

## Plan (build order)
1. Opus plan review (this file + evidence file) -> fixes folded in here.
2. `spike/data/tools.json` (4 tools, enums from creators_house spec sample data) + chart fixture JSON.
3. Scripts via cursor: gen_validate.py, score.py, model runners (MLX Qwen with Qwen3 native tool format,
   thinking disabled; Needle via cactus-needle python), train wrappers.
4. Data: Haiku x3 training rows -> validator -> grouped split. Sonnet golden test set (separate seat).
5. Installs: `uv` venv with mlx-lm and `cactus-needle[train]`; Qwen3-1.7B 4-bit MLX checkpoint.
6. Zero-shot baselines (Needle base, Qwen base) on test set.
7. Train: Needle local finetune + build; Qwen QLoRA via mlx_lm.lora (actions + Q&A rows).
8. Score tuned models; results table in `spike/results/`; verdict by the Q6 rule, in this session.

## Constraints carried in
- Needle Flutter / needle_flutter code is owner-written only (memory: cactus-no-ai-policy). Spike Python
  (data, training, eval) may be Claude-written.

## Open
(filled as the grill continues)

## Ledger
- 2026-12-01 plan review | risk: medium (eval design decides a model choice) | engines: Haiku evidence
  collector -> Opus reviewer (split seat) | rung: owner reads verdict | budget: on-device-agent 5 pp, cap 2.5 pp
  | premium: Opus owns plan-review verdict only / evidence handed down to Haiku / caps 40 tools, 25 turns, no gates

## Opus review (docs/reviews/2026-12-01-spike-plan-opus-review.md): GO WITH FIXES — owner accepted A–G
- A. Golden set ~220 action/off-topic rows (160 action, 60 off-topic incl. 20 near-miss) + ~40 Q&A rows,
  Sonnet seat; Wilson CIs + McNemar paired test. Supersedes "~60 rows" in decision 8.
- Golden set is the ONLY test set; teacher 10% test split joins validation; each final model scored once.
- B. Qwen must beat Needle by >5 pp exact-call accuracy; if neither tuned model reaches 90% off-topic
  rejection -> no winner. 95%/both-must-improve stays as later ship gate.
- C. Mac numbers stand in for phone, labelled "not verified: on device".
- D. Needle scored as shipped 2-bit base, local 4-bit base, 4-bit tuned. Re-download weights first.
- E. No grammar decoding for Qwen; report parse-failure rate.
- F. Qwen3-0.6B out; highlight_category/open_dashboard spike-only; S1 card created before build.
- G. Hard stop at <3 GiB free disk. One model trains at a time. Never download bf16 or fuse.
- Built in: identical query + tools.json for both (no chart fixture on action rows), greedy decoding,
  unparseable = wrong; Qwen enable_thinking=False in train and eval; seats never see each other's rows,
  validator dedupes + flags Jaccard>=0.8; hard categories in golden brief; one external latency/RAM harness
  (/usr/bin/time -l, warm-up, minus baseline); exact-call over action rows only + arg exact-match column;
  Qwen iters by val loss, all hparams logged; Python 3.12, cactus-needle 3.0.6, separate venvs; versions logged;
  "streaming" vs "stream" rule in descriptions + validator; open_stream >=100 train rows (>=8/stream);
  Q&A expected answers computed by script, % within ±1 pp, money within ±0.5%.
- 2026-12-01 data gen | risk: medium | engines: Haiku x3 training rows (h1 open_stream, h2 other tools + negatives, h3 Q&A specs) + Sonnet golden seat (separate, never sees training files) | rung: validator script + controller spot-check | budget: 18% week used, on-device-agent cap 2.5 pp | premium: none

## Status (2026-12-01, context checkpoint)
Done: grill (decisions 1-8, A-G), Opus review, S1 card, spike/data/tools.json, chart_fixture.json, FORMAT.md,
setup.sh run OK (results/versions.txt: py3.12.13, cactus-needle 3.0.6, jax 0.12.1, mlx-lm 0.32.2;
models/needle3 265M incl checkpoints/needle3.safetensors 231M + needle3.cact 34M (2-bit default, 4-bit emb);
models/qwen3-1.7b-4bit 939M; disk 8 GiB free).
In flight: Haiku h1/h2/h3 -> data/train_h1.jsonl, train_h2.jsonl, train_h3_qa.jsonl; Sonnet -> data/golden_raw.jsonl;
hunter -> spike/gen_validate.py and spike/score.py (briefs in spike/briefs/, logs results/hunter_*.log).
Needle API found: `needle run --checkpoint X --query Q --tools T --temperature 0`; `needle finetune JSONL
--checkpoint --epochs --lora-rank --val-split --out`; `needle build [ckpt] --lora A --layers N --out X.cact`;
python `needle.Needle(tools=, weights=, generation=, stateless=)`.
Next: write run_needle.py / run_qwen.py runners (controller, after API probe), run gen_validate, baselines
(Needle shipped 2-bit .cact, Needle local 4-bit build, Qwen base), train Needle then Qwen (one at a time),
score, McNemar, verdict table in spike/results/.

## Status (2026-12-01, after compaction)
- Data done and verified: train_h1 130, train_h2 279, train_h3_qa 200, golden_raw 260 (160 positive, 40 qa, 30 offtopic, 20 nearmiss, 10 missing_arg).
- score.py: hunter pass (selftest 16 OK). gen_validate.py: hunter fail x3 -> scribe-fixer Haiku dispatched.
- Runners written: run_qwen.py, run_needle.py, train_qwen.sh, train_needle.sh.
- Building models/needle3-base-local.cact (local base build) for baseline D.
- Ledger: 2026-12-01 gen_validate fix | risk: low | engine: scribe-fixer Haiku (single file, complete brief, execution failure) | rung: --selftest + real-data run | budget: on-device-agent cap 2.5 pp | premium: none
- needle build without --lora copies the published base archive (byte-identical to models/needle3/needle3.cact, 35.3 MB): Opus fix D's 'local 4-bit base' baseline collapses into the shipped base; one Needle base run only. Tuned build quantisation = whatever needle build uses with --lora (check size after training).
- Split (gen_validate, Haiku fixer pass): train_actions 344, val_actions 33, test_actions 220, train_qa 356, val_qa 36, test_qa 40; 35 near-dups of golden dropped, 1 exact dup, 0 rejects.
- Zero-shot baselines (golden 220 action rows; Mac M4, not verified: on device):
  - Needle shipped base: exact 28.7% [22.3,36.2], off-topic rejection 80.0%, false rejection 48.1%, parse fail 1.8%, median 42.7 ms / p95 75 ms, peak footprint 23 MB, file 35 MB.
  - Needle ungated (suppressed counted): exact 36.2%, rejection 6.7%.
  - Qwen base: exact 45.0% [37.5,52.7], rejection 85.0%, false rejection 32.5%, parse fail 0%, median 1719 ms / p95 4719 ms, peak footprint 1.97 GB, file 939 MB.
  - Qwen base Q&A: 12.5% (5/40); mostly verbose reasoning cut at 64 tokens or tool calls instead of answers.
- Needle training started (train_needle.sh, epochs 10, rank 16).
- 2026-12-01 training worth-it review | risk: medium (night compute + model choice) | engines: Haiku evidence (docs/reviews/2026-12-01-training-worth-it-evidence.md, 600 lines) -> Opus verdict (split seat) | rung: owner reads verdict | budget: on-device-agent cap 2.5 pp | premium: Opus owns verdict only / evidence handed down to Haiku / caps 40 tools, 25 turns, no gates
- Opus 2026-12-01: tuned Needle's counted score = the ungated file (needle_tuned_test_ungated), per decision 5 (no confidence head; local LoRA builds report confidence None). Gated is reported for info only. Needle base keeps the shipped-gated number as baseline.
- Opus worth-it review (docs/reviews/2026-12-01-training-worth-it-opus-review.md): Needle GO WITH CHANGES, Qwen GO. Applied E1 (batch 8, lr 3e-4, max-len 640) but kept the owner's 3 epochs (Opus proposed 4), E2 (night_run.sh: Qwen first, failures flagged, QA 128 tokens + base QA re-run at 128, test scored once), E3 (this line above). Night run 23:00.
- Owner 2026-12-01: Needle epochs 3 -> 4 (Opus E1 in full).

## Status (2026-12-01 20:50, context checkpoint)
- Owner: night run starts 23:00 (moved 23:00 -> 22:00 -> 23:00); reminder push ~21:02 (session-only cron).
- Scheduler: launchd agent ~/Library/LaunchAgents/local.spike.nightrun.plist (fires Dec 1 23:00, runs `caffeinate -is ./night_run.sh`, log results/night_launchd.log). The earlier nohup jobs died when the app session restarted.
- night_run.sh = Opus E2 version (Qwen first, then Needle 4 epochs batch 8 lr 3e-4 max-len 640; failures flagged; test scored once into results/*.score.txt).
- Pending (numbered):
  1. Morning: read results/night_status.txt, score tables, needle_train.log loss curve, hparams.txt best Qwen iter.
  2. Lenient re-parse of Qwen text (bare JSON calls) reported beside strict.
  3. McNemar qwen_tuned_test vs needle_tuned_test_ungated; latency/RAM from *.log; results table + verdict per rule; present to owner.
  4. Remove the launchd plist after the run (`launchctl bootout gui/$(id -u)/local.spike.nightrun; rm ~/Library/LaunchAgents/local.spike.nightrun.plist`).
  5. Budget record after review unit.
- 2026-12-01 22:01 owner said begin now: launchd agent switched to RunAtLoad (no calendar), run started (pid 79275); Qwen training first.
- 2026-12-02 results in spike/results/RESULTS.md. Qwen tuned 76.9% exact vs Needle tuned 43.8%; strict rule: no winner (Qwen rejection 86.7%, missing_arg 3/10). launchd plist removed.
- 2026-12-02 owner: Needle 10 epochs run (needle_e10.sh), 4-epoch artifacts kept as *_e4; counted score = ungated per E3.
- 2026-12-02 Needle e10 done: ungated exact 56.2%, rejection 33.3%; Qwen leads by 20.7 pp (McNemar p=3e-6); verdict unchanged. See RESULTS.md.
- 2026-12-02 owner: 'fix Qwen' -> added data/train_h4_missing.jsonl (80 vague missing_arg + 24 contrast positives, teacher=Claude), re-ran gen_validate (train_actions 344->427), retraining Qwen as v2 (qwen_v2.sh, same hparams, v1 artifacts kept as *_v1). Caveat: Needle was NOT retrained on h4.
- 2026-12-02 Qwen v2 done: exact 87.5%, rejection 91.7% (missing_arg 10/10, nearmiss 15/20 regressed from 19/20), QA 65%. Test-informed (teacher saw golden missing_arg failures before writing h4). Strict-rule winner: Qwen v2, pending clean held-out confirmation.
- 2026-12-02 clean held-out (105 rows, fresh Haiku seat): Qwen v2 rejection 93.1% (missing_arg 24/28), exact 33/33; v1 66.7% / missing_arg 5/28. Fix generalises. Strict-rule winner: Qwen v2.
- 2026-12-02 Opus-high conditions A/D/E run: fused held-out rejection 80.6% (p=0.004 worse than unfused 93.1%) => ship unfused; Needle deterministic; Needle on its own training non-positives rejects 22.8% (0/13 missing-arg).

- 2026-12-02 Condition B done: heldout2 (230 rows) Qwen v2 rejection 85.1% [79.5, 89.4], Needle 14.9%. 90% bar not confirmed; pooled 88.1%. Verdict: no strict-rule winner, Qwen preferred. Next step is the owner's call (more data round vs accept vs bar change).

- 2026-12-02 OWNER DECISION: ship Qwen3-1.7B v2 UNFUSED (4-bit MLX base + LoRA adapter spike/models/qwen-adapter/best, iter 540). Accepted as "no strict-rule winner, Qwen preferred": rejection 85-93% depending on set (pooled 88.1%), below the pre-registered 90% bar on held-out 2. Fused build rejected (80.6% on held-out 1). Needle Flutter integration stays owner-written. Known gaps: missing-arg 77.5%, near-miss 85.5%; not measured on a phone; peak ~2.6 GB.
