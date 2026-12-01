# Needle 3 handoff: distill and finetune it with Claude as teacher

Audience: a local Claude Code session (or you) on a Mac. Training and `needle build` need the Mac JAX stack. The cloud session that wrote this had no GPU, no Flutter SDK and no Needle tooling, so **nothing here has been run**.

Follow `AGENTS.md` and `loop-constraints.md`. Background: `docs/needle3_implementation_plan.md` (Phases 5-7), `docs/needle_m0_results.md`, `docs/needle_flutter_agent_briefs.md`, `docs/needle_flutter_contribution_guide.md`.

## Goal

Make Needle 3 handle your own fixed actions better than the base model, using Claude to generate training data, then LoRA finetuning.

## What is possible

- **Claude as teacher (sequence-level distillation):** generate paraphrased user utterances paired with correct tool calls for the fixed action registry. Include negatives (no tool applies), missing arguments and ambiguous phrasing.
- **LoRA finetune:** `needle finetune` then `needle build --lora`, as in Phase 6.
- **Your corrections as extra data:** the opt-in JSONL export from the Phase 5 memory feeds back in.
- **Eval gate:** a golden set with an 80/10/10 split by paraphrase group. Ship a tuned model only if it beats the current one on action accuracy and off-topic rejection.

## What is not possible, or limited

- **No logit-level distillation:** Claude exposes no token probabilities. Distillation here is imitation of outputs only.
- **Capability ceiling:** Needle 3 is 29-121M parameters. Expect single-turn tool selection and argument extraction, not reasoning or chat.
- **Fixed tools only:** runtime-registered tools are never trained. They rely on descriptions and the correction memory.
- **Confidence head:** local builds are 4-bit and report `confidence: null`. Use `needle platform finetune` if you need confidence gating.
- **More than 5 tools:** only the top 5 are retrieved per turn.
- **System prompt:** it takes facts only (date, locale), not instructions. Behavior comes from training, tool names, descriptions, schema constraints and regex `triggers`.
- **Model swaps:** the engine cannot unload weights, so new weights need an app restart.
- **Overfitting:** small datasets overfit. Use synthetic variety and negatives.

## Dataset format

One row per example:

```json
{"query": "...", "tools": [...], "answers": [{"name": "...", "arguments": {...}}]}
```

- At least 50 paraphrases per fixed tool.
- About 15% off-topic negatives with `"answers": []`.
- Split 80/10/10 by paraphrase group so the same wording never appears in two splits.

## Commands (from Phase 6)

```bash
pip install "cactus-needle[train]"
needle finetune data/train.jsonl --epochs 10 --out adapter.safetensors
needle build --lora adapter.safetensors --layers 20 --out needle3-app-vN.cact
```

Then: run the Phase 7 eval, upload the `.cact`, bump `manifest.json`, and let the app switch on next launch with the previous model kept for rollback.

## Tool schema to target

Default: the six demo actions in the plan (`add_note`, `set_reminder`, `open_screen`, `toggle_theme`, `clear_notes` fixed; `run_shortcut` runtime, so not trained). If you prefer the M1 reminder tools (create/list/complete reminder), say so. Write tool names in words users say, state triggers in descriptions, and put formats in descriptions and constraints in the schema.

## Suggested work split

| Where | Work |
|---|---|
| Cloud or any machine | Teacher data-gen script (needs your `ANTHROPIC_API_KEY` on your side), dataset builder with the grouped split, Python eval scorer (card N6a), golden set |
| Mac | `needle finetune` and `needle build`, the eval run, on-device integration test (waits for M8) |

Tasklog mapping: N6 (eval harness, with N6a runnable now) and N7 (Learning A: JSONL export, dataset build, finetune and build commands, eval gate, manifest update). N7 depends on N5 and N6.

## Open questions (unanswered)

- Which tool schema to target first.
- Teacher setup: API-key script, templated generator, or hand-written seed set.
- Local `needle finetune` (no confidence head) or `needle platform finetune` (keeps it).
- Whether L1 (Qwen/llama.cpp track) is kept separately or folded into N6/N7.
