# L1 handoff: general lightweight tool-calling model (Qwen + llama.cpp track)

Audience: a local Claude Code session (or you) on a machine with the Flutter SDK and, for training, a GPU. The cloud session that prepared this had **no Flutter SDK and no GPU**, so no code was written or compiled for L1. Only planning and docs exist.

Follow `AGENTS.md` and `loop-constraints.md`: no `!` and no `as T`, `flutter analyze` clean before done, new feature branch, draft PR, max 3 fix attempts per item.

## State

- Card **L1** in `docs/tasklog.md` is 🟡 Backlog. Set it to ✅ Approved to release it to the executor.
- Learning material: `docs/learning-links.md` (36 links into `rohitg00/ai-engineering-from-scratch`, in a suggested order).
- Branch with these docs: `claude/laughing-einstein-aw7hip`.
- Related existing work: D4 added an `LlmService` interface with `GemmaService` and `NobodyWhoService` (llama.cpp/GGUF via `nobodywho`). M1 added `AgentModel`, `AgentTool`s and a reminder agent. See `docs/sessions/nobodywho-spike.md` and `docs/sessions/m1-voice-agent.md`.

## Decision (from the model discussion)

One shared base model plus one small LoRA adapter per app.

| Tier | Model | Notes |
|---|---|---|
| Primary | Qwen3-1.7B, Q4 (~1.2 GB) | Apache 2.0. Fits 6-8 GB phones. |
| Low tier | Qwen3-0.6B | Same family, same pipeline. |
| If staying on flutter_gemma | Gemma 3 1B or FunctionGemma 270M | Check license before commercial use. |

Priority for licensing: personal/POC first, then single-GPU commercial, then cloud GPUs.

## Plan

1. **Runtime:** llama.cpp (GGUF) with runtime LoRA swap and GBNF/JSON grammar-constrained decoding. Check whether `nobodywho` exposes both. If not, go through FFI.
2. **Data (distillation):** a larger teacher model generates synthetic tool-call examples from each app's tool schema, with negative and malformed-input cases.
3. **Training:** QLoRA SFT on a single GPU, one adapter per app (~10-50 MB), base frozen and shared.
4. **Shipping:** quantize to Q4_K_M, bundle the base once, ship adapters per app.
5. **Eval:** a per-app set measuring tool-name accuracy, argument accuracy and refusal when no tool applies. Run before and after every tuning round.

## Open questions (unanswered)

- Scope for the next session: Python parts only, Dart `LlmService` only, or both.
- First tool schema: M1 reminder tools (default), Needle demo actions, or a generic placeholder.
- Teacher: script calling the Anthropic API (you supply the key), a templated generator, or a hand-written seed set.
- Base model: Qwen3-1.7B (default), FunctionGemma 270M, or config-driven.
- Whether L1 is kept as a separate track now that Needle 3 distillation has its own handoff (`docs/sessions/needle3-distill-handoff.md`).

## Done when (from the card)

Data-gen script, QLoRA config, Dart `LlmService` wrapping llama.cpp with LoRA swap and grammar decoding, per-app eval set, fake-backed tests in `test/helpers/`, `flutter analyze` clean, pushed to a feature branch.
