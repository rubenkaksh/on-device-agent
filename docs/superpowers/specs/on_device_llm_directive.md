# Agent Directive: Complete On-Device LLM Lifecycle & Resilience Engineering

## Task Objective
Implement end-to-end architecture guardrails for on-device Gemma inference in Flutter. This directive addresses token loop recursion, stream cancellation, device backend selection (mobile vs. emulator), and multi-turn context degradation.

---

## Part 1: Token Loop Prevention & Stream Cancellation Mechanics

### Problem Diagnosis
LiteRT-LM can output `<end_of_turn>` or `<eos>` control sequence strings as raw text chunks rather than terminating natively, triggering auto-regressive continuation loops. Additionally, cancelling active generation via `stopGeneration()` without cleaning up local context can pollute history with empty or truncated entries.

### Required Agent Actions

1. **Stop-Token Interception & Stream Truncation:**
   - Intercept raw string chunks coming out of generation or session streams.
   - Immediately cancel consumption and close UI stream listeners upon matching control tokens (`<end_of_turn>`, `<eos>`, `<start_of_turn>`).
   - Strip trailing control sequences or `Response:` header tags from accumulated output buffers.

2. **Active Stream Lifecycle & Cancellation Handling:**
   - Maintain an active reference to stream subscriptions and an active generation state flag.
   - On manual user interrupt, cancel the active stream subscription and trigger the native engine stop/cancel command.
   - **Critical Guardrail:** If generation is cancelled before accumulating valid text, **do not** write an empty assistant turn into message history. Suppress empty entries to avoid corrupting prompt parsing on subsequent turns.

---

## Part 2: Hardware Backend Routing & Emulator Handling

### Engine Execution Flow

1. **Primary Request:** NPU (Qualcomm HTKP / QNN / Intel LunarLake)
   - *Failure condition:* Lacks `.litertlm` format or device driver support.
2. **Fallback Target:** GPU (Metal / Vulkan / OpenCL / DirectX)
   - *Failure condition:* Out of VRAM or graphics context allocation error.
3. **Ultimate Fallback:** CPU (XNNPACK SIMD)

### Backend Matrix & Environment Constraints

- **Physical Flagships (NPU):** Target `NPU` backend. Offers low battery draw and fast Time-To-First-Token. Requires `.litertlm` model bundles.
- **Physical Mid-Range (e.g. Redmi Note 10):** Target `GPU` backend. Operates via Adreno GPU (Vulkan/OpenCL). NPU is unsupported on these SoCs; GPU provides optimal speed.
- **iOS Simulator (Xcode):** Target `CPU` backend. Metal enforces a 256MB single allocation cap in simulator environments; GPU mode causes immediate OOM crashes.
- **Android Emulator (AVD):** Target `CPU` backend. Emulators lack physical OpenCL/NPU pass-through drivers.

### Required Agent Actions

Implement dynamic platform-aware backend resolution logic:
- Check environment runtime (Web, iOS Simulator, Android Emulator, or Physical Device).
- Enforce `CPU` backend for iOS Simulators and Android Emulators.
- Allocate `GPU` backend as default for physical mobile devices.

---

## Part 3: Fixing Empty Responses in Multi-Turn Conversations

### Technical Root Cause
LiteRT-LM context windows have fixed ceilings (e.g., 2048 or 4096 tokens). Unbounded message growth causes the key-value (KV) cache buffer to overflow, causing LiteRT to fail silently and emit empty responses.

### Required Agent Actions

1. **Sliding-Window History Pruning:**
   - Implement history sanitization before submitting chat requests.
   - Retain system instructions/prompts.
   - Trim older conversation turns to keep total payload strictly within window bounds (e.g., retain only the most recent 6–8 turns).

2. **Sequential Turn & Role Validation:**
   - Always assign user roles explicitly to human input entries.
   - Ensure consecutive assistant/model messages are merged or filtered to prevent prompt template parsing failures.
   - Filter out empty or null response payloads before updating history state.

---

## Verification & Acceptance Criteria

- Model generation terminates without token duplication loops.
- Triggering stop generation halts streaming instantly without adding corrupt empty turns to the chat history.
- App resolves to CPU backend in iOS Simulators/Android Emulators to avoid allocation crashes.
- Multi-turn chat sessions remain responsive beyond 10+ exchanges without returning blank outputs.
