# Week W42 (2026-10-12 → 10-18) — design and work breakdown

Mission recap (PRODUCT.md, Learning Mission): understand the prompt → native engine →
stream lifecycle well enough to explain, reproduce and fix multi-turn
failures, and to pick sane values for context size, output length,
temperature, top-k and stop conditions. Work this week serves that goal; it
is a learning POC, not a product.

## 1. Current state (verified 2026-10-12)

- **App**: one screen (`lib/screens/chat_screen.dart`, 565 lines), one
  service (`lib/services/gemma_service.dart`, 252 lines). Model is Gemma 3n
  E2B `.litertlm` downloaded from Hugging Face at first run. flutter_gemma
  1.7.0, flutter_gemma_litertlm 1.6.1, flutter_gemma_mediapipe 1.0.5.
- **Baseline**: `flutter analyze` → `No issues found!`; `flutter test` →
  `All tests passed!` (2 tests: the second-prompt lifecycle regression test
  with `test/helpers/lifecycle_inference_session.dart`, and a smoke widget
  test).
- **Done cards** (old `docs/tasklog.md` board): D1 stop-token guardrails and
  cancellation, D2 copyable replies, D3 trim trailing whitespace. The
  second-prompt `PredictDone() AddQueryChunk` race is fixed by draining the
  native stream after a stop and awaiting `_generationFuture`
  (learning records 0001 and 0002).
- **Git**: on `fix/sequential-gemma-generation` (pushed), draft PR to
  `feature/d1-stop-token-guardrails` was never opened (PAT lacked
  `createPullRequest`). **9 uncommitted platform files** (android gradle
  files, ios Podfile, pbxproj, schemes, `analysis_options.yaml`) sit in the
  working tree. Nothing has merged to `main`.
- **Queue**: no `config/queue/on-device-agent.yaml` existed before this doc;
  AGENTS.md still points the executor at `docs/tasklog.md`.

### Defects and gaps found while reading the code

1. `gemma_service.dart` uses force-unwraps (`_model!`, `_chat!`) in
   `loadChat`, `sendMessage`, `clearChat` and `dispose`, against the
   workspace hard rule. `flutter analyze` does not catch it.
2. `sendMessage()` (non-streaming) is unused and **bypasses the
   `_isGenerating` guard** — calling it while a stream drains reproduces the
   exact `PredictDone` race the D1 fix closed.
3. `clearChat()` does not wait for an in-flight generation. The UI disables
   the button while generating, but the service itself is unsafe.
4. Context budget: `loadChat(maxTokens: 1024)` with the package default
   `tokenBuffer = 256` means `InferenceChat` trims history and **closes and
   recreates the native session** once history passes 768 tokens
   (`flutter_gemma-1.7.0/lib/core/chat.dart:718` and `:938`). No
   `maxOutputTokens` is set, so one long answer can blow the 1024 window on
   its own. That makes it a likely source of the next "mysterious" multi-turn
   failure, and the mission's open question (record 0001's "next stretch").
5. Stop-token interception checks each chunk on its own. A stop tag split
   across two chunks (`<end_of` + `_turn>`) leaks through. The package's own
   `StopTokenFilter` covers the litertlm path, so this is a safety-net gap,
   not a live bug.
6. Lifecycle state is two booleans (`_isGenerating`, `_stopRequested`) that
   the UI cannot see; the "draining after stop" phase is invisible, which
   is the very divergence record 0002 says to surface.
7. `HF_TOKEN` is shipped inside the app: `.env` is a Flutter **asset**
   (`pubspec.yaml`), so any APK/IPA built from this tree contains the token
   in plain text.
8. Docs drift: AGENTS.md says "Gemma 2B / MediaPipe"; the service doc
   comment says "Gemma 2B" and `.litertltm` (typo); README is the Flutter
   template.

## 2. Open architecture decisions

### D1. Context and output budget (recommend: explicit config object)

- **Options**: (a) keep `maxTokens: 1024`, defaults elsewhere; (b) a single
  `GenerationConfig` value object with `maxTokens 4096`,
  `maxOutputTokens 512`, `tokenBuffer 768`, `temperature 0.2`, `topK 40`,
  `randomSeed 1`, validated at construction
  (`tokenBuffer >= maxOutputTokens`, `maxTokens > tokenBuffer`).
- **Recommendation: (b)**, with values confirmed by work item C first.
- **Trade-offs**: 4096 context costs KV-cache memory (roughly 4x the
  1024 setting); on a 6 GB Android phone with GPU backend E2B should fit,
  on 4 GB devices it may OOM at load. Mitigation: catch load failure and
  retry once at 2048 on CPU, log which config won.
- **Robustness**: capping output means the session-recreate path triggers
  predictably between turns instead of mid-answer; the invariant
  `tokenBuffer >= maxOutputTokens` guarantees a full answer always fits
  after a trim.

### D2. Lifecycle model (recommend: explicit phase enum, service-owned)

- **Options**: (a) keep booleans; (b) `enum GenerationPhase { idle,
  streaming, draining }` owned by `GemmaService`, exposed as a
  `ValueListenable<GenerationPhase>`; (c) a full state-machine package.
- **Recommendation: (b)**. Small, testable, no new dependency, and it makes
  "Dart stream finished but native still unwinding" a named, visible state
  (feeds the debug overlay that record 0002 asks for).
- **Risk**: two sources of truth during migration (screen's own
  `_isGenerating` plus the service's). The change must delete the screen
  copy in the same diff; that is why it is one cursor run, not split hunter
  runs. Needs a Sonnet review seat (concurrency).

### D3. Hugging Face token handling (needs your call — no card queued)

- **Options**: (a) keep `.env` as an asset, accept the token is in every
  build, never share a build; (b) drop the token from the app: download the
  model on the desktop and install it with `fromFile`/`adb push`, keep a
  network path only for ungated URLs; (c) a token-holding proxy.
- **Recommendation: (a) for this week, (b) before any build leaves your
  own phone.** (c) is overkill for a POC.
- **Risk if ignored**: a leaked read token grants access to every gated
  model your HF account accepted. Rotate the token if an APK was ever shared.

### D4. Stop-token safety net (recommend: keep, make it chunk-safe)

- **Options**: (a) delete the Dart filter and trust the package's
  `StopTokenFilter`; (b) keep it and add a hold-back buffer so a partial tag
  at a chunk end is withheld until the next chunk resolves it.
- **Recommendation: (b)**. The mediapipe `.task` path and future engines do
  not all filter natively (record 0002). Hold-back cost is at most 14
  characters of display latency.

## 3. Prioritised work items

Review units (Rule 2/3): **U1** = A, B, I (mechanical, rung 1–2 controller
checks, then one batched Sonnet review-and-rate); **U2** = D, F (mutation
tests, batched Sonnet review-and-rate); **U3** = E, G, H (E needs a real
Sonnet review seat for concurrency; G and H ride in the same seat).

| # | Item | Engine | Est (min) | Depends on | Review |
|---|---|---|---|---|---|
| A (T165) | Harden `GemmaService`: remove `!` force-unwraps, delete unused `sendMessage()`, make `clearChat()` await `stopGeneration()` first | hunter (1 file) | 25 | — | U1; controller command |
| B (T166) | Test: `clearChat()` during a generation waits for the native drain | hunter (1 file) | 20 | A | U1; controller mutation test |
| C (T167) | Investigate context exhaustion vs lifecycle race: test with a token-counting fake proving when `InferenceChat` trims and recreates the session, and that a recreate after a stop does not reintroduce the `PredictDone` race; write learning record 0003 | Sonnet (unknown behaviour, judgment on values) | 60 | — | none; controller runs the tests |
| D (T168) | `GenerationConfig` value object with validated defaults, wired into `loadChat`, with tests | cursor (3 files) | 45 | A, C | U2; controller mutation test |
| E (T169) | Replace `_isGenerating`/`_stopRequested` with `GenerationPhase` + `ValueListenable`; ChatScreen reads it and drops its own flag | cursor (3 files) | 60 | A | U3; **Sonnet review seat** (concurrency) |
| F (T170) | Chunk-safe stop-token filter: pure `StopTokenFilter` class with hold-back, used by the service, unit-tested on split tags | cursor (3 files) | 45 | A | U2; controller mutation test |
| G (T171) | Widget test: Send becomes Stop while streaming, input disabled while draining, back to Send at idle (fake service) | hunter (2 runs: fake, then test) | 40 | E | U3 |
| H (T172) | Debug-only lifecycle overlay chip (idle / streaming / draining) | hunter (2 runs: widget, then 1-line wiring) | 30 | E | U3 |
| I (T173) | Docs drift: AGENTS.md (Gemma 3n E2B, LiteRT-LM, queue file location), service doc comment, README | hunter (3 runs, 1 file each) | 20 | — | U1; controller grep |

Cards are DRAFT in `config/queue/on-device-agent.yaml` (T165–T173); none approved.
Total ≈ 345 min of engine time. About 78% of items land on juniors.

### User actions (not cards — need a human or a device)

1. Decide what happens to the 9 uncommitted platform files on
   `fix/sequential-gemma-generation` (commit as a toolchain bump or discard)
   **before approving any card**; the executor must branch from a clean tree.
2. Open/merge the PR `fix/sequential-gemma-generation` →
   `feature/d1-stop-token-guardrails`, then decide whether that lands on
   `main`. New cards should branch from whatever you merge.
3. Decide D3 (token handling).
4. After C and D land: on a real phone, run 6+ turns with a long-answer
   prompt and a mid-stream Stop, and keep the log. That trace is the
   evidence for the next lesson; no executor can produce it.
