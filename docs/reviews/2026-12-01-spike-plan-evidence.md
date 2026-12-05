# Evidence file: Needle 3 vs Qwen3-1.7B spike plan (2026-12-01)

Collected by a Haiku evidence seat for the Opus plan review. No opinions, no recommendations. Quotes are verbatim; `file:line` points into the worktree at `/Users/rubenk/projects/sandbox/workspaces/on-device-agent-spike` unless stated otherwise.

**Gaps found while collecting (read first):**
- `PRODUCT.md` (named in the mission pointer) does not exist in this worktree or in `/Users/rubenk/projects/sandbox/workspaces/on-device-agent-spike/`. A `find` for it in the worktree and in `/Users/rubenk/projects/sandbox/workspaces/creators_house` returned nothing. Not verified elsewhere.
- Tasklog has **no row** for `N6a`, `M8` or `S1`. `N6a` appears only inside the N6 row text (`docs/tasklog.md:23`). `M8` is a milestone in the `needle_flutter` guide (`docs/needle_flutter_handoff.md:35`), not a card.
- The Needle `.cact` weights are **not present** locally (dangling symlink, see section 5).

---

## 1. Needle 3 facts (training and eval)

Source: `docs/sessions/needle3-distill-handoff.md` (H) and `docs/needle3_implementation_plan.md` (P). Nothing in either doc was run; H line 3 says: "nothing here has been run".

**Model size and bits (conflict inside P, see section 6 C5):**
- P:12 `| Model | Needle 3 — tool-calling / extraction model, 2-bit `.cact`, ~35 MB full depth (29–121M params), depths 2–20 layers via `needle build --layers N` |`
- P:16 `| Fine-tuning | LoRA, merged at export. ⚠️ **Local builds are 4-bit and drop the confidence head (`confidence: null`)**; platform fine-tunes keep it. The engine **cannot unload weights**, so a new model needs an app restart |`
- H:23 `- **Confidence head:** local builds are 4-bit and report `confidence: null`. Use `needle platform finetune` if you need confidence gating.`
- H:21 `- **Capability ceiling:** Needle 3 is 29-121M parameters. Expect single-turn tool selection and argument extraction, not reasoning or chat.`

**Top-5 tool retrieval and system prompt:**
- H:24 `- **More than 5 tools:** only the top 5 are retrieved per turn.`
- H:25 `- **System prompt:** it takes facts only (date, locale), not instructions. Behavior comes from training, tool names, descriptions, schema constraints and regex `triggers`.`
- P:14 `| Tools | JSON schema `{name, description, parameters}`. With **> 5 tools**, the engine retrieves and renders only the **top 5 per turn** (index persisted via `tool_index_path`) |`
- P:13 `| Output | JSON: `function_calls`, `reasoning`, calibrated `confidence` [0–1]; calls < 0.1 go to `suppressed_calls`; off-topic → empty list |`
- P:88 `- **Fixed registry:** declared at build time; eligible for LoRA training (Phase 6).`
- P:90 (context filter): "Needle has **one toolset per session**, so a context change calls `setTools` (which re-runs `needle_init`). Measure that cost."

**Dataset format and split (P Phase 6 and H):**
- H:29-39 (verbatim core): `{"query": "...", "tools": [...], "answers": [{"name": "...", "arguments": {...}}]}`; "At least 50 paraphrases per fixed tool." (H:37); "About 15% off-topic negatives with `"answers": []`." (H:38); "Split 80/10/10 by paraphrase group so the same wording never appears in two splits." (H:39)
- P:160 `   - Merge the exported corrections with synthetic paraphrases for each fixed tool (target ≥ 50 per tool).`
- P:161 `   - Add **off-topic negatives** with `"answers": []` (~15% of rows).`
- P:163 `   - Split 80/10/10 by paraphrase group so the same wording never appears in both train and test.`

**Commands (exact, identical in H:44-46 and P:166-168):**
```bash
pip install "cactus-needle[train]"
needle finetune data/train.jsonl --epochs 10 --out adapter.safetensors
needle build --lora adapter.safetensors --layers 20 --out needle3-app-vN.cact
```
- H:41 section header "Commands (from Phase 6)"; P:165 `3. **Train and build:**`.
- H:41 onwards is the only place the `needle finetune` line appears with the `data/train.jsonl` path. No Python API call is given for finetune in either doc.

**Gate (Phase 6 and Phase 7):**
- H:16 `- **Eval gate:** a golden set with an 80/10/10 split by paraphrase group. Ship a tuned model only if it beats the current one on action accuracy and off-topic rejection.`
- P:171 `5. **Gate:** run the Phase 7 eval. Ship only if action accuracy and off-topic rejection both improve on the current model.`
- P:170 `4. **Confidence caveat:** locally built models report `confidence: null`. Either gate on memory hits and user confirmation for tuned models, or use `needle platform finetune`, which keeps the confidence head.`
- P:173 `7. **Runtime tools are never trained.** They stay context-declared, and memory (B) covers them.`

**Phase 7 eval harness (golden set, metrics, runs):**
- P:177-181:
  - "**Golden set** `tool/needle/eval.jsonl`: ≥ 20 queries per action (paraphrases, missing arguments, typos, mixed intents) plus ≥ 50 off-topic queries."
  - "**Metrics:** action accuracy, argument exact-match, off-topic false-positive rate, confidence calibration (reliability buckets), p50/p95 latency, peak RAM."
  - "**Runs:** on the Mac via the Python `needle` package (fast iteration and the gate for Phase 6), and on device via an integration test."

**Acceptance checklist (P:193-198, 204 context):**
- P:196 `- [ ] p95 resolve latency < 300 ms on flagship (tune after spike)`
- P:197 `- [ ] Peak added RAM < 100 MB (M0 measured 128 MB peak in the macOS Python reference; re-baseline on a phone)`
- P:198 `- [ ] Action accuracy ≥ 90% and off-topic false-positive rate ≤ 5% on the golden set (base model)`
- P:199 `- [ ] LoRA model beats base on held-out test before shipping`

**Confidence and thresholds (for context, Phase 4):**
- P:139 `- Starting thresholds: `τ_high = 0.8`, `τ_low = 0.4`, `τ_mem = 0.9` cosine. Tune them with the eval harness (Phase 7).`

**Teacher and split-of-work (H:55-60):**
- H:59 `| Cloud or any machine | Teacher data-gen script (needs your `ANTHROPIC_API_KEY` on your side), dataset builder with the grouped split, Python eval scorer (card N6a), golden set |`
- H:60 `| Mac | `needle finetune` and `needle build`, the eval run, on-device integration test (waits for M8) |`
- H:66-68 (open questions, unanswered): "Teacher setup: API-key script, templated generator, or hand-written seed set." (H:67) and "Local `needle finetune` (no confidence head) or `needle platform finetune` (keeps it)." (H:68)

**Tool schema defaults (H:51-53):** "Default: the six demo actions in the plan (`add_note`, `set_reminder`, `open_screen`, `toggle_theme`, `clear_notes` fixed; `run_shortcut` runtime, so not trained)." P:101 "POC demo actions" table "POC demo actions" lists the same six tools (`run_shortcut` runtime).

**Other limits (H:26-27):** "Model swaps: the engine cannot unload weights, so new weights need an app restart." "Overfitting: small datasets overfit. Use synthetic variety and negatives."

---

## 2. Needle M0 measured numbers and Python API (`docs/needle_m0_results.md`)

Environment recorded in the doc (M0:3-4): `- Python: 3.12.13` / `- cactus-needle: 3.0.6`.

Measured (M0:170-209, Python reference, macOS):
- Tool used: `add_note`; API call (M0:187): `needle.Needle(tools=[add_note]).complete("remember to buy milk")`
- Sample response envelope (M0:190-206): `"type": "call"`, `"success": true`, `"function_calls": [{"name": "add_note", "arguments": {"text": "buy milk"}}]`, `"confidence": 0.1466`, `"prefill_tps": 3312.5`, `"decode_tps": 1706.9`, `"peak_ram_mb": 127.9`
- Embedding (M0:209): `needle.embed("buy milk")` returns vector of length **3072**.
- Sizes (M0:65, 161-166): `needle3.cact: 35335380 (all platforms)`; `engines/android-arm64/needle3.cact | 35,335,380` (same for all listed copies). MD5 (M0:169): `71c31b0bb9dbbcbf64577a128a8d2e4a (all copies identical)`.
- Library sizes (M0:61-63): `android-arm64=1664680, ios-arm64=1137864, ios-sim-arm64=1155504, macos-arm64=1158848`.
- Latency: M0 reports prefill/decode tokens-per-second only (M0:202-203); no p50/p95 latency is recorded.

Native C API (M0:70-118, header; "One process-global, non-thread-safe model."):
- `int needle_init(const char* system_prompt, const char* tools_json, const char* tool_index_path);`
- `int needle_complete(const char* input, int max_new_tokens, char* out, int out_capacity);`
- `int needle_embed(const char* input, float* out, int out_capacity);`
- `void needle_reset(void);` / `int needle_load(const unsigned char* cact, unsigned long long n);`
- M0:70-72 comment: "needle_init returns the tokenized static-prefix length on success. It can fail when the system prompt plus statically-declared tools do not fit the model's context window."

Errors recorded (M0:211-215): "needle --version: Command exits with `error: unrecognized arguments: --version`"; "HuggingFace telemetry: Unauthenticated-download warnings when loading weights (non-fatal, telemetry disabled via NEEDLE_TELEMETRY=0)".

Not in M0: any `needle finetune` / `needle build` run, any accuracy number, any Mac eval run. No p95 latency. Doc does not say how the python package was installed.

---

## 3. Qwen / llama.cpp / nobodywho facts

### 3a. L1 handoff (`docs/sessions/L1-qwen-llamacpp-handoff.md`)
- L1:3 "Audience: a local Claude Code session (or you) on a machine with the Flutter SDK and, for training, a GPU. The cloud session that prepared this had **no Flutter SDK and no GPU**, so no code was written or compiled for L1. Only planning and docs exist."
- L1:14-21 table: `| Primary | Qwen3-1.7B, Q4 (~1.2 GB) | Apache 2.0. Fits 6-8 GB phones. |`; `| Low tier | Qwen3-0.6B | Same family, same pipeline. |`; `| If staying on flutter_gemma | Gemma 3 1B or FunctionGemma 270M | Check license before commercial use. |`
- L1:28 `1. **Runtime:** llama.cpp (GGUF) with runtime LoRA swap and GBNF/JSON grammar-constrained decoding. Check whether `nobodywho` exposes both. If not, go through FFI.`
- L1:30 `3. **Training:** QLoRA SFT on a single GPU, one adapter per app (~10-50 MB), base frozen and shared.`
- L1:31 `4. **Shipping:** quantize to Q4_K_M, bundle the base once, ship adapters per app.`
- L1:32 `5. **Eval:** a per-app set measuring tool-name accuracy, argument accuracy and refusal when no tool applies. Run before and after every tuning round.`
- L1:34-40 open questions include "Scope for the next session" and "Whether L1 is kept as a separate track now that Needle 3 distillation has its own handoff".
- L1:44 "Done when": "Data-gen script, QLoRA config, Dart `LlmService` wrapping llama.cpp with LoRA swap and grammar decoding, per-app eval set, fake-backed tests in `test/helpers/`, `flutter analyze` clean, pushed to a feature branch."

No measured numbers for Qwen, MLX, or llama.cpp exist in L1. No Qwen install or run is recorded.

### 3b. nobodywho spike (`docs/sessions/nobodywho-spike.md`)
- Evidence level (line 5): "the answers below come from the nobodywho 5.1.0 package source and changelog, the Flutter docs source ... and fake-backed unit tests. Nothing ran on a device or emulator, and Hugging Face was unreachable from the build container."
- Default model (line 26): `huggingface:unsloth/gemma-3n-E2B-it-GGUF/gemma-3n-E2B-it-Q4_K_M.gguf`. **Unverified.** This is Gemma 3n, not Qwen.
- Device requirements (line 36): "Android Snapdragon 855 / Adreno 640 / 6 GB RAM or better, iPhone 11 or newer with 4 GB, free RAM of at least about 2x the model file. ... **The x86_64 emulator needs `minSdk` 31 or higher; this app's `minSdk` is 24, so use a physical arm64 device or an arm64 emulator.**"
- Licence (line 38): "EUPL-1.2: free for commercial use, no API key, but it is a copyleft licence. Get a legal read before distributing a build that includes it."
- Context size (line 39): "`Chat.fromPath(contextSize:)` defaults to 4096."
- Limitations (lines 53-55): "No streaming metadata beyond chunks ... nobodywho does not report token counts per reply"; "`isModelInstalled()` matches on file name only, not size or checksum"; "Download size for the Gemma 3n E2B Q4_K_M file is unchecked."
- macOS smoke test (2026-10-15, lines 57-76): Apple Silicon, Metal, debug build, default model. Stop mid-stream: "Pass: halted in about 1 s"; line 74: "Speed (debug, Metal): ttft 113 to 162 ms, 43.6 to 44.4 chunks/s over 7 logged generations (one at 598 ms, a cold first run). Peak RAM was not measured."
- Gemma backend on macOS blocked (line 72): `dlopen(LiteRtLm.framework/LiteRtLm)`: `libGemmaModelConstraintProvider.dylib` not loaded.
- Device comparison table (lines 78-92): every cell is `TODO`, including Peak RAM (line 88).
- Recommendation (line 94): "Keep flutter_gemma as the default. Fill in the table above and decide on data."
- Grep check: `nobodywho-spike.md` contains no mention of `grammar`, `GBNF`, `LoRA`, or `Qwen`. Grammar-constrained decoding and LoRA swap (L1:28) are not addressed by this doc.

### 3c. Local llama.cpp binary
- `which llama-cli` returned `/opt/homebrew/bin/llama-cli` (section 5). No doc records a run of it.

---

## 4. creators_house rose-chart data (`/Users/rubenk/projects/sandbox/workspaces/creators_house/docs/spec.md`)

Note: the spec's own path is `workspaces/creators_house/docs/spec.md` (the spec header at spec.md:1 reads `# Spec — Creator's House · Revenue Dashboard (Home)`).

**Data model (spec.md:30-75):**
- spec.md:36 `"creator_id": "rubrooh",` / :37 `"currency": "USD",` / :38 `"period": { "start": "2026-01-01", "end": "2026-12-31" },`
- Categories (spec.md:39-44, ids): `stream` (label Stream), `network`, `products`, `others`, each with `color_token` `category.<id>`.
- Streams array starts at spec.md:45; **10 streams** (spec.md:46-55) with ids in order: `streaming`, `youtube`, `direct_sales`, `live`, `commissions`, `collaborations`, `licensing`, `merch`, `fan_support`, `brands`.
- Example stream line (spec.md:46): `{ "id": "streaming", "label": "Streaming", "sublabel": "Spotify/Apple Music/etc.", "category_id": "stream", "icon": "streaming", "gross_minor": 842000 }`
- gross_minor values: streaming 842000; youtube 421000; direct_sales 298000; live 234000; commissions 186000; collaborations 152000; licensing 120000; merch 98000; fan_support 76000; brands 54000 (spec.md:46-55).

**Rules (spec.md:58-64):**
- spec.md:61 `- Money is stored as an **integer in minor units** (`gross_minor`), never as a float.`
- spec.md:62 `- `percent` is **not stored**. The client computes it as `gross / total`. The source design's printed percentages add up to only 83% and must not be copied.`
- spec.md:63 `icon` is a semantic key mapped through a registry, never a file path.
- spec.md:64 `- An unknown `category_id` falls back to `others`. An unknown `icon` falls back to a generic note icon.`

**Category mapping (spec.md:66-73, verbatim table):**

| Category | Streams |
|---|---|
| Stream | Streaming, YouTube |
| Network | Live, Collaborations, Licensing/Sync, Fan Support |
| Products | Direct Sales, Merch |
| Others | Commissions, Brand Partnerships |

**Routes and tap:**
- spec.md:24 `- **AC-5**: A tap highlights the wedge, then navigates to `/streams/:streamId`.`
- spec.md:178 `| Wedge | Tap release | Hold the highlight for 120 ms, then `push('/streams/:id')` |`
- spec.md:179 Long-press: tooltip, "No navigation."
- spec.md:236 (section 10 keyboard) Enter/Space opens a wedge.

**Refresh behaviour:**
- spec.md:183 `| Screen | Pull-to-refresh (mobile) | Fires `DashboardRefreshed`; the chart stays visible while it reloads |`
- spec.md:191 `- **Error**: commons' `ErrorView` saying "Couldn't load your revenue", with a **Retry** button that fires `DashboardRequested`.`
- spec.md:222 `| Chart | Data refresh | Radii tween to the new values; no re-stagger | 400 ms | `easeInOut` |`
- spec.md:189 `- **Loading**: A skeleton of 8 equal-radius grey wedges at `0.6R` with a shimmer, plus the real header. There is no spinner.`
- spec.md:190 `- **Empty** (no streams, or every amount is 0): the centre disc plus the message "No revenue yet". Show no legend.`

**Percent rule:** spec.md:22 `AC-3 ... a percentage **computed from the data**`; spec.md:62 (above); spec.md:183-ish none; spec.md:232 `{percent} percent of total`.

**Other spec rules relevant to the chart data:**
- spec.md:195 `- **Many streams**: the chart shows at most 12 wedges. The smallest streams past 11 merge into one Others wedge labelled "+N more", which is not tappable.`
- spec.md:196 `- **Single stream**: a full ring at `maxR`, labelled 100%.`
- spec.md:198 `- **Amounts**: currency is formatted with `intl` from the `currency` field. Show no decimals when the amount is at least 1,000, and compact notation ($12.4K) at 100,000 and above.`
- spec.md:192 Partial data: a 0-amount stream is drawn at `minR`; a negative amount is treated as 0.

**Plan D2 enum check:** plan decision 1-2 says `open_stream(stream_id: enum of the 10 spec ids)` and `highlight_category(category: stream|network|products|others)`. Both match spec.md:39-55 ids. No other spec file was opened.

---

## 5. Cards (`docs/tasklog.md`, verbatim rows)

- `docs/tasklog.md:22` (N5):
  `| N5 | on-device-agent | 60 | N4 | Learning B: sqflite correction memory, embedding/alias lookup, single-tool arg extraction on hit, clear-memory setting (Phase 5). | 🟡 Backlog | bld | Engine: flash. Embeddings are 3072 floats (M0). |`
- `docs/tasklog.md:23` (N6):
  `| N6 | on-device-agent | 45 | | Eval harness: golden set + Python eval script on Mac + on-device integration test (Phase 7). | 🟡 Backlog | bld | Split: N6a (golden set + Python scorer) is hunter work now; the on-device integration test waits for M8. |`
- `docs/tasklog.md:24` (N7):
  `| N7 | on-device-agent | 60 | N5, N6 | Learning A: JSONL export, dataset build script, LoRA finetune/build commands, eval gate, manifest-based model update (Phase 6). | 🟡 Backlog | bld | Engine: hunter for the dataset-build script; owner runs training. |`
- `docs/tasklog.md:27` (L1):
  `| L1 | flutter_gemma_poc | 120 | | Next week: lightweight tool-calling model pipeline. Shared base (Qwen3-1.7B primary, Qwen3-0.6B low tier; Gemma 3 1B / FunctionGemma 270M if staying on flutter_gemma) + per-app LoRA adapters. (1) synthetic tool-call data-gen script distilling from a larger teacher using the app's tool schema, incl. negative/malformed cases, (2) QLoRA SFT training config (single GPU, one adapter per app), (3) Dart `LlmService` impl wrapping llama.cpp (GGUF, Q4_K_M) with runtime LoRA swap + GBNF/JSON grammar-constrained decoding, (4) per-app eval set: tool-name accuracy, arg accuracy, no-tool refusal. Fake-backed tests in `test/helpers/`. `flutter analyze` clean. Commit + push to feature branch. | 🟡 Backlog | bld | Queued for week of 2026-12-07; set to ✅ Approved to release to the executor. Learning links: docs/learning-links.md. |`
- **N6a:** no row. Only mention: `docs/tasklog.md:23`.
- **M8:** no row. Milestone reference only: `docs/needle_flutter_handoff.md:35` (`| M8 Adopt | `on-device-agent` uses it through the `ActionModel` interface |`), `docs/needle_flutter_contribution_guide.md:283`.
- **S1:** no row (plan decision 7 says a "New tasklog card S1" will be created).

---

## 6. Local environment (run 2026-12-01)

Commands and output, verbatim:

1. `ls ~/.cache/huggingface/hub/models--Cactus-Compute--needle3/snapshots/*/` (via rtk ls, glob expanded):
   ```
   27c0a9a5b3ca835e0b7dbeaccf555df03dac493d/
   ```
   `ls -la` of that snapshot:
   ```
   755  android-arm64/
   755  ios-arm64/
   755  ios-sim-arm64/
   755  macos-arm64/
   755  python/
   755  config.json -> ../../blobs/42053bb5dbe28ddefa266d90d66babbf40091968  52B
   755  needle3.cact -> ../../blobs/c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38  76B
   ```
   Symlink `blobs/c9d915…` points to `../../blobs/71/7113b8ae547d87f8fe2a630dfd054beaa0a23017b6117f051ef0895ab97b9e86`. `ls -la .../blobs/71/` returned `ls: ...blobs/71/: No such file or directory` (exit 1). **The weights are not present locally; the `needle3.cact` link is dangling.** `python/` contains `cactus_needle-3.0.2-py3-none-macosx_11_0_arm64.whl -> ../../../blobs/aa6e730f…  79B` (also a symlink, not resolved).

2. `du -sh ~/.cache/huggingface/hub/models--Cactus-Compute--needle3`:
   ```
   12K	/Users/rubenk/.cache/huggingface/hub/models--Cactus-Compute--needle3
   ```

3. `df -h ~` (run via `rtk df -h ~`; first attempt was blocked by the auto-mode classifier and re-run once):
   ```
   Filesystem      Size    Used   Avail Capacity iused ifree %iused  Mounted on
   /dev/disk3s5   460Gi   398Gi   9.3Gi    98%    3.8M   97M    4%   /System/Vol...
   ```

4. `sysctl -n machdep.cpu.brand_string hw.memsize`:
   ```
   Apple M4
   17179869184
   ```
   (17179869184 bytes = 16 GiB.)

5. `which llama-cli`: `/opt/homebrew/bin/llama-cli`

6. `python3 --version`: `Python 3.10.17`

Note: `ls` raw was not used for the first listing; `rtk ls` was used for the snapshot directory listing. The `du` and `sysctl` and `which` and `python3` commands ran raw (no rtk proxy).

---

## 7. Contradictions and constraints on the plan

Plan decision numbers refer to `docs/sessions/2026-12-01-model-spike-decisions.md` (line numbers in brackets).

**C1. Disk (Decision 4, lines 24-26).** Plan: "was 4.2 GB free (99%) ... Now 20 GB free." Measured now (section 6, item 3): `9.3Gi` available, `98%` capacity. Quote for the review: `Avail 9.3Gi`, `Capacity 98%`.

**C2. Golden set size (Decision 8 line 42 vs Decision 3 lines 19-22 vs Phase 7 P:179).** Decision 8: "golden set (~60 rows) = Sonnet seat". Phase 7 P:179: "≥ 20 queries per action ... plus ≥ 50 off-topic queries." With 4 tools (Decision 2) that is ≥ 80 action rows + ≥ 50 off-topic = ≥ 130 rows. Decision 8 also omits the "missing arguments, typos, mixed intents" categories that P:179 lists.

**C3. Off-topic gate, three different wordings.**
- Decision 6 lines 33-35: "Exact call accuracy decides; tuned models within 5 pp -> smaller/faster wins; >=90% off-topic rejection required to count".
- P:198: "off-topic false-positive rate ≤ 5%" (equivalent to ≥ 95% rejection).
- H:16 and P:171: ship only if "action accuracy and off-topic rejection **both** improve on the current model" (gate is both-must-improve, not exact-call-decides).
Decision 6 also removes the "both must improve" test that H:16/P:171 state.

**C4. Gate metric set (Decision 6 lines 31-35 vs P:180).** P:180 lists "argument exact-match" and "confidence calibration (reliability buckets)". Decision 6 lists "exact call accuracy %", "tool-name accuracy %", "off-topic rejection %", "false rejection %", latency, disk, peak RAM, and Qwen Q&A. No separate argument exact-match metric appears; confidence calibration is absent (consistent with Decision 5, since local builds give `confidence: null`, H:23).

**C5. Needle quantisation (Decision 4-5, and P internal).** P:12 says "2-bit `.cact`"; P:16 and H:23 say local builds are "4-bit". The plan (Decision 5 line 28-29) does not state the bit width. Disk MB (Decision 6) depends on which build is measured. M0:161-166 records `35,335,380` bytes for the shipped `.cact`; the local copy is absent (section 6).

**C6. Teacher source changed from handoff (Decision 3 lines 19-22 vs H:59, H:67).** H:59 names "needs your `ANTHROPIC_API_KEY` on your side" and H:67 leaves "Teacher setup" open. Decision 3 chooses "in-session Claude (Haiku subagents write JSONL; no API key)". This overrides the handoff's suggested split (H:55-60) and is not in P.

**C7. Latency target vs measurement (Decision 6 "latency ms (median/p95, M4)" vs P:196).** P:196 is "p95 resolve latency < 300 ms on flagship". Decision 6 measures on an M4 Mac. Phase 7 P:181 requires an on-device test; Decision 6 and the plan build order (Decision 8 "Plan" items 1-8) do not include an on-device run. Not verified whether the owner intends Mac numbers to stand in for the flagship target.

**C8. Peak RAM target (P:197).** "Peak added RAM < 100 MB (M0 measured 128 MB peak in the macOS Python reference; re-baseline on a phone)." M0:205 records `"peak_ram_mb": 127.9`. Decision 6 measures peak RAM on the Mac (M4, 16 GB, Decision 4 line 26).

**C9. Python and package versions.** M0:3-4 records Python `3.12.13` and `cactus-needle: 3.0.6`. The HF snapshot holds `cactus_needle-3.0.2` (section 6). Local `python3` is `3.10.17`. Decision 7 says "own uv venv" but does not name a Python version. Not verified which `cactus-needle` version the venv will install.

**C10. Tasklog cards referenced but missing (Decision 7 line 40-41; N6 row).** Decision 7: "New tasklog card S1 links L1, N6a, N7". No `S1` row exists in `docs/tasklog.md`; no `N6a` row exists (only inside N6 text, `docs/tasklog.md:23`). The N6 row says the on-device test "waits for M8", and M8 is a `needle_flutter` milestone, not a card (`docs/needle_flutter_handoff.md:35`).

**C11. Qwen runtime scope (Decision 0 and 4 vs L1:28, 30, 44).** L1 specifies llama.cpp GGUF with runtime LoRA swap and GBNF/JSON grammar decoding, QLoRA "on a single GPU" (L1:30), and a Dart `LlmService` (L1:44). Decision 4 trains Qwen with MLX QLoRA on the M4 Mac, defers GGUF conversion until after the spike, and does not cover LoRA swap or grammar decoding. Decision 0 says "mature Mac LoRA path (mlx_lm.lora -> GGUF)" with no doc backing in this repo.

**C12. Qwen low tier (L1:21, tasklog L1 row).** L1 and the L1 card list Qwen3-0.6B as the low tier. Decisions 0-8 do not mention it. Not a conflict if the spike excludes it; flagged as an unstated scope cut.

**C13. Gate rule vs Phase 6 "ship" (P:171-172 and H:16).** Ship gate and rollback: P:172 requires keeping the previous model; Decision 6 does not mention rollback. Not a conflict; out of scope for the spike.

**C14. Tool count vs Needle top-5 retrieval (H:24, P:14).** Decision 2 fixes 4 tools. Top-5 retrieval applies only above 5 tools (P:14). The constraint therefore does not bind in the spike. Stated here so the reviewer can confirm.

**C15. Needle is actions-only (Decision 1 vs H:21).** H:21: "Expect single-turn tool selection and argument extraction, not reasoning or chat." Consistent with Decision 1; Qwen-only Q&A (Decision 3, "~200 Qwen-only Q&A rows") has no Needle counterpart by design.

**C16. Tool-name and enum consistency (Decision 2 vs spec).** `open_stream` enum (10 ids) matches spec.md:46-55. `highlight_category` enum (`stream|network|products|others`) matches spec.md:39-44 ids. Decision 2 refers to "not in app yet" for `highlight_category`; spec has no such action (spec.md:172-186 section 6 interactions list tap, long-press, hover, focus only). Not verified against any other doc.

**C17. Decision 2 also lists `refresh_dashboard()` and `open_dashboard()`.** Spec refers to events `DashboardRefreshed` (spec.md:183) and `DashboardRequested` (spec.md:191) and a route `/streams/:streamId` (spec.md:24). No spec line defines `open_dashboard`. Not a conflict, but the enum/tool name is not in the spec.

**C18. Mission file.** `PRODUCT.md` not found (see top). The mission pointer in the task asks for it. Not verified whether a `PRODUCT.md` exists in another checkout.

**C19. Plan build order step 3 vs Rule 2 (cursor junior).** Not a doc conflict; the scripts/juniors are per-plan. Omitted: no doc for cursor or MLX tooling.

---

## 8. Not found (one line)

Searched: Needle handoff, Needle plan, M0, L1, nobodywho spike, tasklog, creators_house spec, plan file, `find` for PRODUCT.md, HF snapshot and blobs. Not found: PRODUCT.md, N6a row, S1 row, M8 row, any MLX or Qwen measurement, any llama.cpp run output, any Needle finetune or build output, the local `.cact` weights.
