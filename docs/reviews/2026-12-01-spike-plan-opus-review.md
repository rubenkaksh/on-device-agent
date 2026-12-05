# Opus plan review: Needle 3 vs Qwen3-1.7B spike (2026-12-01)

Inputs: `docs/sessions/2026-12-01-model-spike-decisions.md` (D = decision, line), evidence file
`docs/reviews/2026-12-01-spike-plan-evidence.md` (E), main-checkout `PRODUCT.md`. Controller facts
override both: 9.2 GiB free, Needle `.cact` blob dangling, PRODUCT.md main checkout only.

**Verdict: GO WITH FIXES.** Fix 1 and 2 below before data generation starts. Without them the verdict
is not meaningful. The rest are small additions to the scripts. Mission check: no conflict. Claude
writes training data in session; all inference under test runs locally (PRODUCT.md Non-goals: no
cloud inference).

## Findings

1. **Blocker: a ~60-row golden set cannot resolve a 5 pp margin or a 90% off-topic gate.**
   Evidence: D8 l.42 "golden set (~60 rows)"; D2 l.17 "~15% off-topic"; D6 l.34 "within 5 pp", ">=90%";
   E C2 (Phase 7 needs >=20/action + >=50 off-topic). 60 rows is about 51 action rows and 9 off-topic.
   The 95% CI on 90% accuracy over 51 rows is about +/-8 pp, wider than the 5 pp tie band. With 9
   off-topic rows, one miss gives 88.9%, which fails the gate, so the gate tests noise.
   Fix: golden set of about 220 rows. Action rows: open_stream 60 (6 per id), highlight_category 40
   (10 per category), refresh_dashboard 30, open_dashboard 30. Off-topic: 60, of which 20 are near
   misses (chart questions, actions that do not exist such as "export CSV"). Add about 40 Qwen-only Q&A
   rows. Report Wilson 95% CIs and a paired McNemar p on exact-call accuracy for the tuned pair. Owner
   decision A.

2. **Blocker: "one held-out test set" is ambiguous, and the golden set could be tuned against.**
   Evidence: D3 l.21 "80/10/10 split by paraphrase group" (a teacher-written test split of about 47
   rows) vs D3 l.22 / D6 l.31 "one held-out test set" (golden). Fix: the Sonnet golden set is the only
   test set. The teacher 10% "test" split joins val (train/val 80/20 by paraphrase group). Val sets
   Qwen iterations and checks Needle. Each final model touches the golden set once. No prompt or
   hyperparameter change after a golden score. If one is needed, rescore all 4 runs and log it.

3. **Major: leakage and style overlap between teacher and golden rows.** Evidence: D3 l.19-22
   (Haiku train rows, Sonnet golden rows; both are Claude, with similar paraphrase habits). Fix: the
   golden seat never sees the training rows, and the reverse. `gen_validate.py` normalises queries
   (lowercase, strip punctuation), drops exact duplicates across sets and flags pairs with token
   Jaccard >= 0.8 for removal from train. The golden brief requires the P:179 hard categories: typos,
   missing or partial arguments, label-not-id wording ("Spotify", "Licensing/Sync", "Brand
   Partnerships"), and spec category-table wording. Mixed intents are out: every tool is single-call,
   so the golden set expects 0 or 1 call.

4. **Major: prompt and format asymmetry.** Evidence: D1 l.10-11 (Qwen gets chart data in the prompt for
   Q&A); E H:25 (Needle system prompt "takes facts only"); D2. If action rows give Qwen the chart
   fixture (which carries the label-to-id mapping) and Needle gets nothing, Qwen has extra information.
   Fix: action rows give both models the same input: user query plus the identical `tools.json`, with
   the same names, descriptions and enums. The chart fixture goes only into Q&A rows. The scorer
   normalises both outputs to `[{name, arguments}]`. Unparseable output counts as wrong, never excluded.
   Report the parse-failure rate per run. Both models decode greedily with the same max_new_tokens.

5. **Major: Qwen thinking mode must be off identically in training and inference.** Evidence: plan
   step 3 says "thinking disabled" without saying how. Fix: render every Qwen row, train and eval,
   through the Qwen3 chat template with `enable_thinking=False`. That emits the empty
   `<think></think>` block, so training and inference match. Off-topic and Q&A targets are plain text
   with no `<tool_call>`. Rejection for Qwen means no `<tool_call>` block in the output.

6. **Major: latency, RAM and disk comparability across MLX and the Needle runtime.** Evidence: D6 l.33;
   E M0 (Needle self-reports `peak_ram_mb`; no p50/p95 exists); E C7/C8 (targets are phone numbers).
   Fix: one external harness for both models.
   - Latency: wall-clock from input string to parsed call, same process, 5 warm-up queries, then
     every golden action row, median/p95. Run sequentially on an idle Mac with no training and no
     other eval running, on power.
   - RAM: one process per model. Report macOS `/usr/bin/time -l` "peak memory footprint" (it counts
     Metal/unified allocations, which RSS misses) minus the same script with the model load skipped.
     Do not use Needle's self-reported number for the comparison.
   - Disk: the bytes of the artifact that was scored (Qwen 4-bit base plus adapter; the Needle `.cact`
     actually built).
   - Label every number "M4 Mac, not verified: on device". Note that MLX speed does not predict
     llama.cpp/GGUF speed on a phone.

7. **Major: the Needle base and tuned runs differ in quantisation, not only in LoRA.** Evidence: E C5
   (P:12 "2-bit .cact ~35 MB" shipped; P:16/H:23 "local builds are 4-bit"). Base = the shipped 2-bit
   file; tuned = a local 4-bit `--layers 20` build. The base-vs-tuned delta then mixes two effects, and
   disk MB is not like for like. Fix: if `needle build --layers 20` without `--lora` works, also score a
   local 4-bit base, and use it for the uplift delta. Keep the shipped 2-bit base as reference. Record
   the bit width and byte size of every scored artifact. Re-download the weights first, because the
   local blob is dangling.

8. **Major: off-topic gate wording and the accuracy denominator are undefined.** Evidence: E C3 (D6
   ">=90% rejection" vs P:198 "FP <=5%" vs H:16/P:171 "both improve"); D6 l.32 metrics list. Fix:
   - Define exact-call accuracy over action rows only: name and every argument equal after
     normalisation (enum strings exact).
   - Define off-topic rejection over off-topic rows only.
   - Define false rejection as action rows with no call.
   - The D6 90% gate is the spike rule. P:198 (95%) and the both-must-improve rule stay as the later
     ship gate. Write that in one line in D6.
   - Add an argument exact-match column (E C4) given the right tool. It is cheap, and it separates
     tool-name errors from argument errors.

9. **Major: unequal training budgets.** Evidence: D5 l.28 (Needle fixed at `--epochs 10`); Qwen
   iterations not stated; Qwen also gets about 200 Q&A rows. Fix: both models use the same action train
   split, byte for byte. For Qwen, pick iterations by val loss (cap about 5 epochs over actions + Q&A).
   Log epochs, learning rate, LoRA rank and wall-clock training time for both runs in `results/`. The
   extra Q&A rows are the intended Qwen design (D1), so keep them and state them in the verdict.

10. **Major: disk and RAM feasibility on 9.2 GiB free / 16 GB.** Evidence: controller 9.2 GiB (98%);
    D4 l.24-26 ("20 GB" was purgeable space). Rough estimate (unmeasured): mlx-community
    Qwen3-1.7B-4bit about 1 GB, Needle `.cact` about 35 MB plus builds, two venvs about 1-3 GB
    depending on whether `cactus-needle[train]` pulls in torch, plus adapters. That fits, but swap
    growth during QLoRA on a 98%-full disk is a real failure mode. Fix:
    - Download the 4-bit MLX checkpoint directly. Never download bf16 and never `mlx_lm.fuse`; eval with
      `--adapter-path`.
    - Add a pre-step guard in the train/eval wrappers: abort if `df` free < 3 GiB.
    - Run the two trainings sequentially, never in parallel.
    - Qwen QLoRA at batch 4 and sequence length <=1024 should fit in 16 GB. Verify with the first run's
      peak memory footprint.

11. **Minor: Python and package versions are unpinned.** Evidence: E C9 (M0 used Python 3.12.13 +
    cactus-needle 3.0.6; HF cache wheel 3.0.2; system python3 3.10.17). Fix:
    `uv venv --python 3.12`, `cactus-needle[train]==3.0.6` (or the newest release, recorded). Use
    separate venvs for Needle and MLX to avoid dependency clashes. Write `pip freeze` per venv into
    `results/`. Keep `NEEDLE_TELEMETRY=0`.

12. **Minor: label ambiguity between the "stream" category and the "streaming" stream.** Evidence: E §4
    (category `stream` vs stream id `streaming`, category label "Stream"). "Show me streaming" has two
    valid gold labels, which adds noise to exact-call accuracy. Fix: `tools.json` descriptions state the
    rule ("highlight_category only when the user says category/type/group"). The validator rejects
    rows whose gold answer contradicts that rule. The golden brief uses the same rule.

13. **Minor: coverage of open_stream is thin.** Evidence: D3 l.20 ">=50 per tool, 10 streams covered".
    50 rows over 10 ids is 5 per id. Fix: >=100 open_stream train rows (>=8 per id). Haiku splits by
    tool group, so a fourth pass, or the controller, writes cross-tool near-miss negatives that no
    single tool-group seat would produce.

14. **Minor: Q&A scoring needs a spec.** Evidence: D6 l.33 "±1 pp on percentages"; spec.md:61-62
    (minor units; percent computed from the data). Fix: a script computes the expected answers from
    the fixture, never the teacher. The scorer extracts numbers. Percent passes within ±1 pp. Money
    passes within ±0.5% of the computed value in either minor or formatted units. Perturbed fixtures
    appear in the golden Q&A as well.

15. **Minor: Top-5 retrieval does not bind.** Evidence: E C14 (applies only above 5 tools). Confirmed:
    with 4 tools no fix is needed. If a fifth tool is ever added, it still does not bind (>5 only).

## Owner decisions needed

A. **Golden set size: ~60 or ~220 rows (+40 Q&A)?** Recommend 220. It costs one more Sonnet seat (or
   two Sonnet runs split by tool group, with the dedupe check). It is the only way the 5 pp rule means
   anything. This changes D8.

B. **What the tie rule means in practice.** Needle is about 30x smaller on disk, so "within 5 pp,
   smaller/faster wins" means Qwen must beat Needle by more than 5 pp on exact-call accuracy (and pass
   the 90% gate) to win actions. Recommend: confirm. Also decide what happens if neither tuned model
   reaches 90% off-topic rejection. Recommend: no winner, and report which failure dominated.

C. **Mac numbers as phone proxies.** Recommend: accept them for the spike, labelled "not verified: on
   device". The phone p95 <300 ms / <100 MB targets (P:196-197) stay open for M8.

D. **Needle base reference.** Recommend scoring both the shipped 2-bit base and a local 4-bit base
   build (if the CLI allows), with the 4-bit base used for the uplift delta.

E. **Grammar-constrained decoding for Qwen (L1:28).** The spike runs MLX without a grammar, which
   understates Qwen's format compliance in production. Recommend: no grammar in the spike; report the
   parse-failure rate so the owner can see what GBNF would recover.

F. **Scope cuts the plan treats as settled.**
   - Qwen3-0.6B excluded (E C12): recommend confirming the exclusion. Add it later only if Qwen-1.7B
     wins.
   - `highlight_category` and `open_dashboard` are not in the app or spec (E C16/C17): recommend keeping
     them as spike-only schema.
   - S1/N6a cards do not exist yet (E C10): create S1 before the build starts.

G. **Disk floor.** Recommend a hard stop below 3 GiB free. If the Needle train extras pull in torch,
   clear something before installing.
