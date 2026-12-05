# Size and capability verdict (Opus review seat, 2026-12-02)

Inputs: needle-size-evidence, qwen-memory-evidence, RESULTS.md, model-spike-final. Spot-checked `export.py:184-186`, `finetune.py:534-557`, `quantize.py:61`: all match the evidence.

## 1. Size increases

**Needle +28.1 MB: SUPPORTED (mechanism proven). The cause is a precision change, not growth.** Proven by byte accounting: 115 tensors are 2-bit in the base and 4-bit in the tuned file (+28,139,520 B), and 7 confidence-head tensors were dropped (-37,276 B). Nothing else changed. The base is smaller because it is *coarser*. The installed `build` can only write 4-bit and copies the published archive untouched when there is no LoRA, so a 2-bit tuned file cannot be made with this toolchain. Still a hypothesis: how the publisher made the 2-bit file (quantization-aware training or not).
Quality consequence: "base 28.7% to tuned 56.2%" mixes LoRA training with 2-to-4-bit precision. The gain cannot be credited to tuning alone. A clean comparison needs a 4-bit base: a zero-LoRA build, then the golden run. Dropping the head is why gating does not work.

**Qwen +0.64 GB: PARTLY.** Measured: peak generation memory 1.647 GB base, 2.290 GB unfused, 1.647 GB fused. The weights add only 20 MB. The cause inside the unfused LoRALinear path has not been shown (hypothesis only). This is runtime memory only, and fusing removes it.

## 2. Fused vs unfused

The quality differences are noise. Rejection: 52/60 vs 55/60, a net change of 3 rows, so paired McNemar p >= 0.25. Exact match: 143 vs 140 of 160. Latency was taken under uncontrolled load. The only reliable difference is memory: fused saves 0.64 GB. **Prefer fused for memory.** Under the strict rule, fused rejection (86.7%) is below the 90% bar on the point estimate. So "v2 clears the bar" holds only for the unfused build, and both CIs straddle 90. Before choosing fused, rerun the 105-row held-out set on the fused model.

## 3. What Qwen v2 can do (measured, Mac, unfused unless stated)

- Picks 1 of 4 tools with the exact arguments on 87.5% of golden commands. Wrongly refuses 3.1%.
- Rejects 91.7% of off-topic, near-miss and missing-argument requests. On held-out phrasing it rejects 93.1% [85,97] and asks for missing arguments 24 of 28 times.
- Answers questions about the one test chart correctly 65% [50,78] of the time. Money 9/12, percent 3/8, compare 0/4: numbers must be computed by the app.

**Not established:** anything on a phone, multi-turn use, tools beyond these 4, other or live chart data, general chat, Q&A on the fused model, other languages, more than one seed.

## 4. Mobile

Measured (M4 Mac, MLX): file 0.95 GB, peak 1.65 GB (fused, MLX active) to 2.6 GB (unfused, whole process), latency median 1.3 to 1.9 s.
Not measured: any phone, any mobile runtime (MLX does not run on Android, so a GGUF or Cactus build would be a different model file), thermals, battery, cold load time.
General knowledge, not measured: phone chips decode several times slower than an M4. iOS kills apps well below total RAM, often around 3 GB on 6 GB devices. A 1 GB model needs an on-demand download. Expect mid-range phones to feel heavy: several seconds per call. The fused build is the only one with a realistic memory chance.

## 5. Claims to change

| Where | Current | Replace with |
|---|---|---|
| final, Caveats | "grew from 35 MB to 60 MB; the cause was not investigated" | "35.3 MB to 63.4 MB (60.5 MiB): the published base stores 115 tensors at 2 bits; the local build can only write 4 bits. Precision, not tuning, adds the size." |
| final + RESULTS file columns | "60 MB" / "63 MB" next to "35 MB" | Use decimal MB for all: 35.3 / 63.4 MB |
| final, Verdict table | Needle base vs tuned exact gain | Add: "base is 2-bit, tuned is 4-bit; the gain mixes tuning and precision" |
| RESULTS, v2 Peak RAM | "not measured" | "2.59 GB unfused, 1.96 GB fused (process footprint)" |
| final, Verdict | "clears the 90% bar" | "clears the bar unfused (91.7%, CI 82-96); fused 86.7% does not; the difference is not significant" |
| final, step 5 | "The fix generalises." | "It holds on one fresh 105-row set (missing-arg 86%, CI lower bound below 90%)." |
| qwen-evidence, item 7 | "No Qwen weights file grew" | "Fused dir +9 MB (948 vs 939 MB); the 0.64 GB is unfused runtime memory" |
| qwen-evidence, item 5 | "so outputs differ on a few rows" | "outputs differ on a few rows; the cause is presumed to be re-quantization; differences are within noise" |
