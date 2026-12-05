# Qwen v2 memory/size evidence (controller, 2026-12-02, Mac M4 16 GB, mlx_lm, measured)

Facts (all measured this session; not verified on device):
1. Files: base model.safetensors 968,080,210 B (939 MB dir); adapter adapters.safetensors 19,947,012 B (+2.1%). adapter_config: lora rank 8, scale 20, 16 layers, 4-bit base (QuantizedLinear). Fused model dir 948 MB.
2. Weights in memory after load (mx.get_active_memory): base 0.968 GB; with adapter 0.988 GB (+20 MB). With adapter: 196 QuantizedLinear + 112 LoRALinear wrappers.
3. Generation peak (mx.get_peak_memory, 641-token prompt incl. 4 tool defs, 64 new tokens): base 1.647 GB; adapter loaded unfused 2.290 GB (+0.64 GB); adapter fused into base (mlx_lm fuse, re-quantized 4-bit) 1.647 GB.
4. Whole-process peak memory footprint (/usr/bin/time -l), 10-row probe: base 1.956 GB, adapter unfused 2.613 GB. Full golden run: base 1.97 GB, v1 unfused 2.60 GB, v2 unfused 2.59 GB, v2 fused 1.96 GB.
5. Quality of fused v2 on golden test (220 rows; unfused v2 in brackets): exact 143/160 = 89.4% [140 = 87.5%]; rejection 52/60 = 86.7% [55 = 91.7%] (missing-arg 9/10 [10/10], near-miss 14/20 [15/20], off-topic 29/30 [30/30]); false rejection 2/160 [5/160]; latency median 1877 ms, p95 2764 ms [1297/1398 ms; machine load differed, not controlled]. Fusing re-quantizes merged weights to 4-bit, so outputs differ on a few rows; the cause is presumed re-quantization; differences are within noise (3 of 60 rows, McNemar p >= 0.25).
6. Not established: why unfused LoRALinear adds 0.64 GB of generation-time memory (hypothesis only: extra activation buffers for the low-rank path over a 641-token prefill).
7. Fused dir is +9 MB (948 vs 939 MB); the 0.64 GB is unfused runtime memory.
