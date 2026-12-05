# Needle 3 .cact size evidence: why models/needle3-tuned.cact is 28.1 MB larger than models/needle3-base-local.cact

Date: 2026-12-02. Work dir: `/Users/rubenk/projects/sandbox/workspaces/on-device-agent-spike/spike`.
Evidence only. No git, no gates, no network. Package: `.venv-needle/lib/python3.12/site-packages/needle` (cactus_needle 3.0.6). Paths below are relative to that package unless shown absolute.

## Summary of facts

- The 28,102,244 B delta is exactly +28,139,520 B from 115 CQ tensors stored at 2 bits in the base and 4 bits in the tuned file, minus 37,276 B from 7 probe-head tensors absent in the tuned file. No other tensor changed (section 5).
- `build` without `--lora` copies the published base archive byte for byte (`finetune.py:534-537`). `models/needle3-base-local.cact` is byte-identical to `~/.cache/cactus-needle/v3/3.0.2/needle3.cact`.
- `build` with `--lora` merges the LoRA delta into float weights (`finetune.py:549`, `merge_lora` at `finetune.py:337-343`) and re-exports every CQ tensor with `bits=WEIGHT_BITS=4` (`finetune.py:557`, `quantize.py:61`).
- The installed writer refuses any CQ width other than 4 (`export.py:184-186`), so the 2-bit records in the base archive were not written by this installed package.
- The adapter (7.9 MB) is fp32 LoRA factors for five projection families over 20 layers (10 tensors). It is an input to the merge and is not stored in the `.cact`.

## 1. The build code path

### 1a. train_needle.sh (spike work dir)

`train_needle.sh:7` `BASE=models/needle3/checkpoints/needle3.safetensors`

`train_needle.sh:11` `[ -f models/needle3-base-local.cact ] || $N build "$BASE" --out models/needle3-base-local.cact`

`train_needle.sh:14` `$N finetune ... --lora-rank 16 --lora-alpha 32 --out models/needle3-adapter.safetensors`

`train_needle.sh:16` `$N build "$BASE" --lora models/needle3-adapter.safetensors --out models/needle3-tuned.cact`

Note: the base build on line 11 is skipped if the file already exists, so the timestamp and origin of the existing base file are not shown by the script.

### 1b. CLI wiring

`.venv-needle/.../needle/cli.py:190-199` defines the `build` subparser. `--lora` is at line 194: `help="LoRA adapter to merge before export"`. There is no quantization or precision flag. `cli.py:284-286` dispatches `build` to `finetune.build_main(args)`.

### 1c. build_main, model/finetune.py:513-557

Excerpt, lines 522 and 534-537:
```
522:    base_archive = fetch.fetch_weights(3, force=True)
...
534:    if not args.lora and (not layers or layers == read_layers(base_archive)):
535:        if not out:
536:            raise SystemExit("pass --out <archive.cact>, or --platform to build a runnable folder")
537:        shutil.copyfile(base_archive, out)
538:        print(f"  {'wrote':<9} {out}  {os.path.getsize(out) / 1e6:.2f} MB  the published base archive")
```
So the no-LoRA path ignores the `checkpoint` argument and copies the archive from `fetch.fetch_weights(3, force=True)`. `agent/fetch.py:187` defines `fetch_weights`, `fetch.py:182` `cache_dir`, and `fetch.py:205` `shutil.copyfile(cached, out)`.

Excerpt, lines 539-557 (LoRA path, abbreviated, verbatim where shown):
```
541:        adapter = read_adapter(args.lora) if args.lora else None
...
545:        params, config, _ = load_checkpoint(checkpoint, return_run=True)
546:        if args.lora:
547:            lora = {tuple(key.split("/")): {"A": jnp.asarray(v["A"]), "B": jnp.asarray(v["B"])}
548:                    for key, v in adapter["lora"].items()}
549:            params = merge_lora(params, lora, adapter["scale"])
...
552:            if ConfidenceHead.key in params:
553:                params = {k: v for k, v in params.items() if k != ConfidenceHead.key}
...
555:        params, config = rung(params, config, layers)
557:        info = write_export(params, config, out, bits=WEIGHT_BITS,
```
Line numbers 540, 550-551, 554, 556 were not printed in full; the excerpt above is line-accurate for the lines shown. The `ConfidenceHead` drop is printed as "dropped the confidence head; it is not trained locally".

### 1d. merge_lora, model/finetune.py:337-343

```
337 def merge_lora(params, lora, scale):
...
342     flat[path] = flat[path] + (scale * jnp.matmul(adapter["A"], adapter["B"])).astype(flat[path].dtype)
343     return unflatten_dict(flat)
```
The merge adds `scale * A @ B` in the parameter's own dtype. It does not re-quantize at merge time.

`finetune.py:24` `LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "gate_proj", "out_proj")`
`finetune.py:306-316` `lora_target_paths` selects kernels containing "stack", "layers" and one of those targets.

### 1e. Quantization widths

`model/quantize.py:61` `WEIGHT_BITS = 4`
`model/quantize.py:218` `HEAD_BITS = 4`

`model/export.py:184-186`:
```
184 def _cq_pack(w, bits, group):
185     if bits != WEIGHT_BITS:
186         raise ValueError(f"CQ packing supports bits={WEIGHT_BITS}; got bits={bits}")
```
So the installed writer can emit only 4-bit CQ.

`model/export.py:236-` `_tensors(params, config, bits, group)` decides per tensor:
- `_q(..., bits, group)` (CQ at the passed width) for: `embedding`, each layer's `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `out_proj`, the `mhc_phi_*` matrices, and per engram site `tables`, `key_proj`, `value_proj`.
- `_fp16(...)` for norms, `*_taps`, `attn_gate`, `pre_hada`, `d1..d4`, `b2`, `w*a`, `w*b`, `cond_*`, `mhc_a_*`, `mhc_b_*`, `final_norm`, and engram `taps`.
- `hada_p1`, `hada_p2` as FP32 (`export.py:294`).
- `_head_tensors` (`export.py:319-331`) uses `HEAD_BITS` for the head matrices `probes`, `query`, `proj` and FP16 for the rest.

`export.py:449` `def write_export(params, config, path, bits=WEIGHT_BITS, group=128, tokenizer=None, kv_window=0):`

So the tuned archive is written with `bits=4`, `group=128`.

### 1f. build --help output, verbatim

Command: `NEEDLE_TELEMETRY=0 .venv-needle/bin/needle build --help`

```
usage: needle build [-h] [--lora LORA] [--out OUT] [--upload]
                    [--layers LAYERS]
                    [--platform {macos-arm64,linux-x86_64,linux-arm64,linux-armv7,linux-riscv64,linux-mipsel,windows-x86_64,windows-arm64,android-arm64,android-armv7,android-riscv64,ios-arm64,ios-sim-arm64,tvos-arm64,watchos-arm64,wasm,wasm-component}]
                    [checkpoint]

positional arguments:
  checkpoint            Base checkpoint (.safetensors); defaults to the
                        adapter's base, else the Needle 3 base (auto-
                        downloads)

options:
  -h, --help            show this help message and exit
  --lora LORA           LoRA adapter to merge before export
  --out OUT             Output .cact path
  --upload              Push the .cact to $NEEDLE_HF_REPO
  --layers LAYERS       Export the N-layer rung of the base (2..20); default
                        the full 20
  --platform {macos-arm64,linux-x86_64,linux-arm64,linux-armv7,linux-riscv64,linux-mipsel,windows-x86_64,windows-arm64,android-arm64,android-armv7,android-riscv64,ios-arm64,ios-sim-arm64,tvos-arm64,watchos-arm64,wasm,wasm-component}
                        Also download that platform's engine and header, and
                        place the archive beside them as needle3.cact (--out
                        is then a directory)
```

There is no option controlling quantization width, group size, or merge precision in `build`. The finetune-time LoRA settings are separate: `cli.py:163` `--lora-rank` (default 16), `cli.py:164` `--lora-alpha` (default 32.0).

## 2. The .cact container format (export.py docstring and reader)

Source: `model/export.py:1-86` docstring, constants at `export.py:102-112`, reader `read_export` in `export.py` around lines 458-500 (grep hits at 460, 478, 484).

- `export.py:102` `ALIGN = 64`
- `export.py:111` `_HDR_FMT = "<48If"`. Size computed as 196 bytes. The docstring at lines 8-9 says "fixed 120-byte header"; the code gives 196 B, and the parsed files confirm 196 B.
- `export.py:112` `_REC_FMT = "<BBHIIIIQQII"`, 44 bytes per directory record: u8 dtype, u8 ndim, u16 pad, u32 shape[4], u64 offset, u64 nbytes, u32 group_size, u32 bits.
- dtype codes (`export.py:41-42` docstring and `export.py:104`): 1=FP16, 2=FP32, 3=CQ, 4=RAW.
- Codebook: `cb_n` f32 values after the header; 28 values = 112 B in both files.
- Tensor order (docstring lines 52-58 and `_tensors`): embedding; per layer [norm_in, q/k/v_proj, (q/k/v_taps when qkv_conv_taps>0), q_norm, k_norm, gate_proj, out_proj, post_norm, attn_gate, pre_hada, d1, d2, b2, d3, d4, w1a, w1b, w2a, w2b, w3a, w3b, cond_v, cond_u]; mHC tensors; hada_p1/p2; per engram site [tables, key_proj, value_proj, taps]; final_norm; optional probe heads; RAW tokenizer last.
- CQ blob (docstring lines 64-72): packed indices (out x in_pad x bits / 8 bytes), then per-group FP16 L2 norms (out x in_pad/group x 2 bytes).
- Check on one tensor: `layer00.q_proj` is 576x768. 4-bit: 576 x 768 x 4 / 8 = 221,184, plus norms 576 x 6 x 2 = 6,912, total 228,096 B, which matches the tuned file. 2-bit: 110,592 + 6,912 = 117,504 B, which matches the base file.

Parser: `scratchpad/cact_diff.py` (path in section 6). Tensor names are not stored in the file. They are reconstructed from the canonical order above. Layer, embedding, mHC, engram and final names are confident. The probe-head names are positional (`unlabelled.head#k`).

## 3. Adapter: models/needle3-adapter.safetensors

Safetensors header read directly (8-byte length, JSON header). `read_adapter` / `write_adapter` at `needle/model/checkpoints.py:106` and `:94`, which store keys `lora/{name}/A` and `lora/{name}/B`.

File size 7,906,616 B. Tensor data 7,905,280 B. Dtype F32 for all 10 tensors.

Metadata: `rank='16'`, `seed='42'`, `base='"models/needle3/checkpoints/needle3.safetensors"'`, `scale='2.0'`.

| tensor | dtype | shape | data_offsets |
|---|---|---|---|
| lora/stack/layers/block/self_attn/gate_proj/kernel/A | F32 | [20, 768, 16] | 0-983040 |
| lora/stack/layers/block/self_attn/gate_proj/kernel/B | F32 | [20, 16, 768] | 983040-1966080 |
| lora/stack/layers/block/self_attn/k_proj/kernel/A | F32 | [20, 768, 16] | 1966080-2949120 |
| lora/stack/layers/block/self_attn/k_proj/kernel/B | F32 | [20, 16, 96] | 2949120-3072000 |
| lora/stack/layers/block/self_attn/out_proj/kernel/A | F32 | [20, 768, 16] | 3072000-4055040 |
| lora/stack/layers/block/self_attn/out_proj/kernel/B | F32 | [20, 16, 768] | 4055040-5038080 |
| lora/stack/layers/block/self_attn/q_proj/kernel/A | F32 | [20, 768, 16] | (not listed; see next row) |
| lora/stack/layers/block/self_attn/q_proj/kernel/B | F32 | [20, 16, 576] | (not listed) |
| lora/stack/layers/block/self_attn/v_proj/kernel/A | F32 | [20, 768, 16] | (not listed) |
| lora/stack/layers/block/self_attn/v_proj/kernel/B | F32 | [20, 16, 128] | (not listed) |

The data_offsets for the last four rows were not printed; the shape list was printed separately and is complete.

Base tensors targeted: the stacked `stack/layers/block/self_attn/{q,k,v,gate,out}_proj/kernel` for all 20 layers (leading dim 20). Output widths: q 576, k 96, v 128, gate 768, out 768. Input width is 768 (d_model). Rank 16. In the exported archive these correspond to `layerNN.q_proj`, `k_proj`, `v_proj`, `gate_proj`, `out_proj`, stored transposed as [out, in] (`export.py` `_tensors`, `.T` calls).

Scale: the stored `scale` metadata is 2.0, which equals alpha/rank = 32/16. The code that computes it was not located, so the derivation is not verified (see open questions).

## 4. Per-tensor tables

The full tables (BASE and TUNED per-tensor rows, totals by dtype, and the diff table sorted by byte delta) are generated by `scratchpad/cact_diff.py` and appended as section "Tensor tables" below. Key totals:

- Base: 581 records, 35,306,576 B stored, 115 CQ-2b, 7 CQ-4b, 456 FP16, 2 FP32, 1 RAW.
- Tuned: 574 records, 63,408,820 B stored, 119 CQ-4b, 452 FP16, 2 FP32, 1 RAW.
- Both: header 196 B, codebook 112 B, kv_window 256, kv_bits 8, 20 layers, qkv_conv_taps 3, 5 engram sites, d_model 768, vocab 8192.
- File sizes 35,335,380 B and 63,437,076 B; stored bytes plus header, directory and codebook account for the rest (0 overlapping blobs in both).

The 2-bit CQ tensors in the base file are the 100 layer projections (q, k, v, gate, out for 20 layers) and the 15 engram `tables`/`key_proj`/`value_proj` (5 sites x 3). Embedding and the three `mhc_phi_*` matrices are 4-bit in both files.

## 5. Diff decomposition (base to tuned)

| cause | names | bytes |
|---|---|---|
| CQ-2b to CQ-4b, same shape | 115 | +28,139,520 |
| Absent in tuned (probe heads `unlabelled.head#0..6`, the ConfidenceHead dropped at finetune.py:552-553) | 7 | -37,276 |
| Any other change | 0 | 0 |
| **Total** | 122 changed names | **+28,102,244** |

459 of 581 base names are identical in dtype, bits, shape and bytes. Examples from the diff: `engram0..4.tables` 3,760,128 to 7,299,072 B (+3,538,944 each); `layerNN.gate_proj` and `out_proj` 156,672 to 304,128 B (+147,456 each); `layer00.q_proj` 117,504 to 228,096 B (+110,592).

## 6. Scripts and files

- Parser and diff: `/private/tmp/claude-501/-Users-rubenk-projects-sandbox/e5673920-5fa7-49d8-bf34-20770cde064c/scratchpad/cact_diff.py` (run as `.venv-needle/bin/python cact_diff.py BASE TUNED [OUT.md]`).
- Generated tables: `/private/tmp/claude-501/-Users-rubenk-projects-sandbox/e5673920-5fa7-49d8-bf34-20770cde064c/scratchpad/cact_tables.md`.
- Files read: `train_needle.sh`, `.venv-needle/.../needle/cli.py`, `.../needle/model/finetune.py`, `.../needle/model/export.py`, `.../needle/model/quantize.py`, `.../needle/model/checkpoints.py`, `.../needle/agent/fetch.py`.
- Local archive checked: `models/needle3-base-local.cact` is byte-identical (`cmp`) to `/Users/rubenk/.cache/cactus-needle/v3/3.0.2/needle3.cact`.

---

## Tensor tables (generated by cact_diff.py)

### BASE models/needle3-base-local.cact

file size 35335380 B; num_tensors 581; header 196 B; codebook 112 B; directory ends at 25872; sum of stored nbytes 35306576 B; overlapping blobs 0; kv_window 256; kv_bits 8; geometry {'vocab': 8192, 'out_vocab': 8192, 'd_model': 768, 'num_heads': 12, 'num_kv_heads': 2, 'num_layers': 20, 'qkv_conv_taps': 3, 'engram_sites': 5}

| # | name | dtype | bits | group | shape | stored bytes | offset |
|---|---|---|---|---|---|---|---|
| 0 | embedding | CQ | 4 | 128 | 8192x768 | 3244032 | 25920 |
| 1 | layer00.norm_in | FP16 |  |  | 768 | 1536 | 3269952 |
| 2 | layer00.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 3271488 |
| 3 | layer00.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 3388992 |
| 4 | layer00.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 3408576 |
| 5 | layer00.q_taps | FP16 |  |  | 3x576 | 3456 | 3434688 |
| 6 | layer00.k_taps | FP16 |  |  | 3x96 | 576 | 3438144 |
| 7 | layer00.v_taps | FP16 |  |  | 3x128 | 768 | 3438720 |
| 8 | layer00.q_norm | FP16 |  |  | 48 | 96 | 3439488 |
| 9 | layer00.k_norm | FP16 |  |  | 48 | 96 | 3439616 |
| 10 | layer00.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 3439744 |
| 11 | layer00.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 3596416 |
| 12 | layer00.post_norm | FP16 |  |  | 768 | 1536 | 3753088 |
| 13 | layer00.attn_gate | FP16 |  |  | 1 | 2 | 3754624 |
| 14 | layer00.pre_hada | FP16 |  |  | 768 | 1536 | 3754688 |
| 15 | layer00.d1 | FP16 |  |  | 1024 | 2048 | 3756224 |
| 16 | layer00.d2 | FP16 |  |  | 1024 | 2048 | 3758272 |
| 17 | layer00.b2 | FP16 |  |  | 1024 | 2048 | 3760320 |
| 18 | layer00.d3 | FP16 |  |  | 1024 | 2048 | 3762368 |
| 19 | layer00.d4 | FP16 |  |  | 1024 | 2048 | 3764416 |
| 20 | layer00.w1a | FP16 |  |  | 32x32 | 2048 | 3766464 |
| 21 | layer00.w1b | FP16 |  |  | 32x32 | 2048 | 3768512 |
| 22 | layer00.w2a | FP16 |  |  | 32x32 | 2048 | 3770560 |
| 23 | layer00.w2b | FP16 |  |  | 32x32 | 2048 | 3772608 |
| 24 | layer00.w3a | FP16 |  |  | 32x32 | 2048 | 3774656 |
| 25 | layer00.w3b | FP16 |  |  | 32x32 | 2048 | 3776704 |
| 26 | layer00.cond_v | FP16 |  |  | 768x8 | 12288 | 3778752 |
| 27 | layer00.cond_u | FP16 |  |  | 8x1024 | 16384 | 3791040 |
| 28 | layer01.norm_in | FP16 |  |  | 768 | 1536 | 3807424 |
| 29 | layer01.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 3808960 |
| 30 | layer01.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 3926464 |
| 31 | layer01.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 3946048 |
| 32 | layer01.q_taps | FP16 |  |  | 3x576 | 3456 | 3972160 |
| 33 | layer01.k_taps | FP16 |  |  | 3x96 | 576 | 3975616 |
| 34 | layer01.v_taps | FP16 |  |  | 3x128 | 768 | 3976192 |
| 35 | layer01.q_norm | FP16 |  |  | 48 | 96 | 3976960 |
| 36 | layer01.k_norm | FP16 |  |  | 48 | 96 | 3977088 |
| 37 | layer01.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 3977216 |
| 38 | layer01.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 4133888 |
| 39 | layer01.post_norm | FP16 |  |  | 768 | 1536 | 4290560 |
| 40 | layer01.attn_gate | FP16 |  |  | 1 | 2 | 4292096 |
| 41 | layer01.pre_hada | FP16 |  |  | 768 | 1536 | 4292160 |
| 42 | layer01.d1 | FP16 |  |  | 1024 | 2048 | 4293696 |
| 43 | layer01.d2 | FP16 |  |  | 1024 | 2048 | 4295744 |
| 44 | layer01.b2 | FP16 |  |  | 1024 | 2048 | 4297792 |
| 45 | layer01.d3 | FP16 |  |  | 1024 | 2048 | 4299840 |
| 46 | layer01.d4 | FP16 |  |  | 1024 | 2048 | 4301888 |
| 47 | layer01.w1a | FP16 |  |  | 32x32 | 2048 | 4303936 |
| 48 | layer01.w1b | FP16 |  |  | 32x32 | 2048 | 4305984 |
| 49 | layer01.w2a | FP16 |  |  | 32x32 | 2048 | 4308032 |
| 50 | layer01.w2b | FP16 |  |  | 32x32 | 2048 | 4310080 |
| 51 | layer01.w3a | FP16 |  |  | 32x32 | 2048 | 4312128 |
| 52 | layer01.w3b | FP16 |  |  | 32x32 | 2048 | 4314176 |
| 53 | layer01.cond_v | FP16 |  |  | 768x8 | 12288 | 4316224 |
| 54 | layer01.cond_u | FP16 |  |  | 8x1024 | 16384 | 4328512 |
| 55 | layer02.norm_in | FP16 |  |  | 768 | 1536 | 4344896 |
| 56 | layer02.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 4346432 |
| 57 | layer02.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 4463936 |
| 58 | layer02.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 4483520 |
| 59 | layer02.q_taps | FP16 |  |  | 3x576 | 3456 | 4509632 |
| 60 | layer02.k_taps | FP16 |  |  | 3x96 | 576 | 4513088 |
| 61 | layer02.v_taps | FP16 |  |  | 3x128 | 768 | 4513664 |
| 62 | layer02.q_norm | FP16 |  |  | 48 | 96 | 4514432 |
| 63 | layer02.k_norm | FP16 |  |  | 48 | 96 | 4514560 |
| 64 | layer02.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 4514688 |
| 65 | layer02.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 4671360 |
| 66 | layer02.post_norm | FP16 |  |  | 768 | 1536 | 4828032 |
| 67 | layer02.attn_gate | FP16 |  |  | 1 | 2 | 4829568 |
| 68 | layer02.pre_hada | FP16 |  |  | 768 | 1536 | 4829632 |
| 69 | layer02.d1 | FP16 |  |  | 1024 | 2048 | 4831168 |
| 70 | layer02.d2 | FP16 |  |  | 1024 | 2048 | 4833216 |
| 71 | layer02.b2 | FP16 |  |  | 1024 | 2048 | 4835264 |
| 72 | layer02.d3 | FP16 |  |  | 1024 | 2048 | 4837312 |
| 73 | layer02.d4 | FP16 |  |  | 1024 | 2048 | 4839360 |
| 74 | layer02.w1a | FP16 |  |  | 32x32 | 2048 | 4841408 |
| 75 | layer02.w1b | FP16 |  |  | 32x32 | 2048 | 4843456 |
| 76 | layer02.w2a | FP16 |  |  | 32x32 | 2048 | 4845504 |
| 77 | layer02.w2b | FP16 |  |  | 32x32 | 2048 | 4847552 |
| 78 | layer02.w3a | FP16 |  |  | 32x32 | 2048 | 4849600 |
| 79 | layer02.w3b | FP16 |  |  | 32x32 | 2048 | 4851648 |
| 80 | layer02.cond_v | FP16 |  |  | 768x8 | 12288 | 4853696 |
| 81 | layer02.cond_u | FP16 |  |  | 8x1024 | 16384 | 4865984 |
| 82 | layer03.norm_in | FP16 |  |  | 768 | 1536 | 4882368 |
| 83 | layer03.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 4883904 |
| 84 | layer03.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 5001408 |
| 85 | layer03.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 5020992 |
| 86 | layer03.q_taps | FP16 |  |  | 3x576 | 3456 | 5047104 |
| 87 | layer03.k_taps | FP16 |  |  | 3x96 | 576 | 5050560 |
| 88 | layer03.v_taps | FP16 |  |  | 3x128 | 768 | 5051136 |
| 89 | layer03.q_norm | FP16 |  |  | 48 | 96 | 5051904 |
| 90 | layer03.k_norm | FP16 |  |  | 48 | 96 | 5052032 |
| 91 | layer03.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 5052160 |
| 92 | layer03.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 5208832 |
| 93 | layer03.post_norm | FP16 |  |  | 768 | 1536 | 5365504 |
| 94 | layer03.attn_gate | FP16 |  |  | 1 | 2 | 5367040 |
| 95 | layer03.pre_hada | FP16 |  |  | 768 | 1536 | 5367104 |
| 96 | layer03.d1 | FP16 |  |  | 1024 | 2048 | 5368640 |
| 97 | layer03.d2 | FP16 |  |  | 1024 | 2048 | 5370688 |
| 98 | layer03.b2 | FP16 |  |  | 1024 | 2048 | 5372736 |
| 99 | layer03.d3 | FP16 |  |  | 1024 | 2048 | 5374784 |
| 100 | layer03.d4 | FP16 |  |  | 1024 | 2048 | 5376832 |
| 101 | layer03.w1a | FP16 |  |  | 32x32 | 2048 | 5378880 |
| 102 | layer03.w1b | FP16 |  |  | 32x32 | 2048 | 5380928 |
| 103 | layer03.w2a | FP16 |  |  | 32x32 | 2048 | 5382976 |
| 104 | layer03.w2b | FP16 |  |  | 32x32 | 2048 | 5385024 |
| 105 | layer03.w3a | FP16 |  |  | 32x32 | 2048 | 5387072 |
| 106 | layer03.w3b | FP16 |  |  | 32x32 | 2048 | 5389120 |
| 107 | layer03.cond_v | FP16 |  |  | 768x8 | 12288 | 5391168 |
| 108 | layer03.cond_u | FP16 |  |  | 8x1024 | 16384 | 5403456 |
| 109 | layer04.norm_in | FP16 |  |  | 768 | 1536 | 5419840 |
| 110 | layer04.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 5421376 |
| 111 | layer04.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 5538880 |
| 112 | layer04.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 5558464 |
| 113 | layer04.q_taps | FP16 |  |  | 3x576 | 3456 | 5584576 |
| 114 | layer04.k_taps | FP16 |  |  | 3x96 | 576 | 5588032 |
| 115 | layer04.v_taps | FP16 |  |  | 3x128 | 768 | 5588608 |
| 116 | layer04.q_norm | FP16 |  |  | 48 | 96 | 5589376 |
| 117 | layer04.k_norm | FP16 |  |  | 48 | 96 | 5589504 |
| 118 | layer04.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 5589632 |
| 119 | layer04.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 5746304 |
| 120 | layer04.post_norm | FP16 |  |  | 768 | 1536 | 5902976 |
| 121 | layer04.attn_gate | FP16 |  |  | 1 | 2 | 5904512 |
| 122 | layer04.pre_hada | FP16 |  |  | 768 | 1536 | 5904576 |
| 123 | layer04.d1 | FP16 |  |  | 1024 | 2048 | 5906112 |
| 124 | layer04.d2 | FP16 |  |  | 1024 | 2048 | 5908160 |
| 125 | layer04.b2 | FP16 |  |  | 1024 | 2048 | 5910208 |
| 126 | layer04.d3 | FP16 |  |  | 1024 | 2048 | 5912256 |
| 127 | layer04.d4 | FP16 |  |  | 1024 | 2048 | 5914304 |
| 128 | layer04.w1a | FP16 |  |  | 32x32 | 2048 | 5916352 |
| 129 | layer04.w1b | FP16 |  |  | 32x32 | 2048 | 5918400 |
| 130 | layer04.w2a | FP16 |  |  | 32x32 | 2048 | 5920448 |
| 131 | layer04.w2b | FP16 |  |  | 32x32 | 2048 | 5922496 |
| 132 | layer04.w3a | FP16 |  |  | 32x32 | 2048 | 5924544 |
| 133 | layer04.w3b | FP16 |  |  | 32x32 | 2048 | 5926592 |
| 134 | layer04.cond_v | FP16 |  |  | 768x8 | 12288 | 5928640 |
| 135 | layer04.cond_u | FP16 |  |  | 8x1024 | 16384 | 5940928 |
| 136 | layer05.norm_in | FP16 |  |  | 768 | 1536 | 5957312 |
| 137 | layer05.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 5958848 |
| 138 | layer05.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 6076352 |
| 139 | layer05.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 6095936 |
| 140 | layer05.q_taps | FP16 |  |  | 3x576 | 3456 | 6122048 |
| 141 | layer05.k_taps | FP16 |  |  | 3x96 | 576 | 6125504 |
| 142 | layer05.v_taps | FP16 |  |  | 3x128 | 768 | 6126080 |
| 143 | layer05.q_norm | FP16 |  |  | 48 | 96 | 6126848 |
| 144 | layer05.k_norm | FP16 |  |  | 48 | 96 | 6126976 |
| 145 | layer05.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 6127104 |
| 146 | layer05.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 6283776 |
| 147 | layer05.post_norm | FP16 |  |  | 768 | 1536 | 6440448 |
| 148 | layer05.attn_gate | FP16 |  |  | 1 | 2 | 6441984 |
| 149 | layer05.pre_hada | FP16 |  |  | 768 | 1536 | 6442048 |
| 150 | layer05.d1 | FP16 |  |  | 1024 | 2048 | 6443584 |
| 151 | layer05.d2 | FP16 |  |  | 1024 | 2048 | 6445632 |
| 152 | layer05.b2 | FP16 |  |  | 1024 | 2048 | 6447680 |
| 153 | layer05.d3 | FP16 |  |  | 1024 | 2048 | 6449728 |
| 154 | layer05.d4 | FP16 |  |  | 1024 | 2048 | 6451776 |
| 155 | layer05.w1a | FP16 |  |  | 32x32 | 2048 | 6453824 |
| 156 | layer05.w1b | FP16 |  |  | 32x32 | 2048 | 6455872 |
| 157 | layer05.w2a | FP16 |  |  | 32x32 | 2048 | 6457920 |
| 158 | layer05.w2b | FP16 |  |  | 32x32 | 2048 | 6459968 |
| 159 | layer05.w3a | FP16 |  |  | 32x32 | 2048 | 6462016 |
| 160 | layer05.w3b | FP16 |  |  | 32x32 | 2048 | 6464064 |
| 161 | layer05.cond_v | FP16 |  |  | 768x8 | 12288 | 6466112 |
| 162 | layer05.cond_u | FP16 |  |  | 8x1024 | 16384 | 6478400 |
| 163 | layer06.norm_in | FP16 |  |  | 768 | 1536 | 6494784 |
| 164 | layer06.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 6496320 |
| 165 | layer06.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 6613824 |
| 166 | layer06.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 6633408 |
| 167 | layer06.q_taps | FP16 |  |  | 3x576 | 3456 | 6659520 |
| 168 | layer06.k_taps | FP16 |  |  | 3x96 | 576 | 6662976 |
| 169 | layer06.v_taps | FP16 |  |  | 3x128 | 768 | 6663552 |
| 170 | layer06.q_norm | FP16 |  |  | 48 | 96 | 6664320 |
| 171 | layer06.k_norm | FP16 |  |  | 48 | 96 | 6664448 |
| 172 | layer06.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 6664576 |
| 173 | layer06.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 6821248 |
| 174 | layer06.post_norm | FP16 |  |  | 768 | 1536 | 6977920 |
| 175 | layer06.attn_gate | FP16 |  |  | 1 | 2 | 6979456 |
| 176 | layer06.pre_hada | FP16 |  |  | 768 | 1536 | 6979520 |
| 177 | layer06.d1 | FP16 |  |  | 1024 | 2048 | 6981056 |
| 178 | layer06.d2 | FP16 |  |  | 1024 | 2048 | 6983104 |
| 179 | layer06.b2 | FP16 |  |  | 1024 | 2048 | 6985152 |
| 180 | layer06.d3 | FP16 |  |  | 1024 | 2048 | 6987200 |
| 181 | layer06.d4 | FP16 |  |  | 1024 | 2048 | 6989248 |
| 182 | layer06.w1a | FP16 |  |  | 32x32 | 2048 | 6991296 |
| 183 | layer06.w1b | FP16 |  |  | 32x32 | 2048 | 6993344 |
| 184 | layer06.w2a | FP16 |  |  | 32x32 | 2048 | 6995392 |
| 185 | layer06.w2b | FP16 |  |  | 32x32 | 2048 | 6997440 |
| 186 | layer06.w3a | FP16 |  |  | 32x32 | 2048 | 6999488 |
| 187 | layer06.w3b | FP16 |  |  | 32x32 | 2048 | 7001536 |
| 188 | layer06.cond_v | FP16 |  |  | 768x8 | 12288 | 7003584 |
| 189 | layer06.cond_u | FP16 |  |  | 8x1024 | 16384 | 7015872 |
| 190 | layer07.norm_in | FP16 |  |  | 768 | 1536 | 7032256 |
| 191 | layer07.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 7033792 |
| 192 | layer07.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 7151296 |
| 193 | layer07.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 7170880 |
| 194 | layer07.q_taps | FP16 |  |  | 3x576 | 3456 | 7196992 |
| 195 | layer07.k_taps | FP16 |  |  | 3x96 | 576 | 7200448 |
| 196 | layer07.v_taps | FP16 |  |  | 3x128 | 768 | 7201024 |
| 197 | layer07.q_norm | FP16 |  |  | 48 | 96 | 7201792 |
| 198 | layer07.k_norm | FP16 |  |  | 48 | 96 | 7201920 |
| 199 | layer07.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 7202048 |
| 200 | layer07.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 7358720 |
| 201 | layer07.post_norm | FP16 |  |  | 768 | 1536 | 7515392 |
| 202 | layer07.attn_gate | FP16 |  |  | 1 | 2 | 7516928 |
| 203 | layer07.pre_hada | FP16 |  |  | 768 | 1536 | 7516992 |
| 204 | layer07.d1 | FP16 |  |  | 1024 | 2048 | 7518528 |
| 205 | layer07.d2 | FP16 |  |  | 1024 | 2048 | 7520576 |
| 206 | layer07.b2 | FP16 |  |  | 1024 | 2048 | 7522624 |
| 207 | layer07.d3 | FP16 |  |  | 1024 | 2048 | 7524672 |
| 208 | layer07.d4 | FP16 |  |  | 1024 | 2048 | 7526720 |
| 209 | layer07.w1a | FP16 |  |  | 32x32 | 2048 | 7528768 |
| 210 | layer07.w1b | FP16 |  |  | 32x32 | 2048 | 7530816 |
| 211 | layer07.w2a | FP16 |  |  | 32x32 | 2048 | 7532864 |
| 212 | layer07.w2b | FP16 |  |  | 32x32 | 2048 | 7534912 |
| 213 | layer07.w3a | FP16 |  |  | 32x32 | 2048 | 7536960 |
| 214 | layer07.w3b | FP16 |  |  | 32x32 | 2048 | 7539008 |
| 215 | layer07.cond_v | FP16 |  |  | 768x8 | 12288 | 7541056 |
| 216 | layer07.cond_u | FP16 |  |  | 8x1024 | 16384 | 7553344 |
| 217 | layer08.norm_in | FP16 |  |  | 768 | 1536 | 7569728 |
| 218 | layer08.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 7571264 |
| 219 | layer08.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 7688768 |
| 220 | layer08.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 7708352 |
| 221 | layer08.q_taps | FP16 |  |  | 3x576 | 3456 | 7734464 |
| 222 | layer08.k_taps | FP16 |  |  | 3x96 | 576 | 7737920 |
| 223 | layer08.v_taps | FP16 |  |  | 3x128 | 768 | 7738496 |
| 224 | layer08.q_norm | FP16 |  |  | 48 | 96 | 7739264 |
| 225 | layer08.k_norm | FP16 |  |  | 48 | 96 | 7739392 |
| 226 | layer08.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 7739520 |
| 227 | layer08.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 7896192 |
| 228 | layer08.post_norm | FP16 |  |  | 768 | 1536 | 8052864 |
| 229 | layer08.attn_gate | FP16 |  |  | 1 | 2 | 8054400 |
| 230 | layer08.pre_hada | FP16 |  |  | 768 | 1536 | 8054464 |
| 231 | layer08.d1 | FP16 |  |  | 1024 | 2048 | 8056000 |
| 232 | layer08.d2 | FP16 |  |  | 1024 | 2048 | 8058048 |
| 233 | layer08.b2 | FP16 |  |  | 1024 | 2048 | 8060096 |
| 234 | layer08.d3 | FP16 |  |  | 1024 | 2048 | 8062144 |
| 235 | layer08.d4 | FP16 |  |  | 1024 | 2048 | 8064192 |
| 236 | layer08.w1a | FP16 |  |  | 32x32 | 2048 | 8066240 |
| 237 | layer08.w1b | FP16 |  |  | 32x32 | 2048 | 8068288 |
| 238 | layer08.w2a | FP16 |  |  | 32x32 | 2048 | 8070336 |
| 239 | layer08.w2b | FP16 |  |  | 32x32 | 2048 | 8072384 |
| 240 | layer08.w3a | FP16 |  |  | 32x32 | 2048 | 8074432 |
| 241 | layer08.w3b | FP16 |  |  | 32x32 | 2048 | 8076480 |
| 242 | layer08.cond_v | FP16 |  |  | 768x8 | 12288 | 8078528 |
| 243 | layer08.cond_u | FP16 |  |  | 8x1024 | 16384 | 8090816 |
| 244 | layer09.norm_in | FP16 |  |  | 768 | 1536 | 8107200 |
| 245 | layer09.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 8108736 |
| 246 | layer09.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 8226240 |
| 247 | layer09.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 8245824 |
| 248 | layer09.q_taps | FP16 |  |  | 3x576 | 3456 | 8271936 |
| 249 | layer09.k_taps | FP16 |  |  | 3x96 | 576 | 8275392 |
| 250 | layer09.v_taps | FP16 |  |  | 3x128 | 768 | 8275968 |
| 251 | layer09.q_norm | FP16 |  |  | 48 | 96 | 8276736 |
| 252 | layer09.k_norm | FP16 |  |  | 48 | 96 | 8276864 |
| 253 | layer09.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 8276992 |
| 254 | layer09.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 8433664 |
| 255 | layer09.post_norm | FP16 |  |  | 768 | 1536 | 8590336 |
| 256 | layer09.attn_gate | FP16 |  |  | 1 | 2 | 8591872 |
| 257 | layer09.pre_hada | FP16 |  |  | 768 | 1536 | 8591936 |
| 258 | layer09.d1 | FP16 |  |  | 1024 | 2048 | 8593472 |
| 259 | layer09.d2 | FP16 |  |  | 1024 | 2048 | 8595520 |
| 260 | layer09.b2 | FP16 |  |  | 1024 | 2048 | 8597568 |
| 261 | layer09.d3 | FP16 |  |  | 1024 | 2048 | 8599616 |
| 262 | layer09.d4 | FP16 |  |  | 1024 | 2048 | 8601664 |
| 263 | layer09.w1a | FP16 |  |  | 32x32 | 2048 | 8603712 |
| 264 | layer09.w1b | FP16 |  |  | 32x32 | 2048 | 8605760 |
| 265 | layer09.w2a | FP16 |  |  | 32x32 | 2048 | 8607808 |
| 266 | layer09.w2b | FP16 |  |  | 32x32 | 2048 | 8609856 |
| 267 | layer09.w3a | FP16 |  |  | 32x32 | 2048 | 8611904 |
| 268 | layer09.w3b | FP16 |  |  | 32x32 | 2048 | 8613952 |
| 269 | layer09.cond_v | FP16 |  |  | 768x8 | 12288 | 8616000 |
| 270 | layer09.cond_u | FP16 |  |  | 8x1024 | 16384 | 8628288 |
| 271 | layer10.norm_in | FP16 |  |  | 768 | 1536 | 8644672 |
| 272 | layer10.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 8646208 |
| 273 | layer10.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 8763712 |
| 274 | layer10.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 8783296 |
| 275 | layer10.q_taps | FP16 |  |  | 3x576 | 3456 | 8809408 |
| 276 | layer10.k_taps | FP16 |  |  | 3x96 | 576 | 8812864 |
| 277 | layer10.v_taps | FP16 |  |  | 3x128 | 768 | 8813440 |
| 278 | layer10.q_norm | FP16 |  |  | 48 | 96 | 8814208 |
| 279 | layer10.k_norm | FP16 |  |  | 48 | 96 | 8814336 |
| 280 | layer10.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 8814464 |
| 281 | layer10.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 8971136 |
| 282 | layer10.post_norm | FP16 |  |  | 768 | 1536 | 9127808 |
| 283 | layer10.attn_gate | FP16 |  |  | 1 | 2 | 9129344 |
| 284 | layer10.pre_hada | FP16 |  |  | 768 | 1536 | 9129408 |
| 285 | layer10.d1 | FP16 |  |  | 1024 | 2048 | 9130944 |
| 286 | layer10.d2 | FP16 |  |  | 1024 | 2048 | 9132992 |
| 287 | layer10.b2 | FP16 |  |  | 1024 | 2048 | 9135040 |
| 288 | layer10.d3 | FP16 |  |  | 1024 | 2048 | 9137088 |
| 289 | layer10.d4 | FP16 |  |  | 1024 | 2048 | 9139136 |
| 290 | layer10.w1a | FP16 |  |  | 32x32 | 2048 | 9141184 |
| 291 | layer10.w1b | FP16 |  |  | 32x32 | 2048 | 9143232 |
| 292 | layer10.w2a | FP16 |  |  | 32x32 | 2048 | 9145280 |
| 293 | layer10.w2b | FP16 |  |  | 32x32 | 2048 | 9147328 |
| 294 | layer10.w3a | FP16 |  |  | 32x32 | 2048 | 9149376 |
| 295 | layer10.w3b | FP16 |  |  | 32x32 | 2048 | 9151424 |
| 296 | layer10.cond_v | FP16 |  |  | 768x8 | 12288 | 9153472 |
| 297 | layer10.cond_u | FP16 |  |  | 8x1024 | 16384 | 9165760 |
| 298 | layer11.norm_in | FP16 |  |  | 768 | 1536 | 9182144 |
| 299 | layer11.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 9183680 |
| 300 | layer11.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 9301184 |
| 301 | layer11.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 9320768 |
| 302 | layer11.q_taps | FP16 |  |  | 3x576 | 3456 | 9346880 |
| 303 | layer11.k_taps | FP16 |  |  | 3x96 | 576 | 9350336 |
| 304 | layer11.v_taps | FP16 |  |  | 3x128 | 768 | 9350912 |
| 305 | layer11.q_norm | FP16 |  |  | 48 | 96 | 9351680 |
| 306 | layer11.k_norm | FP16 |  |  | 48 | 96 | 9351808 |
| 307 | layer11.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 9351936 |
| 308 | layer11.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 9508608 |
| 309 | layer11.post_norm | FP16 |  |  | 768 | 1536 | 9665280 |
| 310 | layer11.attn_gate | FP16 |  |  | 1 | 2 | 9666816 |
| 311 | layer11.pre_hada | FP16 |  |  | 768 | 1536 | 9666880 |
| 312 | layer11.d1 | FP16 |  |  | 1024 | 2048 | 9668416 |
| 313 | layer11.d2 | FP16 |  |  | 1024 | 2048 | 9670464 |
| 314 | layer11.b2 | FP16 |  |  | 1024 | 2048 | 9672512 |
| 315 | layer11.d3 | FP16 |  |  | 1024 | 2048 | 9674560 |
| 316 | layer11.d4 | FP16 |  |  | 1024 | 2048 | 9676608 |
| 317 | layer11.w1a | FP16 |  |  | 32x32 | 2048 | 9678656 |
| 318 | layer11.w1b | FP16 |  |  | 32x32 | 2048 | 9680704 |
| 319 | layer11.w2a | FP16 |  |  | 32x32 | 2048 | 9682752 |
| 320 | layer11.w2b | FP16 |  |  | 32x32 | 2048 | 9684800 |
| 321 | layer11.w3a | FP16 |  |  | 32x32 | 2048 | 9686848 |
| 322 | layer11.w3b | FP16 |  |  | 32x32 | 2048 | 9688896 |
| 323 | layer11.cond_v | FP16 |  |  | 768x8 | 12288 | 9690944 |
| 324 | layer11.cond_u | FP16 |  |  | 8x1024 | 16384 | 9703232 |
| 325 | layer12.norm_in | FP16 |  |  | 768 | 1536 | 9719616 |
| 326 | layer12.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 9721152 |
| 327 | layer12.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 9838656 |
| 328 | layer12.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 9858240 |
| 329 | layer12.q_taps | FP16 |  |  | 3x576 | 3456 | 9884352 |
| 330 | layer12.k_taps | FP16 |  |  | 3x96 | 576 | 9887808 |
| 331 | layer12.v_taps | FP16 |  |  | 3x128 | 768 | 9888384 |
| 332 | layer12.q_norm | FP16 |  |  | 48 | 96 | 9889152 |
| 333 | layer12.k_norm | FP16 |  |  | 48 | 96 | 9889280 |
| 334 | layer12.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 9889408 |
| 335 | layer12.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 10046080 |
| 336 | layer12.post_norm | FP16 |  |  | 768 | 1536 | 10202752 |
| 337 | layer12.attn_gate | FP16 |  |  | 1 | 2 | 10204288 |
| 338 | layer12.pre_hada | FP16 |  |  | 768 | 1536 | 10204352 |
| 339 | layer12.d1 | FP16 |  |  | 1024 | 2048 | 10205888 |
| 340 | layer12.d2 | FP16 |  |  | 1024 | 2048 | 10207936 |
| 341 | layer12.b2 | FP16 |  |  | 1024 | 2048 | 10209984 |
| 342 | layer12.d3 | FP16 |  |  | 1024 | 2048 | 10212032 |
| 343 | layer12.d4 | FP16 |  |  | 1024 | 2048 | 10214080 |
| 344 | layer12.w1a | FP16 |  |  | 32x32 | 2048 | 10216128 |
| 345 | layer12.w1b | FP16 |  |  | 32x32 | 2048 | 10218176 |
| 346 | layer12.w2a | FP16 |  |  | 32x32 | 2048 | 10220224 |
| 347 | layer12.w2b | FP16 |  |  | 32x32 | 2048 | 10222272 |
| 348 | layer12.w3a | FP16 |  |  | 32x32 | 2048 | 10224320 |
| 349 | layer12.w3b | FP16 |  |  | 32x32 | 2048 | 10226368 |
| 350 | layer12.cond_v | FP16 |  |  | 768x8 | 12288 | 10228416 |
| 351 | layer12.cond_u | FP16 |  |  | 8x1024 | 16384 | 10240704 |
| 352 | layer13.norm_in | FP16 |  |  | 768 | 1536 | 10257088 |
| 353 | layer13.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 10258624 |
| 354 | layer13.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 10376128 |
| 355 | layer13.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 10395712 |
| 356 | layer13.q_taps | FP16 |  |  | 3x576 | 3456 | 10421824 |
| 357 | layer13.k_taps | FP16 |  |  | 3x96 | 576 | 10425280 |
| 358 | layer13.v_taps | FP16 |  |  | 3x128 | 768 | 10425856 |
| 359 | layer13.q_norm | FP16 |  |  | 48 | 96 | 10426624 |
| 360 | layer13.k_norm | FP16 |  |  | 48 | 96 | 10426752 |
| 361 | layer13.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 10426880 |
| 362 | layer13.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 10583552 |
| 363 | layer13.post_norm | FP16 |  |  | 768 | 1536 | 10740224 |
| 364 | layer13.attn_gate | FP16 |  |  | 1 | 2 | 10741760 |
| 365 | layer13.pre_hada | FP16 |  |  | 768 | 1536 | 10741824 |
| 366 | layer13.d1 | FP16 |  |  | 1024 | 2048 | 10743360 |
| 367 | layer13.d2 | FP16 |  |  | 1024 | 2048 | 10745408 |
| 368 | layer13.b2 | FP16 |  |  | 1024 | 2048 | 10747456 |
| 369 | layer13.d3 | FP16 |  |  | 1024 | 2048 | 10749504 |
| 370 | layer13.d4 | FP16 |  |  | 1024 | 2048 | 10751552 |
| 371 | layer13.w1a | FP16 |  |  | 32x32 | 2048 | 10753600 |
| 372 | layer13.w1b | FP16 |  |  | 32x32 | 2048 | 10755648 |
| 373 | layer13.w2a | FP16 |  |  | 32x32 | 2048 | 10757696 |
| 374 | layer13.w2b | FP16 |  |  | 32x32 | 2048 | 10759744 |
| 375 | layer13.w3a | FP16 |  |  | 32x32 | 2048 | 10761792 |
| 376 | layer13.w3b | FP16 |  |  | 32x32 | 2048 | 10763840 |
| 377 | layer13.cond_v | FP16 |  |  | 768x8 | 12288 | 10765888 |
| 378 | layer13.cond_u | FP16 |  |  | 8x1024 | 16384 | 10778176 |
| 379 | layer14.norm_in | FP16 |  |  | 768 | 1536 | 10794560 |
| 380 | layer14.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 10796096 |
| 381 | layer14.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 10913600 |
| 382 | layer14.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 10933184 |
| 383 | layer14.q_taps | FP16 |  |  | 3x576 | 3456 | 10959296 |
| 384 | layer14.k_taps | FP16 |  |  | 3x96 | 576 | 10962752 |
| 385 | layer14.v_taps | FP16 |  |  | 3x128 | 768 | 10963328 |
| 386 | layer14.q_norm | FP16 |  |  | 48 | 96 | 10964096 |
| 387 | layer14.k_norm | FP16 |  |  | 48 | 96 | 10964224 |
| 388 | layer14.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 10964352 |
| 389 | layer14.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 11121024 |
| 390 | layer14.post_norm | FP16 |  |  | 768 | 1536 | 11277696 |
| 391 | layer14.attn_gate | FP16 |  |  | 1 | 2 | 11279232 |
| 392 | layer14.pre_hada | FP16 |  |  | 768 | 1536 | 11279296 |
| 393 | layer14.d1 | FP16 |  |  | 1024 | 2048 | 11280832 |
| 394 | layer14.d2 | FP16 |  |  | 1024 | 2048 | 11282880 |
| 395 | layer14.b2 | FP16 |  |  | 1024 | 2048 | 11284928 |
| 396 | layer14.d3 | FP16 |  |  | 1024 | 2048 | 11286976 |
| 397 | layer14.d4 | FP16 |  |  | 1024 | 2048 | 11289024 |
| 398 | layer14.w1a | FP16 |  |  | 32x32 | 2048 | 11291072 |
| 399 | layer14.w1b | FP16 |  |  | 32x32 | 2048 | 11293120 |
| 400 | layer14.w2a | FP16 |  |  | 32x32 | 2048 | 11295168 |
| 401 | layer14.w2b | FP16 |  |  | 32x32 | 2048 | 11297216 |
| 402 | layer14.w3a | FP16 |  |  | 32x32 | 2048 | 11299264 |
| 403 | layer14.w3b | FP16 |  |  | 32x32 | 2048 | 11301312 |
| 404 | layer14.cond_v | FP16 |  |  | 768x8 | 12288 | 11303360 |
| 405 | layer14.cond_u | FP16 |  |  | 8x1024 | 16384 | 11315648 |
| 406 | layer15.norm_in | FP16 |  |  | 768 | 1536 | 11332032 |
| 407 | layer15.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 11333568 |
| 408 | layer15.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 11451072 |
| 409 | layer15.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 11470656 |
| 410 | layer15.q_taps | FP16 |  |  | 3x576 | 3456 | 11496768 |
| 411 | layer15.k_taps | FP16 |  |  | 3x96 | 576 | 11500224 |
| 412 | layer15.v_taps | FP16 |  |  | 3x128 | 768 | 11500800 |
| 413 | layer15.q_norm | FP16 |  |  | 48 | 96 | 11501568 |
| 414 | layer15.k_norm | FP16 |  |  | 48 | 96 | 11501696 |
| 415 | layer15.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 11501824 |
| 416 | layer15.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 11658496 |
| 417 | layer15.post_norm | FP16 |  |  | 768 | 1536 | 11815168 |
| 418 | layer15.attn_gate | FP16 |  |  | 1 | 2 | 11816704 |
| 419 | layer15.pre_hada | FP16 |  |  | 768 | 1536 | 11816768 |
| 420 | layer15.d1 | FP16 |  |  | 1024 | 2048 | 11818304 |
| 421 | layer15.d2 | FP16 |  |  | 1024 | 2048 | 11820352 |
| 422 | layer15.b2 | FP16 |  |  | 1024 | 2048 | 11822400 |
| 423 | layer15.d3 | FP16 |  |  | 1024 | 2048 | 11824448 |
| 424 | layer15.d4 | FP16 |  |  | 1024 | 2048 | 11826496 |
| 425 | layer15.w1a | FP16 |  |  | 32x32 | 2048 | 11828544 |
| 426 | layer15.w1b | FP16 |  |  | 32x32 | 2048 | 11830592 |
| 427 | layer15.w2a | FP16 |  |  | 32x32 | 2048 | 11832640 |
| 428 | layer15.w2b | FP16 |  |  | 32x32 | 2048 | 11834688 |
| 429 | layer15.w3a | FP16 |  |  | 32x32 | 2048 | 11836736 |
| 430 | layer15.w3b | FP16 |  |  | 32x32 | 2048 | 11838784 |
| 431 | layer15.cond_v | FP16 |  |  | 768x8 | 12288 | 11840832 |
| 432 | layer15.cond_u | FP16 |  |  | 8x1024 | 16384 | 11853120 |
| 433 | layer16.norm_in | FP16 |  |  | 768 | 1536 | 11869504 |
| 434 | layer16.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 11871040 |
| 435 | layer16.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 11988544 |
| 436 | layer16.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 12008128 |
| 437 | layer16.q_taps | FP16 |  |  | 3x576 | 3456 | 12034240 |
| 438 | layer16.k_taps | FP16 |  |  | 3x96 | 576 | 12037696 |
| 439 | layer16.v_taps | FP16 |  |  | 3x128 | 768 | 12038272 |
| 440 | layer16.q_norm | FP16 |  |  | 48 | 96 | 12039040 |
| 441 | layer16.k_norm | FP16 |  |  | 48 | 96 | 12039168 |
| 442 | layer16.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 12039296 |
| 443 | layer16.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 12195968 |
| 444 | layer16.post_norm | FP16 |  |  | 768 | 1536 | 12352640 |
| 445 | layer16.attn_gate | FP16 |  |  | 1 | 2 | 12354176 |
| 446 | layer16.pre_hada | FP16 |  |  | 768 | 1536 | 12354240 |
| 447 | layer16.d1 | FP16 |  |  | 1024 | 2048 | 12355776 |
| 448 | layer16.d2 | FP16 |  |  | 1024 | 2048 | 12357824 |
| 449 | layer16.b2 | FP16 |  |  | 1024 | 2048 | 12359872 |
| 450 | layer16.d3 | FP16 |  |  | 1024 | 2048 | 12361920 |
| 451 | layer16.d4 | FP16 |  |  | 1024 | 2048 | 12363968 |
| 452 | layer16.w1a | FP16 |  |  | 32x32 | 2048 | 12366016 |
| 453 | layer16.w1b | FP16 |  |  | 32x32 | 2048 | 12368064 |
| 454 | layer16.w2a | FP16 |  |  | 32x32 | 2048 | 12370112 |
| 455 | layer16.w2b | FP16 |  |  | 32x32 | 2048 | 12372160 |
| 456 | layer16.w3a | FP16 |  |  | 32x32 | 2048 | 12374208 |
| 457 | layer16.w3b | FP16 |  |  | 32x32 | 2048 | 12376256 |
| 458 | layer16.cond_v | FP16 |  |  | 768x8 | 12288 | 12378304 |
| 459 | layer16.cond_u | FP16 |  |  | 8x1024 | 16384 | 12390592 |
| 460 | layer17.norm_in | FP16 |  |  | 768 | 1536 | 12406976 |
| 461 | layer17.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 12408512 |
| 462 | layer17.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 12526016 |
| 463 | layer17.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 12545600 |
| 464 | layer17.q_taps | FP16 |  |  | 3x576 | 3456 | 12571712 |
| 465 | layer17.k_taps | FP16 |  |  | 3x96 | 576 | 12575168 |
| 466 | layer17.v_taps | FP16 |  |  | 3x128 | 768 | 12575744 |
| 467 | layer17.q_norm | FP16 |  |  | 48 | 96 | 12576512 |
| 468 | layer17.k_norm | FP16 |  |  | 48 | 96 | 12576640 |
| 469 | layer17.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 12576768 |
| 470 | layer17.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 12733440 |
| 471 | layer17.post_norm | FP16 |  |  | 768 | 1536 | 12890112 |
| 472 | layer17.attn_gate | FP16 |  |  | 1 | 2 | 12891648 |
| 473 | layer17.pre_hada | FP16 |  |  | 768 | 1536 | 12891712 |
| 474 | layer17.d1 | FP16 |  |  | 1024 | 2048 | 12893248 |
| 475 | layer17.d2 | FP16 |  |  | 1024 | 2048 | 12895296 |
| 476 | layer17.b2 | FP16 |  |  | 1024 | 2048 | 12897344 |
| 477 | layer17.d3 | FP16 |  |  | 1024 | 2048 | 12899392 |
| 478 | layer17.d4 | FP16 |  |  | 1024 | 2048 | 12901440 |
| 479 | layer17.w1a | FP16 |  |  | 32x32 | 2048 | 12903488 |
| 480 | layer17.w1b | FP16 |  |  | 32x32 | 2048 | 12905536 |
| 481 | layer17.w2a | FP16 |  |  | 32x32 | 2048 | 12907584 |
| 482 | layer17.w2b | FP16 |  |  | 32x32 | 2048 | 12909632 |
| 483 | layer17.w3a | FP16 |  |  | 32x32 | 2048 | 12911680 |
| 484 | layer17.w3b | FP16 |  |  | 32x32 | 2048 | 12913728 |
| 485 | layer17.cond_v | FP16 |  |  | 768x8 | 12288 | 12915776 |
| 486 | layer17.cond_u | FP16 |  |  | 8x1024 | 16384 | 12928064 |
| 487 | layer18.norm_in | FP16 |  |  | 768 | 1536 | 12944448 |
| 488 | layer18.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 12945984 |
| 489 | layer18.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 13063488 |
| 490 | layer18.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 13083072 |
| 491 | layer18.q_taps | FP16 |  |  | 3x576 | 3456 | 13109184 |
| 492 | layer18.k_taps | FP16 |  |  | 3x96 | 576 | 13112640 |
| 493 | layer18.v_taps | FP16 |  |  | 3x128 | 768 | 13113216 |
| 494 | layer18.q_norm | FP16 |  |  | 48 | 96 | 13113984 |
| 495 | layer18.k_norm | FP16 |  |  | 48 | 96 | 13114112 |
| 496 | layer18.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 13114240 |
| 497 | layer18.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 13270912 |
| 498 | layer18.post_norm | FP16 |  |  | 768 | 1536 | 13427584 |
| 499 | layer18.attn_gate | FP16 |  |  | 1 | 2 | 13429120 |
| 500 | layer18.pre_hada | FP16 |  |  | 768 | 1536 | 13429184 |
| 501 | layer18.d1 | FP16 |  |  | 1024 | 2048 | 13430720 |
| 502 | layer18.d2 | FP16 |  |  | 1024 | 2048 | 13432768 |
| 503 | layer18.b2 | FP16 |  |  | 1024 | 2048 | 13434816 |
| 504 | layer18.d3 | FP16 |  |  | 1024 | 2048 | 13436864 |
| 505 | layer18.d4 | FP16 |  |  | 1024 | 2048 | 13438912 |
| 506 | layer18.w1a | FP16 |  |  | 32x32 | 2048 | 13440960 |
| 507 | layer18.w1b | FP16 |  |  | 32x32 | 2048 | 13443008 |
| 508 | layer18.w2a | FP16 |  |  | 32x32 | 2048 | 13445056 |
| 509 | layer18.w2b | FP16 |  |  | 32x32 | 2048 | 13447104 |
| 510 | layer18.w3a | FP16 |  |  | 32x32 | 2048 | 13449152 |
| 511 | layer18.w3b | FP16 |  |  | 32x32 | 2048 | 13451200 |
| 512 | layer18.cond_v | FP16 |  |  | 768x8 | 12288 | 13453248 |
| 513 | layer18.cond_u | FP16 |  |  | 8x1024 | 16384 | 13465536 |
| 514 | layer19.norm_in | FP16 |  |  | 768 | 1536 | 13481920 |
| 515 | layer19.q_proj | CQ | 2 | 128 | 576x768 | 117504 | 13483456 |
| 516 | layer19.k_proj | CQ | 2 | 128 | 96x768 | 19584 | 13600960 |
| 517 | layer19.v_proj | CQ | 2 | 128 | 128x768 | 26112 | 13620544 |
| 518 | layer19.q_taps | FP16 |  |  | 3x576 | 3456 | 13646656 |
| 519 | layer19.k_taps | FP16 |  |  | 3x96 | 576 | 13650112 |
| 520 | layer19.v_taps | FP16 |  |  | 3x128 | 768 | 13650688 |
| 521 | layer19.q_norm | FP16 |  |  | 48 | 96 | 13651456 |
| 522 | layer19.k_norm | FP16 |  |  | 48 | 96 | 13651584 |
| 523 | layer19.gate_proj | CQ | 2 | 128 | 768x768 | 156672 | 13651712 |
| 524 | layer19.out_proj | CQ | 2 | 128 | 768x768 | 156672 | 13808384 |
| 525 | layer19.post_norm | FP16 |  |  | 768 | 1536 | 13965056 |
| 526 | layer19.attn_gate | FP16 |  |  | 1 | 2 | 13966592 |
| 527 | layer19.pre_hada | FP16 |  |  | 768 | 1536 | 13966656 |
| 528 | layer19.d1 | FP16 |  |  | 1024 | 2048 | 13968192 |
| 529 | layer19.d2 | FP16 |  |  | 1024 | 2048 | 13970240 |
| 530 | layer19.b2 | FP16 |  |  | 1024 | 2048 | 13972288 |
| 531 | layer19.d3 | FP16 |  |  | 1024 | 2048 | 13974336 |
| 532 | layer19.d4 | FP16 |  |  | 1024 | 2048 | 13976384 |
| 533 | layer19.w1a | FP16 |  |  | 32x32 | 2048 | 13978432 |
| 534 | layer19.w1b | FP16 |  |  | 32x32 | 2048 | 13980480 |
| 535 | layer19.w2a | FP16 |  |  | 32x32 | 2048 | 13982528 |
| 536 | layer19.w2b | FP16 |  |  | 32x32 | 2048 | 13984576 |
| 537 | layer19.w3a | FP16 |  |  | 32x32 | 2048 | 13986624 |
| 538 | layer19.w3b | FP16 |  |  | 32x32 | 2048 | 13988672 |
| 539 | layer19.cond_v | FP16 |  |  | 768x8 | 12288 | 13990720 |
| 540 | layer19.cond_u | FP16 |  |  | 8x1024 | 16384 | 14003008 |
| 541 | mhc_a_pre | FP16 |  |  | 20 | 40 | 14019392 |
| 542 | mhc_a_post | FP16 |  |  | 20 | 40 | 14019456 |
| 543 | mhc_a_res | FP16 |  |  | 20 | 40 | 14019520 |
| 544 | mhc_b_pre | FP16 |  |  | 20x4 | 160 | 14019584 |
| 545 | mhc_b_post | FP16 |  |  | 20x4 | 160 | 14019776 |
| 546 | mhc_b_res | FP16 |  |  | 20x4x4 | 640 | 14019968 |
| 547 | mhc_phi_pre | CQ | 4 | 128 | 80x3072 | 126720 | 14020608 |
| 548 | mhc_phi_post | CQ | 4 | 128 | 80x3072 | 126720 | 14147328 |
| 549 | mhc_phi_res | CQ | 4 | 128 | 320x3072 | 506880 | 14274048 |
| 550 | hada_p1 | FP32 |  |  | 1024 | 4096 | 14780928 |
| 551 | hada_p2 | FP32 |  |  | 1024 | 4096 | 14785024 |
| 552 | engram0.tables | CQ | 2 | 128 | 110592x128 | 3760128 | 14789120 |
| 553 | engram0.key_proj | CQ | 2 | 128 | 768x768 | 156672 | 18549248 |
| 554 | engram0.value_proj | CQ | 2 | 128 | 768x768 | 156672 | 18705920 |
| 555 | engram0.taps | FP16 |  |  | 4x768 | 6144 | 18862592 |
| 556 | engram1.tables | CQ | 2 | 128 | 110592x128 | 3760128 | 18868736 |
| 557 | engram1.key_proj | CQ | 2 | 128 | 768x768 | 156672 | 22628864 |
| 558 | engram1.value_proj | CQ | 2 | 128 | 768x768 | 156672 | 22785536 |
| 559 | engram1.taps | FP16 |  |  | 4x768 | 6144 | 22942208 |
| 560 | engram2.tables | CQ | 2 | 128 | 110592x128 | 3760128 | 22948352 |
| 561 | engram2.key_proj | CQ | 2 | 128 | 768x768 | 156672 | 26708480 |
| 562 | engram2.value_proj | CQ | 2 | 128 | 768x768 | 156672 | 26865152 |
| 563 | engram2.taps | FP16 |  |  | 4x768 | 6144 | 27021824 |
| 564 | engram3.tables | CQ | 2 | 128 | 110592x128 | 3760128 | 27027968 |
| 565 | engram3.key_proj | CQ | 2 | 128 | 768x768 | 156672 | 30788096 |
| 566 | engram3.value_proj | CQ | 2 | 128 | 768x768 | 156672 | 30944768 |
| 567 | engram3.taps | FP16 |  |  | 4x768 | 6144 | 31101440 |
| 568 | engram4.tables | CQ | 2 | 128 | 110592x128 | 3760128 | 31107584 |
| 569 | engram4.key_proj | CQ | 2 | 128 | 768x768 | 156672 | 34867712 |
| 570 | engram4.value_proj | CQ | 2 | 128 | 768x768 | 156672 | 35024384 |
| 571 | engram4.taps | FP16 |  |  | 4x768 | 6144 | 35181056 |
| 572 | final_norm | FP16 |  |  | 768 | 1536 | 35187200 |
| 573 | unlabelled.head#0 | FP16 |  |  | 1 | 2 | 35188736 |
| 574 | unlabelled.head#1 | CQ | 4 | 128 | 84x768 | 33264 | 35188800 |
| 575 | unlabelled.head#2 | FP16 |  |  | 21x4 | 168 | 35222080 |
| 576 | unlabelled.head#3 | CQ | 4 | 128 | 4x768 | 1584 | 35222272 |
| 577 | unlabelled.head#4 | FP16 |  |  | 4x21x4 | 672 | 35223872 |
| 578 | unlabelled.head#5 | CQ | 4 | 128 | 1x3072 | 1584 | 35224576 |
| 579 | unlabelled.head#6 | FP16 |  |  | 1 | 2 | 35226176 |
| 580 | tokenizer | RAW |  |  |  | 109140 | 35226240 |

### TUNED models/needle3-tuned.cact

file size 63437076 B; num_tensors 574; header 196 B; codebook 112 B; directory ends at 25564; sum of stored nbytes 63408820 B; overlapping blobs 0; kv_window 256; kv_bits 8; geometry {'vocab': 8192, 'out_vocab': 8192, 'd_model': 768, 'num_heads': 12, 'num_kv_heads': 2, 'num_layers': 20, 'qkv_conv_taps': 3, 'engram_sites': 5}

| # | name | dtype | bits | group | shape | stored bytes | offset |
|---|---|---|---|---|---|---|---|
| 0 | embedding | CQ | 4 | 128 | 8192x768 | 3244032 | 25600 |
| 1 | layer00.norm_in | FP16 |  |  | 768 | 1536 | 3269632 |
| 2 | layer00.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 3271168 |
| 3 | layer00.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 3499264 |
| 4 | layer00.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 3537280 |
| 5 | layer00.q_taps | FP16 |  |  | 3x576 | 3456 | 3587968 |
| 6 | layer00.k_taps | FP16 |  |  | 3x96 | 576 | 3591424 |
| 7 | layer00.v_taps | FP16 |  |  | 3x128 | 768 | 3592000 |
| 8 | layer00.q_norm | FP16 |  |  | 48 | 96 | 3592768 |
| 9 | layer00.k_norm | FP16 |  |  | 48 | 96 | 3592896 |
| 10 | layer00.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 3593024 |
| 11 | layer00.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 3897152 |
| 12 | layer00.post_norm | FP16 |  |  | 768 | 1536 | 4201280 |
| 13 | layer00.attn_gate | FP16 |  |  | 1 | 2 | 4202816 |
| 14 | layer00.pre_hada | FP16 |  |  | 768 | 1536 | 4202880 |
| 15 | layer00.d1 | FP16 |  |  | 1024 | 2048 | 4204416 |
| 16 | layer00.d2 | FP16 |  |  | 1024 | 2048 | 4206464 |
| 17 | layer00.b2 | FP16 |  |  | 1024 | 2048 | 4208512 |
| 18 | layer00.d3 | FP16 |  |  | 1024 | 2048 | 4210560 |
| 19 | layer00.d4 | FP16 |  |  | 1024 | 2048 | 4212608 |
| 20 | layer00.w1a | FP16 |  |  | 32x32 | 2048 | 4214656 |
| 21 | layer00.w1b | FP16 |  |  | 32x32 | 2048 | 4216704 |
| 22 | layer00.w2a | FP16 |  |  | 32x32 | 2048 | 4218752 |
| 23 | layer00.w2b | FP16 |  |  | 32x32 | 2048 | 4220800 |
| 24 | layer00.w3a | FP16 |  |  | 32x32 | 2048 | 4222848 |
| 25 | layer00.w3b | FP16 |  |  | 32x32 | 2048 | 4224896 |
| 26 | layer00.cond_v | FP16 |  |  | 768x8 | 12288 | 4226944 |
| 27 | layer00.cond_u | FP16 |  |  | 8x1024 | 16384 | 4239232 |
| 28 | layer01.norm_in | FP16 |  |  | 768 | 1536 | 4255616 |
| 29 | layer01.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 4257152 |
| 30 | layer01.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 4485248 |
| 31 | layer01.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 4523264 |
| 32 | layer01.q_taps | FP16 |  |  | 3x576 | 3456 | 4573952 |
| 33 | layer01.k_taps | FP16 |  |  | 3x96 | 576 | 4577408 |
| 34 | layer01.v_taps | FP16 |  |  | 3x128 | 768 | 4577984 |
| 35 | layer01.q_norm | FP16 |  |  | 48 | 96 | 4578752 |
| 36 | layer01.k_norm | FP16 |  |  | 48 | 96 | 4578880 |
| 37 | layer01.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 4579008 |
| 38 | layer01.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 4883136 |
| 39 | layer01.post_norm | FP16 |  |  | 768 | 1536 | 5187264 |
| 40 | layer01.attn_gate | FP16 |  |  | 1 | 2 | 5188800 |
| 41 | layer01.pre_hada | FP16 |  |  | 768 | 1536 | 5188864 |
| 42 | layer01.d1 | FP16 |  |  | 1024 | 2048 | 5190400 |
| 43 | layer01.d2 | FP16 |  |  | 1024 | 2048 | 5192448 |
| 44 | layer01.b2 | FP16 |  |  | 1024 | 2048 | 5194496 |
| 45 | layer01.d3 | FP16 |  |  | 1024 | 2048 | 5196544 |
| 46 | layer01.d4 | FP16 |  |  | 1024 | 2048 | 5198592 |
| 47 | layer01.w1a | FP16 |  |  | 32x32 | 2048 | 5200640 |
| 48 | layer01.w1b | FP16 |  |  | 32x32 | 2048 | 5202688 |
| 49 | layer01.w2a | FP16 |  |  | 32x32 | 2048 | 5204736 |
| 50 | layer01.w2b | FP16 |  |  | 32x32 | 2048 | 5206784 |
| 51 | layer01.w3a | FP16 |  |  | 32x32 | 2048 | 5208832 |
| 52 | layer01.w3b | FP16 |  |  | 32x32 | 2048 | 5210880 |
| 53 | layer01.cond_v | FP16 |  |  | 768x8 | 12288 | 5212928 |
| 54 | layer01.cond_u | FP16 |  |  | 8x1024 | 16384 | 5225216 |
| 55 | layer02.norm_in | FP16 |  |  | 768 | 1536 | 5241600 |
| 56 | layer02.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 5243136 |
| 57 | layer02.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 5471232 |
| 58 | layer02.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 5509248 |
| 59 | layer02.q_taps | FP16 |  |  | 3x576 | 3456 | 5559936 |
| 60 | layer02.k_taps | FP16 |  |  | 3x96 | 576 | 5563392 |
| 61 | layer02.v_taps | FP16 |  |  | 3x128 | 768 | 5563968 |
| 62 | layer02.q_norm | FP16 |  |  | 48 | 96 | 5564736 |
| 63 | layer02.k_norm | FP16 |  |  | 48 | 96 | 5564864 |
| 64 | layer02.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 5564992 |
| 65 | layer02.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 5869120 |
| 66 | layer02.post_norm | FP16 |  |  | 768 | 1536 | 6173248 |
| 67 | layer02.attn_gate | FP16 |  |  | 1 | 2 | 6174784 |
| 68 | layer02.pre_hada | FP16 |  |  | 768 | 1536 | 6174848 |
| 69 | layer02.d1 | FP16 |  |  | 1024 | 2048 | 6176384 |
| 70 | layer02.d2 | FP16 |  |  | 1024 | 2048 | 6178432 |
| 71 | layer02.b2 | FP16 |  |  | 1024 | 2048 | 6180480 |
| 72 | layer02.d3 | FP16 |  |  | 1024 | 2048 | 6182528 |
| 73 | layer02.d4 | FP16 |  |  | 1024 | 2048 | 6184576 |
| 74 | layer02.w1a | FP16 |  |  | 32x32 | 2048 | 6186624 |
| 75 | layer02.w1b | FP16 |  |  | 32x32 | 2048 | 6188672 |
| 76 | layer02.w2a | FP16 |  |  | 32x32 | 2048 | 6190720 |
| 77 | layer02.w2b | FP16 |  |  | 32x32 | 2048 | 6192768 |
| 78 | layer02.w3a | FP16 |  |  | 32x32 | 2048 | 6194816 |
| 79 | layer02.w3b | FP16 |  |  | 32x32 | 2048 | 6196864 |
| 80 | layer02.cond_v | FP16 |  |  | 768x8 | 12288 | 6198912 |
| 81 | layer02.cond_u | FP16 |  |  | 8x1024 | 16384 | 6211200 |
| 82 | layer03.norm_in | FP16 |  |  | 768 | 1536 | 6227584 |
| 83 | layer03.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 6229120 |
| 84 | layer03.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 6457216 |
| 85 | layer03.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 6495232 |
| 86 | layer03.q_taps | FP16 |  |  | 3x576 | 3456 | 6545920 |
| 87 | layer03.k_taps | FP16 |  |  | 3x96 | 576 | 6549376 |
| 88 | layer03.v_taps | FP16 |  |  | 3x128 | 768 | 6549952 |
| 89 | layer03.q_norm | FP16 |  |  | 48 | 96 | 6550720 |
| 90 | layer03.k_norm | FP16 |  |  | 48 | 96 | 6550848 |
| 91 | layer03.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 6550976 |
| 92 | layer03.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 6855104 |
| 93 | layer03.post_norm | FP16 |  |  | 768 | 1536 | 7159232 |
| 94 | layer03.attn_gate | FP16 |  |  | 1 | 2 | 7160768 |
| 95 | layer03.pre_hada | FP16 |  |  | 768 | 1536 | 7160832 |
| 96 | layer03.d1 | FP16 |  |  | 1024 | 2048 | 7162368 |
| 97 | layer03.d2 | FP16 |  |  | 1024 | 2048 | 7164416 |
| 98 | layer03.b2 | FP16 |  |  | 1024 | 2048 | 7166464 |
| 99 | layer03.d3 | FP16 |  |  | 1024 | 2048 | 7168512 |
| 100 | layer03.d4 | FP16 |  |  | 1024 | 2048 | 7170560 |
| 101 | layer03.w1a | FP16 |  |  | 32x32 | 2048 | 7172608 |
| 102 | layer03.w1b | FP16 |  |  | 32x32 | 2048 | 7174656 |
| 103 | layer03.w2a | FP16 |  |  | 32x32 | 2048 | 7176704 |
| 104 | layer03.w2b | FP16 |  |  | 32x32 | 2048 | 7178752 |
| 105 | layer03.w3a | FP16 |  |  | 32x32 | 2048 | 7180800 |
| 106 | layer03.w3b | FP16 |  |  | 32x32 | 2048 | 7182848 |
| 107 | layer03.cond_v | FP16 |  |  | 768x8 | 12288 | 7184896 |
| 108 | layer03.cond_u | FP16 |  |  | 8x1024 | 16384 | 7197184 |
| 109 | layer04.norm_in | FP16 |  |  | 768 | 1536 | 7213568 |
| 110 | layer04.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 7215104 |
| 111 | layer04.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 7443200 |
| 112 | layer04.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 7481216 |
| 113 | layer04.q_taps | FP16 |  |  | 3x576 | 3456 | 7531904 |
| 114 | layer04.k_taps | FP16 |  |  | 3x96 | 576 | 7535360 |
| 115 | layer04.v_taps | FP16 |  |  | 3x128 | 768 | 7535936 |
| 116 | layer04.q_norm | FP16 |  |  | 48 | 96 | 7536704 |
| 117 | layer04.k_norm | FP16 |  |  | 48 | 96 | 7536832 |
| 118 | layer04.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 7536960 |
| 119 | layer04.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 7841088 |
| 120 | layer04.post_norm | FP16 |  |  | 768 | 1536 | 8145216 |
| 121 | layer04.attn_gate | FP16 |  |  | 1 | 2 | 8146752 |
| 122 | layer04.pre_hada | FP16 |  |  | 768 | 1536 | 8146816 |
| 123 | layer04.d1 | FP16 |  |  | 1024 | 2048 | 8148352 |
| 124 | layer04.d2 | FP16 |  |  | 1024 | 2048 | 8150400 |
| 125 | layer04.b2 | FP16 |  |  | 1024 | 2048 | 8152448 |
| 126 | layer04.d3 | FP16 |  |  | 1024 | 2048 | 8154496 |
| 127 | layer04.d4 | FP16 |  |  | 1024 | 2048 | 8156544 |
| 128 | layer04.w1a | FP16 |  |  | 32x32 | 2048 | 8158592 |
| 129 | layer04.w1b | FP16 |  |  | 32x32 | 2048 | 8160640 |
| 130 | layer04.w2a | FP16 |  |  | 32x32 | 2048 | 8162688 |
| 131 | layer04.w2b | FP16 |  |  | 32x32 | 2048 | 8164736 |
| 132 | layer04.w3a | FP16 |  |  | 32x32 | 2048 | 8166784 |
| 133 | layer04.w3b | FP16 |  |  | 32x32 | 2048 | 8168832 |
| 134 | layer04.cond_v | FP16 |  |  | 768x8 | 12288 | 8170880 |
| 135 | layer04.cond_u | FP16 |  |  | 8x1024 | 16384 | 8183168 |
| 136 | layer05.norm_in | FP16 |  |  | 768 | 1536 | 8199552 |
| 137 | layer05.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 8201088 |
| 138 | layer05.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 8429184 |
| 139 | layer05.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 8467200 |
| 140 | layer05.q_taps | FP16 |  |  | 3x576 | 3456 | 8517888 |
| 141 | layer05.k_taps | FP16 |  |  | 3x96 | 576 | 8521344 |
| 142 | layer05.v_taps | FP16 |  |  | 3x128 | 768 | 8521920 |
| 143 | layer05.q_norm | FP16 |  |  | 48 | 96 | 8522688 |
| 144 | layer05.k_norm | FP16 |  |  | 48 | 96 | 8522816 |
| 145 | layer05.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 8522944 |
| 146 | layer05.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 8827072 |
| 147 | layer05.post_norm | FP16 |  |  | 768 | 1536 | 9131200 |
| 148 | layer05.attn_gate | FP16 |  |  | 1 | 2 | 9132736 |
| 149 | layer05.pre_hada | FP16 |  |  | 768 | 1536 | 9132800 |
| 150 | layer05.d1 | FP16 |  |  | 1024 | 2048 | 9134336 |
| 151 | layer05.d2 | FP16 |  |  | 1024 | 2048 | 9136384 |
| 152 | layer05.b2 | FP16 |  |  | 1024 | 2048 | 9138432 |
| 153 | layer05.d3 | FP16 |  |  | 1024 | 2048 | 9140480 |
| 154 | layer05.d4 | FP16 |  |  | 1024 | 2048 | 9142528 |
| 155 | layer05.w1a | FP16 |  |  | 32x32 | 2048 | 9144576 |
| 156 | layer05.w1b | FP16 |  |  | 32x32 | 2048 | 9146624 |
| 157 | layer05.w2a | FP16 |  |  | 32x32 | 2048 | 9148672 |
| 158 | layer05.w2b | FP16 |  |  | 32x32 | 2048 | 9150720 |
| 159 | layer05.w3a | FP16 |  |  | 32x32 | 2048 | 9152768 |
| 160 | layer05.w3b | FP16 |  |  | 32x32 | 2048 | 9154816 |
| 161 | layer05.cond_v | FP16 |  |  | 768x8 | 12288 | 9156864 |
| 162 | layer05.cond_u | FP16 |  |  | 8x1024 | 16384 | 9169152 |
| 163 | layer06.norm_in | FP16 |  |  | 768 | 1536 | 9185536 |
| 164 | layer06.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 9187072 |
| 165 | layer06.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 9415168 |
| 166 | layer06.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 9453184 |
| 167 | layer06.q_taps | FP16 |  |  | 3x576 | 3456 | 9503872 |
| 168 | layer06.k_taps | FP16 |  |  | 3x96 | 576 | 9507328 |
| 169 | layer06.v_taps | FP16 |  |  | 3x128 | 768 | 9507904 |
| 170 | layer06.q_norm | FP16 |  |  | 48 | 96 | 9508672 |
| 171 | layer06.k_norm | FP16 |  |  | 48 | 96 | 9508800 |
| 172 | layer06.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 9508928 |
| 173 | layer06.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 9813056 |
| 174 | layer06.post_norm | FP16 |  |  | 768 | 1536 | 10117184 |
| 175 | layer06.attn_gate | FP16 |  |  | 1 | 2 | 10118720 |
| 176 | layer06.pre_hada | FP16 |  |  | 768 | 1536 | 10118784 |
| 177 | layer06.d1 | FP16 |  |  | 1024 | 2048 | 10120320 |
| 178 | layer06.d2 | FP16 |  |  | 1024 | 2048 | 10122368 |
| 179 | layer06.b2 | FP16 |  |  | 1024 | 2048 | 10124416 |
| 180 | layer06.d3 | FP16 |  |  | 1024 | 2048 | 10126464 |
| 181 | layer06.d4 | FP16 |  |  | 1024 | 2048 | 10128512 |
| 182 | layer06.w1a | FP16 |  |  | 32x32 | 2048 | 10130560 |
| 183 | layer06.w1b | FP16 |  |  | 32x32 | 2048 | 10132608 |
| 184 | layer06.w2a | FP16 |  |  | 32x32 | 2048 | 10134656 |
| 185 | layer06.w2b | FP16 |  |  | 32x32 | 2048 | 10136704 |
| 186 | layer06.w3a | FP16 |  |  | 32x32 | 2048 | 10138752 |
| 187 | layer06.w3b | FP16 |  |  | 32x32 | 2048 | 10140800 |
| 188 | layer06.cond_v | FP16 |  |  | 768x8 | 12288 | 10142848 |
| 189 | layer06.cond_u | FP16 |  |  | 8x1024 | 16384 | 10155136 |
| 190 | layer07.norm_in | FP16 |  |  | 768 | 1536 | 10171520 |
| 191 | layer07.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 10173056 |
| 192 | layer07.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 10401152 |
| 193 | layer07.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 10439168 |
| 194 | layer07.q_taps | FP16 |  |  | 3x576 | 3456 | 10489856 |
| 195 | layer07.k_taps | FP16 |  |  | 3x96 | 576 | 10493312 |
| 196 | layer07.v_taps | FP16 |  |  | 3x128 | 768 | 10493888 |
| 197 | layer07.q_norm | FP16 |  |  | 48 | 96 | 10494656 |
| 198 | layer07.k_norm | FP16 |  |  | 48 | 96 | 10494784 |
| 199 | layer07.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 10494912 |
| 200 | layer07.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 10799040 |
| 201 | layer07.post_norm | FP16 |  |  | 768 | 1536 | 11103168 |
| 202 | layer07.attn_gate | FP16 |  |  | 1 | 2 | 11104704 |
| 203 | layer07.pre_hada | FP16 |  |  | 768 | 1536 | 11104768 |
| 204 | layer07.d1 | FP16 |  |  | 1024 | 2048 | 11106304 |
| 205 | layer07.d2 | FP16 |  |  | 1024 | 2048 | 11108352 |
| 206 | layer07.b2 | FP16 |  |  | 1024 | 2048 | 11110400 |
| 207 | layer07.d3 | FP16 |  |  | 1024 | 2048 | 11112448 |
| 208 | layer07.d4 | FP16 |  |  | 1024 | 2048 | 11114496 |
| 209 | layer07.w1a | FP16 |  |  | 32x32 | 2048 | 11116544 |
| 210 | layer07.w1b | FP16 |  |  | 32x32 | 2048 | 11118592 |
| 211 | layer07.w2a | FP16 |  |  | 32x32 | 2048 | 11120640 |
| 212 | layer07.w2b | FP16 |  |  | 32x32 | 2048 | 11122688 |
| 213 | layer07.w3a | FP16 |  |  | 32x32 | 2048 | 11124736 |
| 214 | layer07.w3b | FP16 |  |  | 32x32 | 2048 | 11126784 |
| 215 | layer07.cond_v | FP16 |  |  | 768x8 | 12288 | 11128832 |
| 216 | layer07.cond_u | FP16 |  |  | 8x1024 | 16384 | 11141120 |
| 217 | layer08.norm_in | FP16 |  |  | 768 | 1536 | 11157504 |
| 218 | layer08.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 11159040 |
| 219 | layer08.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 11387136 |
| 220 | layer08.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 11425152 |
| 221 | layer08.q_taps | FP16 |  |  | 3x576 | 3456 | 11475840 |
| 222 | layer08.k_taps | FP16 |  |  | 3x96 | 576 | 11479296 |
| 223 | layer08.v_taps | FP16 |  |  | 3x128 | 768 | 11479872 |
| 224 | layer08.q_norm | FP16 |  |  | 48 | 96 | 11480640 |
| 225 | layer08.k_norm | FP16 |  |  | 48 | 96 | 11480768 |
| 226 | layer08.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 11480896 |
| 227 | layer08.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 11785024 |
| 228 | layer08.post_norm | FP16 |  |  | 768 | 1536 | 12089152 |
| 229 | layer08.attn_gate | FP16 |  |  | 1 | 2 | 12090688 |
| 230 | layer08.pre_hada | FP16 |  |  | 768 | 1536 | 12090752 |
| 231 | layer08.d1 | FP16 |  |  | 1024 | 2048 | 12092288 |
| 232 | layer08.d2 | FP16 |  |  | 1024 | 2048 | 12094336 |
| 233 | layer08.b2 | FP16 |  |  | 1024 | 2048 | 12096384 |
| 234 | layer08.d3 | FP16 |  |  | 1024 | 2048 | 12098432 |
| 235 | layer08.d4 | FP16 |  |  | 1024 | 2048 | 12100480 |
| 236 | layer08.w1a | FP16 |  |  | 32x32 | 2048 | 12102528 |
| 237 | layer08.w1b | FP16 |  |  | 32x32 | 2048 | 12104576 |
| 238 | layer08.w2a | FP16 |  |  | 32x32 | 2048 | 12106624 |
| 239 | layer08.w2b | FP16 |  |  | 32x32 | 2048 | 12108672 |
| 240 | layer08.w3a | FP16 |  |  | 32x32 | 2048 | 12110720 |
| 241 | layer08.w3b | FP16 |  |  | 32x32 | 2048 | 12112768 |
| 242 | layer08.cond_v | FP16 |  |  | 768x8 | 12288 | 12114816 |
| 243 | layer08.cond_u | FP16 |  |  | 8x1024 | 16384 | 12127104 |
| 244 | layer09.norm_in | FP16 |  |  | 768 | 1536 | 12143488 |
| 245 | layer09.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 12145024 |
| 246 | layer09.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 12373120 |
| 247 | layer09.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 12411136 |
| 248 | layer09.q_taps | FP16 |  |  | 3x576 | 3456 | 12461824 |
| 249 | layer09.k_taps | FP16 |  |  | 3x96 | 576 | 12465280 |
| 250 | layer09.v_taps | FP16 |  |  | 3x128 | 768 | 12465856 |
| 251 | layer09.q_norm | FP16 |  |  | 48 | 96 | 12466624 |
| 252 | layer09.k_norm | FP16 |  |  | 48 | 96 | 12466752 |
| 253 | layer09.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 12466880 |
| 254 | layer09.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 12771008 |
| 255 | layer09.post_norm | FP16 |  |  | 768 | 1536 | 13075136 |
| 256 | layer09.attn_gate | FP16 |  |  | 1 | 2 | 13076672 |
| 257 | layer09.pre_hada | FP16 |  |  | 768 | 1536 | 13076736 |
| 258 | layer09.d1 | FP16 |  |  | 1024 | 2048 | 13078272 |
| 259 | layer09.d2 | FP16 |  |  | 1024 | 2048 | 13080320 |
| 260 | layer09.b2 | FP16 |  |  | 1024 | 2048 | 13082368 |
| 261 | layer09.d3 | FP16 |  |  | 1024 | 2048 | 13084416 |
| 262 | layer09.d4 | FP16 |  |  | 1024 | 2048 | 13086464 |
| 263 | layer09.w1a | FP16 |  |  | 32x32 | 2048 | 13088512 |
| 264 | layer09.w1b | FP16 |  |  | 32x32 | 2048 | 13090560 |
| 265 | layer09.w2a | FP16 |  |  | 32x32 | 2048 | 13092608 |
| 266 | layer09.w2b | FP16 |  |  | 32x32 | 2048 | 13094656 |
| 267 | layer09.w3a | FP16 |  |  | 32x32 | 2048 | 13096704 |
| 268 | layer09.w3b | FP16 |  |  | 32x32 | 2048 | 13098752 |
| 269 | layer09.cond_v | FP16 |  |  | 768x8 | 12288 | 13100800 |
| 270 | layer09.cond_u | FP16 |  |  | 8x1024 | 16384 | 13113088 |
| 271 | layer10.norm_in | FP16 |  |  | 768 | 1536 | 13129472 |
| 272 | layer10.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 13131008 |
| 273 | layer10.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 13359104 |
| 274 | layer10.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 13397120 |
| 275 | layer10.q_taps | FP16 |  |  | 3x576 | 3456 | 13447808 |
| 276 | layer10.k_taps | FP16 |  |  | 3x96 | 576 | 13451264 |
| 277 | layer10.v_taps | FP16 |  |  | 3x128 | 768 | 13451840 |
| 278 | layer10.q_norm | FP16 |  |  | 48 | 96 | 13452608 |
| 279 | layer10.k_norm | FP16 |  |  | 48 | 96 | 13452736 |
| 280 | layer10.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 13452864 |
| 281 | layer10.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 13756992 |
| 282 | layer10.post_norm | FP16 |  |  | 768 | 1536 | 14061120 |
| 283 | layer10.attn_gate | FP16 |  |  | 1 | 2 | 14062656 |
| 284 | layer10.pre_hada | FP16 |  |  | 768 | 1536 | 14062720 |
| 285 | layer10.d1 | FP16 |  |  | 1024 | 2048 | 14064256 |
| 286 | layer10.d2 | FP16 |  |  | 1024 | 2048 | 14066304 |
| 287 | layer10.b2 | FP16 |  |  | 1024 | 2048 | 14068352 |
| 288 | layer10.d3 | FP16 |  |  | 1024 | 2048 | 14070400 |
| 289 | layer10.d4 | FP16 |  |  | 1024 | 2048 | 14072448 |
| 290 | layer10.w1a | FP16 |  |  | 32x32 | 2048 | 14074496 |
| 291 | layer10.w1b | FP16 |  |  | 32x32 | 2048 | 14076544 |
| 292 | layer10.w2a | FP16 |  |  | 32x32 | 2048 | 14078592 |
| 293 | layer10.w2b | FP16 |  |  | 32x32 | 2048 | 14080640 |
| 294 | layer10.w3a | FP16 |  |  | 32x32 | 2048 | 14082688 |
| 295 | layer10.w3b | FP16 |  |  | 32x32 | 2048 | 14084736 |
| 296 | layer10.cond_v | FP16 |  |  | 768x8 | 12288 | 14086784 |
| 297 | layer10.cond_u | FP16 |  |  | 8x1024 | 16384 | 14099072 |
| 298 | layer11.norm_in | FP16 |  |  | 768 | 1536 | 14115456 |
| 299 | layer11.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 14116992 |
| 300 | layer11.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 14345088 |
| 301 | layer11.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 14383104 |
| 302 | layer11.q_taps | FP16 |  |  | 3x576 | 3456 | 14433792 |
| 303 | layer11.k_taps | FP16 |  |  | 3x96 | 576 | 14437248 |
| 304 | layer11.v_taps | FP16 |  |  | 3x128 | 768 | 14437824 |
| 305 | layer11.q_norm | FP16 |  |  | 48 | 96 | 14438592 |
| 306 | layer11.k_norm | FP16 |  |  | 48 | 96 | 14438720 |
| 307 | layer11.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 14438848 |
| 308 | layer11.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 14742976 |
| 309 | layer11.post_norm | FP16 |  |  | 768 | 1536 | 15047104 |
| 310 | layer11.attn_gate | FP16 |  |  | 1 | 2 | 15048640 |
| 311 | layer11.pre_hada | FP16 |  |  | 768 | 1536 | 15048704 |
| 312 | layer11.d1 | FP16 |  |  | 1024 | 2048 | 15050240 |
| 313 | layer11.d2 | FP16 |  |  | 1024 | 2048 | 15052288 |
| 314 | layer11.b2 | FP16 |  |  | 1024 | 2048 | 15054336 |
| 315 | layer11.d3 | FP16 |  |  | 1024 | 2048 | 15056384 |
| 316 | layer11.d4 | FP16 |  |  | 1024 | 2048 | 15058432 |
| 317 | layer11.w1a | FP16 |  |  | 32x32 | 2048 | 15060480 |
| 318 | layer11.w1b | FP16 |  |  | 32x32 | 2048 | 15062528 |
| 319 | layer11.w2a | FP16 |  |  | 32x32 | 2048 | 15064576 |
| 320 | layer11.w2b | FP16 |  |  | 32x32 | 2048 | 15066624 |
| 321 | layer11.w3a | FP16 |  |  | 32x32 | 2048 | 15068672 |
| 322 | layer11.w3b | FP16 |  |  | 32x32 | 2048 | 15070720 |
| 323 | layer11.cond_v | FP16 |  |  | 768x8 | 12288 | 15072768 |
| 324 | layer11.cond_u | FP16 |  |  | 8x1024 | 16384 | 15085056 |
| 325 | layer12.norm_in | FP16 |  |  | 768 | 1536 | 15101440 |
| 326 | layer12.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 15102976 |
| 327 | layer12.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 15331072 |
| 328 | layer12.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 15369088 |
| 329 | layer12.q_taps | FP16 |  |  | 3x576 | 3456 | 15419776 |
| 330 | layer12.k_taps | FP16 |  |  | 3x96 | 576 | 15423232 |
| 331 | layer12.v_taps | FP16 |  |  | 3x128 | 768 | 15423808 |
| 332 | layer12.q_norm | FP16 |  |  | 48 | 96 | 15424576 |
| 333 | layer12.k_norm | FP16 |  |  | 48 | 96 | 15424704 |
| 334 | layer12.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 15424832 |
| 335 | layer12.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 15728960 |
| 336 | layer12.post_norm | FP16 |  |  | 768 | 1536 | 16033088 |
| 337 | layer12.attn_gate | FP16 |  |  | 1 | 2 | 16034624 |
| 338 | layer12.pre_hada | FP16 |  |  | 768 | 1536 | 16034688 |
| 339 | layer12.d1 | FP16 |  |  | 1024 | 2048 | 16036224 |
| 340 | layer12.d2 | FP16 |  |  | 1024 | 2048 | 16038272 |
| 341 | layer12.b2 | FP16 |  |  | 1024 | 2048 | 16040320 |
| 342 | layer12.d3 | FP16 |  |  | 1024 | 2048 | 16042368 |
| 343 | layer12.d4 | FP16 |  |  | 1024 | 2048 | 16044416 |
| 344 | layer12.w1a | FP16 |  |  | 32x32 | 2048 | 16046464 |
| 345 | layer12.w1b | FP16 |  |  | 32x32 | 2048 | 16048512 |
| 346 | layer12.w2a | FP16 |  |  | 32x32 | 2048 | 16050560 |
| 347 | layer12.w2b | FP16 |  |  | 32x32 | 2048 | 16052608 |
| 348 | layer12.w3a | FP16 |  |  | 32x32 | 2048 | 16054656 |
| 349 | layer12.w3b | FP16 |  |  | 32x32 | 2048 | 16056704 |
| 350 | layer12.cond_v | FP16 |  |  | 768x8 | 12288 | 16058752 |
| 351 | layer12.cond_u | FP16 |  |  | 8x1024 | 16384 | 16071040 |
| 352 | layer13.norm_in | FP16 |  |  | 768 | 1536 | 16087424 |
| 353 | layer13.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 16088960 |
| 354 | layer13.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 16317056 |
| 355 | layer13.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 16355072 |
| 356 | layer13.q_taps | FP16 |  |  | 3x576 | 3456 | 16405760 |
| 357 | layer13.k_taps | FP16 |  |  | 3x96 | 576 | 16409216 |
| 358 | layer13.v_taps | FP16 |  |  | 3x128 | 768 | 16409792 |
| 359 | layer13.q_norm | FP16 |  |  | 48 | 96 | 16410560 |
| 360 | layer13.k_norm | FP16 |  |  | 48 | 96 | 16410688 |
| 361 | layer13.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 16410816 |
| 362 | layer13.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 16714944 |
| 363 | layer13.post_norm | FP16 |  |  | 768 | 1536 | 17019072 |
| 364 | layer13.attn_gate | FP16 |  |  | 1 | 2 | 17020608 |
| 365 | layer13.pre_hada | FP16 |  |  | 768 | 1536 | 17020672 |
| 366 | layer13.d1 | FP16 |  |  | 1024 | 2048 | 17022208 |
| 367 | layer13.d2 | FP16 |  |  | 1024 | 2048 | 17024256 |
| 368 | layer13.b2 | FP16 |  |  | 1024 | 2048 | 17026304 |
| 369 | layer13.d3 | FP16 |  |  | 1024 | 2048 | 17028352 |
| 370 | layer13.d4 | FP16 |  |  | 1024 | 2048 | 17030400 |
| 371 | layer13.w1a | FP16 |  |  | 32x32 | 2048 | 17032448 |
| 372 | layer13.w1b | FP16 |  |  | 32x32 | 2048 | 17034496 |
| 373 | layer13.w2a | FP16 |  |  | 32x32 | 2048 | 17036544 |
| 374 | layer13.w2b | FP16 |  |  | 32x32 | 2048 | 17038592 |
| 375 | layer13.w3a | FP16 |  |  | 32x32 | 2048 | 17040640 |
| 376 | layer13.w3b | FP16 |  |  | 32x32 | 2048 | 17042688 |
| 377 | layer13.cond_v | FP16 |  |  | 768x8 | 12288 | 17044736 |
| 378 | layer13.cond_u | FP16 |  |  | 8x1024 | 16384 | 17057024 |
| 379 | layer14.norm_in | FP16 |  |  | 768 | 1536 | 17073408 |
| 380 | layer14.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 17074944 |
| 381 | layer14.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 17303040 |
| 382 | layer14.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 17341056 |
| 383 | layer14.q_taps | FP16 |  |  | 3x576 | 3456 | 17391744 |
| 384 | layer14.k_taps | FP16 |  |  | 3x96 | 576 | 17395200 |
| 385 | layer14.v_taps | FP16 |  |  | 3x128 | 768 | 17395776 |
| 386 | layer14.q_norm | FP16 |  |  | 48 | 96 | 17396544 |
| 387 | layer14.k_norm | FP16 |  |  | 48 | 96 | 17396672 |
| 388 | layer14.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 17396800 |
| 389 | layer14.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 17700928 |
| 390 | layer14.post_norm | FP16 |  |  | 768 | 1536 | 18005056 |
| 391 | layer14.attn_gate | FP16 |  |  | 1 | 2 | 18006592 |
| 392 | layer14.pre_hada | FP16 |  |  | 768 | 1536 | 18006656 |
| 393 | layer14.d1 | FP16 |  |  | 1024 | 2048 | 18008192 |
| 394 | layer14.d2 | FP16 |  |  | 1024 | 2048 | 18010240 |
| 395 | layer14.b2 | FP16 |  |  | 1024 | 2048 | 18012288 |
| 396 | layer14.d3 | FP16 |  |  | 1024 | 2048 | 18014336 |
| 397 | layer14.d4 | FP16 |  |  | 1024 | 2048 | 18016384 |
| 398 | layer14.w1a | FP16 |  |  | 32x32 | 2048 | 18018432 |
| 399 | layer14.w1b | FP16 |  |  | 32x32 | 2048 | 18020480 |
| 400 | layer14.w2a | FP16 |  |  | 32x32 | 2048 | 18022528 |
| 401 | layer14.w2b | FP16 |  |  | 32x32 | 2048 | 18024576 |
| 402 | layer14.w3a | FP16 |  |  | 32x32 | 2048 | 18026624 |
| 403 | layer14.w3b | FP16 |  |  | 32x32 | 2048 | 18028672 |
| 404 | layer14.cond_v | FP16 |  |  | 768x8 | 12288 | 18030720 |
| 405 | layer14.cond_u | FP16 |  |  | 8x1024 | 16384 | 18043008 |
| 406 | layer15.norm_in | FP16 |  |  | 768 | 1536 | 18059392 |
| 407 | layer15.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 18060928 |
| 408 | layer15.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 18289024 |
| 409 | layer15.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 18327040 |
| 410 | layer15.q_taps | FP16 |  |  | 3x576 | 3456 | 18377728 |
| 411 | layer15.k_taps | FP16 |  |  | 3x96 | 576 | 18381184 |
| 412 | layer15.v_taps | FP16 |  |  | 3x128 | 768 | 18381760 |
| 413 | layer15.q_norm | FP16 |  |  | 48 | 96 | 18382528 |
| 414 | layer15.k_norm | FP16 |  |  | 48 | 96 | 18382656 |
| 415 | layer15.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 18382784 |
| 416 | layer15.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 18686912 |
| 417 | layer15.post_norm | FP16 |  |  | 768 | 1536 | 18991040 |
| 418 | layer15.attn_gate | FP16 |  |  | 1 | 2 | 18992576 |
| 419 | layer15.pre_hada | FP16 |  |  | 768 | 1536 | 18992640 |
| 420 | layer15.d1 | FP16 |  |  | 1024 | 2048 | 18994176 |
| 421 | layer15.d2 | FP16 |  |  | 1024 | 2048 | 18996224 |
| 422 | layer15.b2 | FP16 |  |  | 1024 | 2048 | 18998272 |
| 423 | layer15.d3 | FP16 |  |  | 1024 | 2048 | 19000320 |
| 424 | layer15.d4 | FP16 |  |  | 1024 | 2048 | 19002368 |
| 425 | layer15.w1a | FP16 |  |  | 32x32 | 2048 | 19004416 |
| 426 | layer15.w1b | FP16 |  |  | 32x32 | 2048 | 19006464 |
| 427 | layer15.w2a | FP16 |  |  | 32x32 | 2048 | 19008512 |
| 428 | layer15.w2b | FP16 |  |  | 32x32 | 2048 | 19010560 |
| 429 | layer15.w3a | FP16 |  |  | 32x32 | 2048 | 19012608 |
| 430 | layer15.w3b | FP16 |  |  | 32x32 | 2048 | 19014656 |
| 431 | layer15.cond_v | FP16 |  |  | 768x8 | 12288 | 19016704 |
| 432 | layer15.cond_u | FP16 |  |  | 8x1024 | 16384 | 19028992 |
| 433 | layer16.norm_in | FP16 |  |  | 768 | 1536 | 19045376 |
| 434 | layer16.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 19046912 |
| 435 | layer16.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 19275008 |
| 436 | layer16.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 19313024 |
| 437 | layer16.q_taps | FP16 |  |  | 3x576 | 3456 | 19363712 |
| 438 | layer16.k_taps | FP16 |  |  | 3x96 | 576 | 19367168 |
| 439 | layer16.v_taps | FP16 |  |  | 3x128 | 768 | 19367744 |
| 440 | layer16.q_norm | FP16 |  |  | 48 | 96 | 19368512 |
| 441 | layer16.k_norm | FP16 |  |  | 48 | 96 | 19368640 |
| 442 | layer16.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 19368768 |
| 443 | layer16.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 19672896 |
| 444 | layer16.post_norm | FP16 |  |  | 768 | 1536 | 19977024 |
| 445 | layer16.attn_gate | FP16 |  |  | 1 | 2 | 19978560 |
| 446 | layer16.pre_hada | FP16 |  |  | 768 | 1536 | 19978624 |
| 447 | layer16.d1 | FP16 |  |  | 1024 | 2048 | 19980160 |
| 448 | layer16.d2 | FP16 |  |  | 1024 | 2048 | 19982208 |
| 449 | layer16.b2 | FP16 |  |  | 1024 | 2048 | 19984256 |
| 450 | layer16.d3 | FP16 |  |  | 1024 | 2048 | 19986304 |
| 451 | layer16.d4 | FP16 |  |  | 1024 | 2048 | 19988352 |
| 452 | layer16.w1a | FP16 |  |  | 32x32 | 2048 | 19990400 |
| 453 | layer16.w1b | FP16 |  |  | 32x32 | 2048 | 19992448 |
| 454 | layer16.w2a | FP16 |  |  | 32x32 | 2048 | 19994496 |
| 455 | layer16.w2b | FP16 |  |  | 32x32 | 2048 | 19996544 |
| 456 | layer16.w3a | FP16 |  |  | 32x32 | 2048 | 19998592 |
| 457 | layer16.w3b | FP16 |  |  | 32x32 | 2048 | 20000640 |
| 458 | layer16.cond_v | FP16 |  |  | 768x8 | 12288 | 20002688 |
| 459 | layer16.cond_u | FP16 |  |  | 8x1024 | 16384 | 20014976 |
| 460 | layer17.norm_in | FP16 |  |  | 768 | 1536 | 20031360 |
| 461 | layer17.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 20032896 |
| 462 | layer17.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 20260992 |
| 463 | layer17.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 20299008 |
| 464 | layer17.q_taps | FP16 |  |  | 3x576 | 3456 | 20349696 |
| 465 | layer17.k_taps | FP16 |  |  | 3x96 | 576 | 20353152 |
| 466 | layer17.v_taps | FP16 |  |  | 3x128 | 768 | 20353728 |
| 467 | layer17.q_norm | FP16 |  |  | 48 | 96 | 20354496 |
| 468 | layer17.k_norm | FP16 |  |  | 48 | 96 | 20354624 |
| 469 | layer17.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 20354752 |
| 470 | layer17.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 20658880 |
| 471 | layer17.post_norm | FP16 |  |  | 768 | 1536 | 20963008 |
| 472 | layer17.attn_gate | FP16 |  |  | 1 | 2 | 20964544 |
| 473 | layer17.pre_hada | FP16 |  |  | 768 | 1536 | 20964608 |
| 474 | layer17.d1 | FP16 |  |  | 1024 | 2048 | 20966144 |
| 475 | layer17.d2 | FP16 |  |  | 1024 | 2048 | 20968192 |
| 476 | layer17.b2 | FP16 |  |  | 1024 | 2048 | 20970240 |
| 477 | layer17.d3 | FP16 |  |  | 1024 | 2048 | 20972288 |
| 478 | layer17.d4 | FP16 |  |  | 1024 | 2048 | 20974336 |
| 479 | layer17.w1a | FP16 |  |  | 32x32 | 2048 | 20976384 |
| 480 | layer17.w1b | FP16 |  |  | 32x32 | 2048 | 20978432 |
| 481 | layer17.w2a | FP16 |  |  | 32x32 | 2048 | 20980480 |
| 482 | layer17.w2b | FP16 |  |  | 32x32 | 2048 | 20982528 |
| 483 | layer17.w3a | FP16 |  |  | 32x32 | 2048 | 20984576 |
| 484 | layer17.w3b | FP16 |  |  | 32x32 | 2048 | 20986624 |
| 485 | layer17.cond_v | FP16 |  |  | 768x8 | 12288 | 20988672 |
| 486 | layer17.cond_u | FP16 |  |  | 8x1024 | 16384 | 21000960 |
| 487 | layer18.norm_in | FP16 |  |  | 768 | 1536 | 21017344 |
| 488 | layer18.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 21018880 |
| 489 | layer18.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 21246976 |
| 490 | layer18.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 21284992 |
| 491 | layer18.q_taps | FP16 |  |  | 3x576 | 3456 | 21335680 |
| 492 | layer18.k_taps | FP16 |  |  | 3x96 | 576 | 21339136 |
| 493 | layer18.v_taps | FP16 |  |  | 3x128 | 768 | 21339712 |
| 494 | layer18.q_norm | FP16 |  |  | 48 | 96 | 21340480 |
| 495 | layer18.k_norm | FP16 |  |  | 48 | 96 | 21340608 |
| 496 | layer18.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 21340736 |
| 497 | layer18.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 21644864 |
| 498 | layer18.post_norm | FP16 |  |  | 768 | 1536 | 21948992 |
| 499 | layer18.attn_gate | FP16 |  |  | 1 | 2 | 21950528 |
| 500 | layer18.pre_hada | FP16 |  |  | 768 | 1536 | 21950592 |
| 501 | layer18.d1 | FP16 |  |  | 1024 | 2048 | 21952128 |
| 502 | layer18.d2 | FP16 |  |  | 1024 | 2048 | 21954176 |
| 503 | layer18.b2 | FP16 |  |  | 1024 | 2048 | 21956224 |
| 504 | layer18.d3 | FP16 |  |  | 1024 | 2048 | 21958272 |
| 505 | layer18.d4 | FP16 |  |  | 1024 | 2048 | 21960320 |
| 506 | layer18.w1a | FP16 |  |  | 32x32 | 2048 | 21962368 |
| 507 | layer18.w1b | FP16 |  |  | 32x32 | 2048 | 21964416 |
| 508 | layer18.w2a | FP16 |  |  | 32x32 | 2048 | 21966464 |
| 509 | layer18.w2b | FP16 |  |  | 32x32 | 2048 | 21968512 |
| 510 | layer18.w3a | FP16 |  |  | 32x32 | 2048 | 21970560 |
| 511 | layer18.w3b | FP16 |  |  | 32x32 | 2048 | 21972608 |
| 512 | layer18.cond_v | FP16 |  |  | 768x8 | 12288 | 21974656 |
| 513 | layer18.cond_u | FP16 |  |  | 8x1024 | 16384 | 21986944 |
| 514 | layer19.norm_in | FP16 |  |  | 768 | 1536 | 22003328 |
| 515 | layer19.q_proj | CQ | 4 | 128 | 576x768 | 228096 | 22004864 |
| 516 | layer19.k_proj | CQ | 4 | 128 | 96x768 | 38016 | 22232960 |
| 517 | layer19.v_proj | CQ | 4 | 128 | 128x768 | 50688 | 22270976 |
| 518 | layer19.q_taps | FP16 |  |  | 3x576 | 3456 | 22321664 |
| 519 | layer19.k_taps | FP16 |  |  | 3x96 | 576 | 22325120 |
| 520 | layer19.v_taps | FP16 |  |  | 3x128 | 768 | 22325696 |
| 521 | layer19.q_norm | FP16 |  |  | 48 | 96 | 22326464 |
| 522 | layer19.k_norm | FP16 |  |  | 48 | 96 | 22326592 |
| 523 | layer19.gate_proj | CQ | 4 | 128 | 768x768 | 304128 | 22326720 |
| 524 | layer19.out_proj | CQ | 4 | 128 | 768x768 | 304128 | 22630848 |
| 525 | layer19.post_norm | FP16 |  |  | 768 | 1536 | 22934976 |
| 526 | layer19.attn_gate | FP16 |  |  | 1 | 2 | 22936512 |
| 527 | layer19.pre_hada | FP16 |  |  | 768 | 1536 | 22936576 |
| 528 | layer19.d1 | FP16 |  |  | 1024 | 2048 | 22938112 |
| 529 | layer19.d2 | FP16 |  |  | 1024 | 2048 | 22940160 |
| 530 | layer19.b2 | FP16 |  |  | 1024 | 2048 | 22942208 |
| 531 | layer19.d3 | FP16 |  |  | 1024 | 2048 | 22944256 |
| 532 | layer19.d4 | FP16 |  |  | 1024 | 2048 | 22946304 |
| 533 | layer19.w1a | FP16 |  |  | 32x32 | 2048 | 22948352 |
| 534 | layer19.w1b | FP16 |  |  | 32x32 | 2048 | 22950400 |
| 535 | layer19.w2a | FP16 |  |  | 32x32 | 2048 | 22952448 |
| 536 | layer19.w2b | FP16 |  |  | 32x32 | 2048 | 22954496 |
| 537 | layer19.w3a | FP16 |  |  | 32x32 | 2048 | 22956544 |
| 538 | layer19.w3b | FP16 |  |  | 32x32 | 2048 | 22958592 |
| 539 | layer19.cond_v | FP16 |  |  | 768x8 | 12288 | 22960640 |
| 540 | layer19.cond_u | FP16 |  |  | 8x1024 | 16384 | 22972928 |
| 541 | mhc_a_pre | FP16 |  |  | 20 | 40 | 22989312 |
| 542 | mhc_a_post | FP16 |  |  | 20 | 40 | 22989376 |
| 543 | mhc_a_res | FP16 |  |  | 20 | 40 | 22989440 |
| 544 | mhc_b_pre | FP16 |  |  | 20x4 | 160 | 22989504 |
| 545 | mhc_b_post | FP16 |  |  | 20x4 | 160 | 22989696 |
| 546 | mhc_b_res | FP16 |  |  | 20x4x4 | 640 | 22989888 |
| 547 | mhc_phi_pre | CQ | 4 | 128 | 80x3072 | 126720 | 22990528 |
| 548 | mhc_phi_post | CQ | 4 | 128 | 80x3072 | 126720 | 23117248 |
| 549 | mhc_phi_res | CQ | 4 | 128 | 320x3072 | 506880 | 23243968 |
| 550 | hada_p1 | FP32 |  |  | 1024 | 4096 | 23750848 |
| 551 | hada_p2 | FP32 |  |  | 1024 | 4096 | 23754944 |
| 552 | engram0.tables | CQ | 4 | 128 | 110592x128 | 7299072 | 23759040 |
| 553 | engram0.key_proj | CQ | 4 | 128 | 768x768 | 304128 | 31058112 |
| 554 | engram0.value_proj | CQ | 4 | 128 | 768x768 | 304128 | 31362240 |
| 555 | engram0.taps | FP16 |  |  | 4x768 | 6144 | 31666368 |
| 556 | engram1.tables | CQ | 4 | 128 | 110592x128 | 7299072 | 31672512 |
| 557 | engram1.key_proj | CQ | 4 | 128 | 768x768 | 304128 | 38971584 |
| 558 | engram1.value_proj | CQ | 4 | 128 | 768x768 | 304128 | 39275712 |
| 559 | engram1.taps | FP16 |  |  | 4x768 | 6144 | 39579840 |
| 560 | engram2.tables | CQ | 4 | 128 | 110592x128 | 7299072 | 39585984 |
| 561 | engram2.key_proj | CQ | 4 | 128 | 768x768 | 304128 | 46885056 |
| 562 | engram2.value_proj | CQ | 4 | 128 | 768x768 | 304128 | 47189184 |
| 563 | engram2.taps | FP16 |  |  | 4x768 | 6144 | 47493312 |
| 564 | engram3.tables | CQ | 4 | 128 | 110592x128 | 7299072 | 47499456 |
| 565 | engram3.key_proj | CQ | 4 | 128 | 768x768 | 304128 | 54798528 |
| 566 | engram3.value_proj | CQ | 4 | 128 | 768x768 | 304128 | 55102656 |
| 567 | engram3.taps | FP16 |  |  | 4x768 | 6144 | 55406784 |
| 568 | engram4.tables | CQ | 4 | 128 | 110592x128 | 7299072 | 55412928 |
| 569 | engram4.key_proj | CQ | 4 | 128 | 768x768 | 304128 | 62712000 |
| 570 | engram4.value_proj | CQ | 4 | 128 | 768x768 | 304128 | 63016128 |
| 571 | engram4.taps | FP16 |  |  | 4x768 | 6144 | 63320256 |
| 572 | final_norm | FP16 |  |  | 768 | 1536 | 63326400 |
| 573 | tokenizer | RAW |  |  |  | 109140 | 63327936 |

### Totals by dtype

| archive | dtype | count | stored bytes |
|---|---|---|---|
| base | CQ-2b | 115 | 29898240 |
| base | CQ-4b | 7 | 4040784 |
| base | FP16 | 456 | 1250220 |
| base | FP32 | 2 | 8192 |
| base | RAW | 1 | 109140 |
| tuned | CQ-4b | 119 | 62042112 |
| tuned | FP16 | 452 | 1249376 |
| tuned | FP32 | 2 | 8192 |
| tuned | RAW | 1 | 109140 |

Total stored bytes: base 35306576, tuned 63408820, delta 28102244

### Diff: tensors whose dtype/bits/shape or stored bytes differ (sorted by delta, tuned minus base)

122 of 581 names differ; 459 identical.

| delta bytes | name | base (dtype,bits,shape) | base bytes | tuned (dtype,bits,shape) | tuned bytes |
|---|---|---|---|---|---|
| +3538944 | engram0.tables | ('CQ', 2, '110592x128') | 3760128 | ('CQ', 4, '110592x128') | 7299072 |
| +3538944 | engram1.tables | ('CQ', 2, '110592x128') | 3760128 | ('CQ', 4, '110592x128') | 7299072 |
| +3538944 | engram2.tables | ('CQ', 2, '110592x128') | 3760128 | ('CQ', 4, '110592x128') | 7299072 |
| +3538944 | engram3.tables | ('CQ', 2, '110592x128') | 3760128 | ('CQ', 4, '110592x128') | 7299072 |
| +3538944 | engram4.tables | ('CQ', 2, '110592x128') | 3760128 | ('CQ', 4, '110592x128') | 7299072 |
| +147456 | layer00.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer00.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer01.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer01.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer02.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer02.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer03.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer03.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer04.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer04.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer05.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer05.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer06.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer06.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer07.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer07.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer08.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer08.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer09.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer09.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer10.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer10.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer11.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer11.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer12.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer12.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer13.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer13.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer14.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer14.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer15.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer15.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer16.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer16.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer17.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer17.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer18.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer18.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer19.gate_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | layer19.out_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram0.key_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram0.value_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram1.key_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram1.value_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram2.key_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram2.value_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram3.key_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram3.value_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram4.key_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +147456 | engram4.value_proj | ('CQ', 2, '768x768') | 156672 | ('CQ', 4, '768x768') | 304128 |
| +110592 | layer00.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer01.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer02.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer03.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer04.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer05.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer06.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer07.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer08.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer09.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer10.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer11.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer12.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer13.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer14.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer15.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer16.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer17.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer18.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +110592 | layer19.q_proj | ('CQ', 2, '576x768') | 117504 | ('CQ', 4, '576x768') | 228096 |
| +24576 | layer00.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer01.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer02.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer03.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer04.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer05.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer06.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer07.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer08.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer09.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer10.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer11.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer12.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer13.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer14.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer15.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer16.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer17.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer18.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +24576 | layer19.v_proj | ('CQ', 2, '128x768') | 26112 | ('CQ', 4, '128x768') | 50688 |
| +18432 | layer00.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer01.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer02.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer03.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer04.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer05.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer06.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer07.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer08.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer09.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer10.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer11.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer12.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer13.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer14.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer15.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer16.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer17.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer18.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| +18432 | layer19.k_proj | ('CQ', 2, '96x768') | 19584 | ('CQ', 4, '96x768') | 38016 |
| -2 | unlabelled.head#0 | ('FP16', 0, '1') | 2 | None | 0 |
| -2 | unlabelled.head#6 | ('FP16', 0, '1') | 2 | None | 0 |
| -168 | unlabelled.head#2 | ('FP16', 0, '21x4') | 168 | None | 0 |
| -672 | unlabelled.head#4 | ('FP16', 0, '4x21x4') | 672 | None | 0 |
| -1584 | unlabelled.head#3 | ('CQ', 4, '4x768') | 1584 | None | 0 |
| -1584 | unlabelled.head#5 | ('CQ', 4, '1x3072') | 1584 | None | 0 |
| -33264 | unlabelled.head#1 | ('CQ', 4, '84x768') | 33264 | None | 0 |

## Open questions I could not answer

1. Origin of the 2-bit CQ records in the base archive. The cached published archive (`v3/3.0.2`) contains 115 CQ-2b tensors, and the installed writer only emits 4-bit (`export.py:184-186`). The venv does not contain the script or config that produced the published archive.
2. Whether `models/needle3-base-local.cact` was created by the current `train_needle.sh` line 11. The `[ -f ... ] ||` guard means its creation is not recorded here; the file is byte-identical to the cached published archive, so it came from a `build` with no `--lora`.
3. Whether `models/needle3/checkpoints/needle3.safetensors` (the `BASE` used for the tuned build) has the same weights as the published base. Only its path appears in the adapter metadata; the file was not hashed or loaded.
4. The code that sets the adapter `scale` to 2.0 (alpha/rank = 32/16 is inferred from the values, not from code). The `finetune` function was not located.
5. Whether the 2-bit tensors decode correctly under the tuned runtime, and whether the Cactus runtime accepts a mixed 2-bit/4-bit archive. Neither was run or read.
6. Exact names of the 7 probe-head tensors in the base archive (`unlabelled.head#0..6` is positional; the head key names are not in the file).
7. Which of `needle3-tuned.cact` and `needle3-tuned_e4.cact` (both 60.5 MiB on disk) corresponds to the current `train_needle.sh` output. Only `needle3-tuned.cact` was parsed.
8. The "fixed 120-byte header" in the export docstring (`export.py` line 8) versus the 196 B computed from `_HDR_FMT`. The parsed files confirm 196 B; the docstring disagrees.
9. Adapter `data_offsets` for the last four adapter tensors (q_proj A/B, v_proj A/B) were not printed; their shapes were.
