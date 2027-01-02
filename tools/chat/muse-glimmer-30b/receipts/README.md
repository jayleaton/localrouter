# Muse-Glimmer-1.5-30B-NVFP4 Metal core receipts (the host, M5 Ultra)

All live Metal runs are serialized with `/tmp/host-gpu.lock` (Python `fcntl.flock`, max 10 min per slot).

## Core

- Source: `.` (lane-r8a-muse-glimmer checkout)
- Build: `zig build -Doptimize=ReleaseFast` -> `libmuse_glimmer_30b_metal.dylib` (ABI v1.0, Metal backend)
- Frozen binary sha256: `856bac6e77361dbe579a1856af3e70ea231b5d7e7072d9b2d845abda66eaac53`
- Artifact commit: `dfb3c47ea50f46a5e4733018971bef1f2ef8cbbe`
- Checkpoint: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (Apache-2.0)
- Assistant: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (fetched/pinned; not wired into the core)

## Receipts

| Receipt | Command | Result |
| --- | --- | --- |
| `check-abi-mock.json` | `subframe check-abi --manifest subframe.toml --core libmuse_glimmer_30b_metal.dylib --json` | status ok, ABI 1.0, Metal, 11 checks |
| `check-abi.json` | same with `--model $MODELS/Muse-Glimmer-1.5-30B-NVFP4` | status ok, ABI 1.0, Metal, 11 checks |
| `kl-eval-decode.json` | `subframe kl-eval ... --mode decode --tokens 8 --top-k 64` | self-consistency only: mean_kl 0.0, peak_kl 0.0, top1 1.0 |
| `kl-eval-prefill.json` | `--mode prefill --tokens 8` | self-consistency only: mean_kl 0.0, peak_kl 0.0, top1 1.0 |
| `kl-eval-verify16.json` | `--mode verify16 --tokens 16` | self-consistency only: mean_kl 0.0, peak_kl 0.0, top1 1.0 |
| `kl-eval-decode16.json` | `--mode decode16 --tokens 16` | self-consistency only: mean_kl 0.0, peak_kl 0.0, top1 1.0 |
| `kl-eval-vs-numpy-ref.json` | NumPy float32 reference forward, token 3668, top_k 64 | mean_kl 0.00203, peak_kl 0.00203, top1 1.0, missing 1/64 |
| `kl-independent-regimes.json` | Independent MLX Muse-Glimmer forward across decode M=1, boundaries M=7/8/16/17, prefill M=256, concurrent c=1..8; >=256 scored tokens per regime | PASS all regimes: 5395 scored tokens, mean_kl 0.000683, top-1 98.11%, finite; all dispatch paths pass; 5 isolated token rows >=0.01, no failing path |
| `precision-matrix.json` | Per-layer, per-dispatch Precision Matrix (52 layers x decode M=1 / batched M=2..16 / prefill M>16 / fallback) | PRECISION-MATCHED all paths, 0 LOSSY; NVFP4 stored -> BF16 compute, BF16 QK/PV MMA, BF16 KV, FP32 accumulation; no FP8/FP16/INT8/FP4 downgrade |
| `test-gemm.txt` | `zig build test-gemm-synth`, `test-gemm`, `test-attn-dec`, `test-attn-prefill` | bad=0, maxdiff 0.00760 / 0.000488; decode attention maxdiff 0.000168 / 0.000148; prefill attention maxdiff 0.000273 |
| `gate-parity-kl.json` | `subframe gate --only cache_parity,kl_eval` | PASS cache_parity (238 cached tokens), kl_eval mean_kl 0.0 (self-consistency only) |
| `gate-final.json` | `subframe gate --only cache_parity,cold_warm,image_prefix_cache` (final build) | PASS 3/3: cache_parity 237 cached; cold_ttft 2.7664 s, warm_ttft 0.262 s, 10.559x, warm_decode 36.78 tok/s; image_prefix_cache 5035 |
| `gate-readiness.json` | `subframe gate --only readiness` (final build, `--tokenizer tokenizer-low --prefill-chunk-cold 2048 --prefill-chunk-mixed 1`) | PASS 3/3 checks (111.62 s) |
| `gate-coding_acceptance.json` | `subframe gate --only coding_acceptance` (same flags) | PASS 4/4 gates (103.43 s) |
| `betterbench-decode.json` | BetterBench ultra-fast (`../betterbench-ultrafast-config.json`) `--decode` | median 36.4 tok/s (categories 35.9-36.8), update p99 28.0 ms, TTFT p50 286 ms |
| `betterbench-concurrency.json` | BetterBench ultra-fast (`../betterbench-ultrafast-config.json`) `--concurrency` (8 requests/level) | aggregate c=1 35.2, c=2 33.7, c=4 46.2, c=8 64.1 tok/s; per-req decode 36.4 / 17.3 / 14.9 / 12.9 tok/s |
| `betterbench-prefill.json` | BetterBench ultra-fast (`../betterbench-ultrafast-config.json`) `--prefill` (1 run/depth) | 1227.4 / 1170.9 / 1081.2 / 938.7 tok/s at 1654 / 6074 / 11892 / 23745 prompt tokens |
| `bench-decode-profile.json` | `subframe bench-decode --mode decode --steps 16 --warmup 2 --profile --json` | 27.10 ms/token = 36.89 tok/s |
| `bench-prefill-profile.json` | `subframe bench-decode --mode prefill --prefill-lengths 2048,8192 --prefill-chunk 1024 --profile --json` | 1316.5 tok/s @2048, 1159.8 tok/s @8192 |
| `decode-probe.json` | two `/v1/completions` probes, max_tokens 64 | 20.59 tok/s (19 tok) and 32.42 tok/s (38 tok), wall incl. TTFT |
| `quick-meta.json` | server boot to `/health` ready | 1.54 s (final memory run) |
| `memory.json` | RSS / wired memory loaded and after 2048-token prefill | boot 1.537 s; RSS 15.00 GiB loaded / 15.03 GiB after; wired after 30.10 GB; `resident_bytes` 25.0 GiB (26,843,545,600 B) conservative booking |
| `core-top64-token3668.json` | core top-64 logits at token 3668 | reference support for the NumPy KL check |
| `serve-final.md` | `subframe serve` startup line (final build) | listening on 127.0.0.1:19180, backend=metal, spec_mode=off, drafter=none |

## Quality gate method

- Self-consistency KL (`subframe kl-eval --core X --ref-core X`) is labeled self-consistency only and is not
  used as quality proof.
- Independent reference: an MLX custom Muse-Glimmer forward (NVFP4 weights via `mx.quantized_matmul` /
  `mx.dequantize` with group_size=16, bits=4, mode=nvfp4, global_scale=scale2*6*448; BF16 activations; FP32
  accumulation; BF16 logits; FP32 softcap -> BF16). MLX nvfp4 dequant matched the NumPy ModelOpt dequant
  bit-exactly (maxdiff 0.0) on a full projection; the MLX reference was validated against the NumPy float32
  reference (token 3668: KL 0.002135, top-1 match) and against the core (KL 0.000549, top-1 match).
- Regimes and scored tokens (after a 32-token warmup prefix): decode M=1 (256), boundary M=7 (259), M=8
  (256), M=16 (256), M=17 (272), prefill M=256 (256), concurrent c=1..8 (256 per slot; 256*c total).
- Hard gate on every regime: mean KL < 0.01, top-1 >= 96%, finite values, zero failing dispatch paths.
  Per-regime results: decode M=1 0.000656 / 97.27%; M=7 0.000706 / 97.68%; M=8 0.000671 / 97.66%;
  M=16 0.000729 / 98.05%; M=17 0.000610 / 97.79%; prefill M=256 0.000647 / 97.66%; concurrent c=1
  0.000656 / 97.27%, c=2 0.000669 / 97.66%, c=4 0.000688 / 98.44%, c=8 0.000699 / 98.49%. Overall
  5395 scored tokens, mean KL 0.000683, top-1 98.11%, finite. Five isolated token rows had KL >= 0.01
  (peak 0.019369); no dispatch path fails.
- Per-dispatch-path aggregates: decode M=1 256 rows, mean 0.000656, top-1 97.27%; batched decode M=2..16
  (M=7/8/16) 771 rows, mean 0.000702, top-1 97.80%; prefill M>16 (M=17/256) 528 rows, mean 0.000628,
  top-1 97.73%; concurrent c=1..8 3840 rows, mean 0.000689, top-1 98.28%; fallback `mg_gemm_nvfp4` not
  exercised (unreachable because `w_bf16` scratch is sized to the max projection), precision-matched by
  construction.
- Token sequence sha256: `d4a544f92f1a4f818766d344fe8b52512c633acb67ac1ceb382df82fa9ea8298` (8 sequences
  tokenized from a deterministic technical text with the checkpoint tokenizer; seq 0 length 304, seqs 1..7
  length 288, stride 64).

## Precision Matrix summary

- 52 layers x 4 dispatch paths (decode M=1, batched decode M=2..16, prefill M>16, fallback) plus global
  embedding / lm_head / final norm / softcap / gather entries.
- Stored weights: NVFP4 ModelOpt (E2M1 codes, E4M3 group-16 scales, FP32 global scale2). Loaded: codes/scales
  + scale2, dequantized on the fly to FP32 (GEMV) or BF16 (GEMM/dequant). Compute: BF16 activations x BF16
  weights (tensor-core MMA) or FP32 dequantized weights (GEMV FMA), FP32 accumulation, BF16 output.
- KV cache: BF16 reads and writes. Norms: FP32 weights applied to BF16 activations, FP32 accumulation, BF16
  output. Attention QK and PV tensor-core MMAs both use BF16 operands with FP32 accumulation; the earlier
  FP16 PV path was removed.
- Verdict: PRECISION-MATCHED for all paths; 0 LOSSY paths. No FP8/FP16/INT8/FP4 activation or KV downgrade,
  no `simdgroup_matrix` path, no tuning `getenv()` variables.

## Gate configuration note

`coding_acceptance` and `readiness` pass with `--tokenizer tokenizer-low --prefill-chunk-cold 2048
--prefill-chunk-mixed 1`. The tokenizer copy defaults `reasoning_effort` to `low` so tool-call probes emit
calls inside the gate token budget; `prefill-chunk-mixed 1` interleaves decode steps during long prefills
for the multi-chat fairness check. The default serving config keeps the larger mixed chunk (1536) for
concurrency; `prefill-chunk-cold 2048` is in `subframe.toml` and the example config.

## Hill-climb

Kept on the final build:
- Tensor-core decode attention (GQA 16 Q heads per KV head, split-K online softmax, combine kernel) and
  row-tiled tensor-core prefill attention; QK and PV MMAs both BF16 with FP32 accumulation.
- High-level MPP `matmul2d` BF16 prefill GEMM (tile 128x64, 4 simdgroups) with on-the-fly NVFP4-to-BF16
  dequantization.
- Hybrid batched decode: skinny tensor-core NVFP4 GEMM (BN=64, BK=64) for N>=16384 and GEMV LUT otherwise.

Tried and reverted:
- GEMM for rows>1: concurrency regressed to 11.0 / 14.9 / 14.9 tok/s (c=2/4/8).
- BM=256 prefill GEMM: 335.9 / 319.2 / 292.8 / 253.7 tok/s.
- GEMM byte LUT: no gain.
- FP8 weight cache: 43 GB resident and 0.015 KL vs NVFP4 on a 32-token prefill; reverted to keep the
  25.0 GiB booking and the verified NVFP4 quality.
- FP16 PV attention path: removed for pure lossless precision parity (BF16 QK/PV MMA, BF16 KV).
