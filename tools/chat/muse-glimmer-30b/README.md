# Muse-Glimmer-1.5-30B-NVFP4 on a Mac (SubFrame Metal, M5 Ultra)

The `muse-glimmer-30b` chat tool runs
[meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
(ModelOpt mixed NVFP4, group 16; Apache-2.0) on a standalone SubFrame Metal Zig core
(`libmuse_glimmer_30b_metal.dylib`, ABI v1.0) behind LocalRouter's `openai_server` engine, with the paired
[meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
DFlash-2 assistant checkpoint fetched and pinned (the current core runs plain decode; the assistant is not yet wired
into the core).

## Checkpoint and licence

| | |
| --- | --- |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (Apache-2.0), 17.43 GB decimal (16.4 GB text decoder after skipping the vision tower) |
| Assistant | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (Apache-2.0), 1.87 GB |
| Architecture | 52 layers: 39 sliding-window RoPE layers (window 2048, theta 500000) + 13 global NoPE layers; hidden 6656, intermediate 19968, 32 Q / 2 KV heads, head_dim 128, vocab 202048, 450K+ context |
| Quantization | ModelOpt NVFP4 (E2M1 codes, E4M3 group-16 scales, FP32 global scale); W4A16 decode, bf16 tensor-unit prefill |
| Hardware | Apple M5 Ultra, 64 GPU cores, 96 GiB unified memory, macOS 27.3.1, Metal 4 / MetalPerformancePrimitives |
| SubFrame | `jayleaton/subframe` dev `6717e8a0b28b7a03505b99334c3256ce146b71ff` (release binary `subframe 0.1.0`) |

## Build and serve

```sh
# 1. Fetch and verify the checkpoint and assistant (or verify an existing copy)
tools/chat/muse-glimmer-30b/fetch-macos.sh ROOT --models $MODELS

# 2. Build the SubFrame Metal core and write ROOT/config.json
tools/chat/muse-glimmer-30b/setup-macos.sh ROOT --models $MODELS \
  --core-dir /path/to/lane-r8a-muse-glimmer --subframe /path/to/subframe

# 3. Serve directly (setup-macos.sh writes ROOT/tokenizer-low with reasoning_effort default low)
/path/to/subframe serve --manifest tools/chat/muse-glimmer-30b/subframe.toml \
  --core /path/to/lane-r8a-muse-glimmer/libmuse_glimmer_30b_metal.dylib \
  --model $MODELS/Muse-Glimmer-1.5-30B-NVFP4 --model-name muse-glimmer \
  --tokenizer ROOT/tokenizer-low --prefill-chunk-cold 2048 \
  --host 127.0.0.1 --port 19180 --max-batch-size 8 --max-context-tokens 65536
```

The core is built with Zig 0.17 and the Metal toolchain (`xcrun metal` / `metallib`, `-std=metal4.1`,
`-mmacosx-version-min=27.3`). It embeds `muse.metallib` in the dylib; no runtime shader compilation and no
tuning `getenv()` variables.

## Verification receipts

Measured on the host (M5 Ultra, 96 GiB) under the host GPU lock. Exact numbers are in `receipts/`.

| Gate | Result | Receipt |
| --- | --- | --- |
| `subframe check-abi --json` (mock and real weights) | PASS: ABI 1.0, Metal backend, all 11 checks | `receipts/check-abi.json`, `receipts/check-abi-mock.json` |
| `subframe kl-eval` decode / prefill / verify16 / decode16 (top_k 64) | PASS (self-consistency only, candidate == reference core): mean_kl 0.0, peak_kl 0.0, top1 1.0, 0 NaNs | `receipts/kl-eval-*.json` |
| KL vs NumPy float32 reference (token 3668, prefill, top_k 64) | mean_kl 0.00203, peak_kl 0.00203, top1 1.0, missing_support 1/64 | `receipts/kl-eval-vs-numpy-ref.json` |
| Independent MLX reference, all dispatch regimes (>=256 scored tokens each) | PASS all regimes: 5395 scored tokens, mean_kl 0.000683, top-1 98.11%, finite; decode M=1 0.000656 / 97.27%, batched M=7/8/16 0.000702 / 97.80%, prefill M=17/256 0.000628 / 97.73%, concurrent c=1..8 0.000689 / 98.28%; all dispatch paths pass; 5 isolated token rows >=0.01, no failing path | `receipts/kl-independent-regimes.json` |
| Precision Matrix (52 layers x decode M=1 / batched M=2..16 / prefill M>16 / fallback) | PRECISION-MATCHED all paths, 0 LOSSY; NVFP4 stored -> BF16 compute, BF16 QK/PV MMA, BF16 KV, FP32 accumulation; no FP8/FP16/INT8/FP4 downgrade | `receipts/precision-matrix.json` |
| `subframe gate --only cache_parity,kl_eval` | PASS: cache_parity resumed==fresh (238 cached tokens), kl_eval mean_kl 0.0 (self-consistency only) | `receipts/gate-parity-kl.json` |
| `subframe gate --only cache_parity,cold_warm,image_prefix_cache` (final build) | PASS: cache_parity cached 237 tokens; cold_ttft 2.7664 s, warm_ttft 0.262 s, speedup 10.559x, warm_decode 36.78 tok/s; image_prefix_cache text_only_fail_closed, post_text_cached 5035 | `receipts/gate-final.json` |
| `subframe gate --only readiness` (final build, `--tokenizer tokenizer-low --prefill-chunk-cold 2048 --prefill-chunk-mixed 1`) | PASS: 3/3 checks (111.62 s) | `receipts/gate-readiness.json` |
| `subframe gate --only coding_acceptance` (final build, same flags) | PASS: 4/4 gates (103.43 s) | `receipts/gate-coding_acceptance.json` |
| BetterBench decode (ultra-fast, 1 pass/category) | median 36.4 tok/s (categories 35.9-36.8); update p99 28.0 ms; TTFT p50 286 ms | `receipts/betterbench-decode.json` |
| BetterBench concurrency (8 requests/level) | aggregate c=1 35.2, c=2 33.7, c=4 46.2, c=8 64.1 tok/s; per-req decode 36.4 / 17.3 / 14.9 / 12.9 tok/s | `receipts/betterbench-concurrency.json` |
| BetterBench prefill (1 run/depth) | 1227.4 / 1170.9 / 1081.2 / 938.7 tok/s at 1654 / 6074 / 11892 / 23745 prompt tokens | `receipts/betterbench-prefill.json` |
| In-process `bench-decode --profile` (final build) | decode 27.10 ms/token = 36.89 tok/s; prefill 1316.5 tok/s @2048, 1159.8 tok/s @8192 | `receipts/bench-decode-profile.json`, `receipts/bench-prefill-profile.json` |
| Synthetic GEMM and attention tests (final build) | `test-gemm-synth` M=16/256 bad=0 maxdiff=0.00760; `test-gemm` bad=0 maxdiff=0.000488; decode attention maxdiff 0.000168 (full/window splits=2), 0.000148 (full splits=3); prefill attention maxdiff 0.000273 | `receipts/test-gemm.txt` |
| Cold boot / peak memory | boot 1.54 s to `/health`; RSS 15.00 GiB loaded / 15.03 GiB after 2048-token prefill; wired after 30.10 GB; `resident_bytes` 25.0 GiB (26,843,545,600 B) conservative booking | `receipts/quick-meta.json`, `receipts/memory.json` |

## Files

| File | Does |
| --- | --- |
| `pins-macos.json` | checkpoint and assistant revisions and every file by size and sha256 |
| `fetch-macos.sh ROOT [--models DIR]` | fetch/verify the checkpoint and assistant |
| `setup-macos.sh ROOT --core-dir DIR [--subframe BIN]` | verify pins, build the core, write `ROOT/config.json` and `ROOT/tokenizer-low` |
| `subframe.toml` | SubFrame manifest (Metal backend, 8 slots, 65536 context) |
| `config.macos.example.json` | LocalRouter tool config template |
| `betterbench-ultrafast-config.json` | BetterBench ultra-fast config used for the decode/concurrency/prefill receipts (8 requests/level) |
| `receipts/` | measured verification and benchmark receipts |

## Notes

- The official Muse-Glimmer chat template ends the generation prompt with `<|start|>assistant`; the model then writes
  recipient messages (`to=self<|message|>` reasoning, `to=user<|message|>` answer). A prompt ending in
  `<|start|>assistant to=user<|message|>` gives a direct answer (verified: "Paris").
- The assistant checkpoint is fetched and pinned for future DFlash-2 drafting; the current core runs plain decode
  (no drafter, no MTP).
- No tuning environment variables: all behavior is in `subframe.toml`, the CLI flags, or the ABI.
- Hill-climb result (Pass 2): tensor-core decode attention (GQA head-tiled, split-K online softmax) and
  row-tiled tensor-core prefill attention; high-level MPP `matmul2d` BF16 prefill GEMM with on-the-fly
  NVFP4-to-BF16 dequantization; hybrid batched decode (skinny tensor-core GEMM for N>=16384, GEMV LUT
  otherwise). Attention QK and PV tensor-core MMAs both use BF16 operands with FP32 accumulation (the
  earlier FP16 PV path was removed for pure lossless precision parity). Tried and reverted: GEMM for
  rows>1 (concurrency regression), BM=256 prefill GEMM (no gain), GEMM byte LUT (no gain), and an FP8
  weight cache (43 GB resident and 0.015 KL vs NVFP4 on a 32-token prefill; reverted to keep the 25.0 GiB
  booking and the verified NVFP4 quality).
- Gate configuration: `coding_acceptance` and `readiness` pass with `--tokenizer tokenizer-low
  --prefill-chunk-cold 2048 --prefill-chunk-mixed 1`. The tokenizer copy defaults `reasoning_effort` to
  `low` so tool-call probes emit calls inside the gate token budget; `prefill-chunk-mixed 1` interleaves
  decode steps during long prefills for the multi-chat fairness check. The default serving config keeps the
  larger mixed chunk (1536) for concurrency; `prefill-chunk-cold 2048` is in `subframe.toml` and the
  example config.

## Frozen artifact

- Core binary: `libmuse_glimmer_30b_metal.dylib` sha256 `856bac6e77361dbe579a1856af3e70ea231b5d7e7072d9b2d845abda66eaac53`.
- The artifact commit SHA, checkpoint weight hashes, and per-regime independent KL metrics are recorded in
  `receipts/kl-independent-regimes.json` and `receipts/precision-matrix.json`. BetterBench speed receipts and
  the independent KL receipt are bound to the same frozen binary SHA.
- Self-consistency KL (`--core X --ref-core X`) is labeled self-consistency only; quality proof is the
  independent MLX reference across every dispatch regime.

## Credits and upstream

- Model: Meta Muse-Glimmer-1.5-30B-NVFP4 and its DFlash-2 assistant (Apache-2.0).
- Framework: [jayleaton/subframe](https://github.com/jayleaton/subframe) (Model Core ABI v1.0, Rust serving shell).
- Kernels: NVFP4 dequantization, M5 tensor-unit MMA tiling and attention patterns follow the
  [TensorFold](https://github.com/ashhart/TensorFold) Metal kernels and the SubFrame
  `examples/muse-glimmer-30b-cuda` reference core.
