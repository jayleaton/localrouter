# Qwen4-35B-A3B — SubFrame Metal Zig Core (EXL3 4.08 bpw, TP=1)

Standalone SubFrame `v1.0-candidate` Metal Zig model core for **Qwen4-35B-A3B**
(`qwen4_moe`, 40 hybrid layers: 30 Gated DeltaNet + 10 Indexed Sparse Attention, 4-stream
Hyper-Connections, PLE n-gram embeddings, 256-expert top-8 MoE, vision tower, DFlash2 drafter)
behind `include/subframe_core.h` (`sf_core_export_v1`, `sf_core_query_extension_v1`).

## Model & Hardware

- **Checkpoint:** [jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) @ `b1234ee8328f5f520ae61739d8c7a1b5c5c2c56b` (EXL3 4.08 bpw, 8-bit LM head, vision tower, memory-mapped n-gram table).
- **Drafter:** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (BF16, 0.79 GB; repository declares no licence).
- **Hardware:** Apple M5 Ultra (64-core GPU, 96 GiB unified memory, macOS 27.3.1, Metal 4), TP=1.
- **Engine source:** TensorFold upstream `df7412d48269ce802e0e5a02d4b86c54d790d4c0` + RC13 Metal patch series (`patches/metal/0001-0033`, patched tree `34dbdde028c82ca8132b0e3b45d70ea048914bb`) + `patches/subframe-core.patch` (removes tuning `getenv()` switches, adds the SubFrame core build step and ABI wrapper).
- **Toolchain:** zig 0.17.0, Xcode Metal compiler, SubFrame CLI/testkit.

## Build

```sh
./build.sh                 # clones the pinned TensorFold RC13 tree into .tensorfold-rc13, applies patches, builds zig-out/lib/libqwen4_35b_a3b_metal.dylib
# or, with an existing tree:
TF=/path/to/tensorfold-rc13 ./build.sh
```

## Verify

```sh
subframe check-abi --core zig-out/lib/libqwen4_35b_a3b_metal.dylib --model /path/to/Qwen4-35B-A3B-EXL3 --json
subframe kl-eval --core zig-out/lib/libqwen4_35b_a3b_metal.dylib --ref-core zig-out/lib/libqwen4_35b_a3b_metal.dylib \
  --model /path/to/Qwen4-35B-A3B-EXL3 --mode decode16 --tokens 128 --top-k 64 --out kl_decode16.json
subframe serve --core zig-out/lib/libqwen4_35b_a3b_metal.dylib --model /path/to/Qwen4-35B-A3B-EXL3 \
  --drafter /path/to/Qwen4-35B-A3B-Dflash2 --spec-mode auto --model-name qwen4-35b-a3b \
  --host 127.0.0.1 --port 8198 --max-batch-size 8 --max-context-tokens 32768 \
  --prefill-chunk-cold 8192 --prefill-chunk-mixed 1536 --allow-teacher-force
subframe gate --url http://127.0.0.1:8198 --model qwen4-35b-a3b --only cache_parity,canary,readiness,image_prefix_cache,cold_warm,coding_acceptance
```

## Verified Receipts (measured on Apple M5 Ultra)

| Check | Result |
| --- | --- |
| `subframe check-abi --json` | 11/11 checks PASS (`abi_version 1.0`, `backend metal`, `vocab_size 248320`, `max_draft_width 7`) |
| `subframe kl-eval` decode16 / verify16 / prefill | mean_kl 0.0, peak_kl 0.0, top1_match_rate 1.0, missing_support 0 (self-reference; 128 tokens, top-k 64) |
| `subframe gate` cache_parity | PASS (resumed == fresh, cached 269 tokens) |
| `subframe gate` canary | PASS 3/3 |
| `subframe gate` readiness | PASS 3/3 |
| `subframe gate` image_prefix_cache | PASS in `mode=vision` (R1B HTTP `image_url` ingress; img_cached=4709, post_text_cached=4709) |
| `subframe gate` cold_warm | PASS (cold TTFT 0.2482 s, warm TTFT 0.0554 s, 4.48x, warm cached 3177, warm decode 92.59 tok/s) |
| `subframe gate` coding_acceptance | PASS 4/4 |
| LocalRouter `bench_macos.py` image request | HTTP 200, 57 tokens, TTFT 3.672 s, decode 123.3 tok/s; accurately describes the 2560x1440 gradient test image |
| BetterBench decode (single stream, median) | **216.08 tok/s** decode, 208.31 tok/s total, 1,762.7 tok/s prefill, TTFT 50.5 ms (80 runs; baseline TensorFold RC13 native 269.69 tok/s) |
| BetterBench concurrency (48 req/level) | c=1 **202.7**, c=2 **250.2**, c=4 **322.5**, c=8 **422.8** aggregate tok/s (baseline 234.9 / 247.1 / 329.2 / 412.0) |
| BetterBench prefill (cold, median) | 2K **7,549.4**, 8K **10,189.3**, 16K **10,956.1**, 32K **11,439.8** tok/s (baseline 6,063.1 / 8,933.7 / 11,295.5 / 12,069.2) |
| Hill-climb | Q4 drafter + sampled chain + seeded depth costs: decode 157.52 → 182.82 tok/s (+16.1%); fused multi-threadgroup top-K/LSE kernels + removed redundant command-buffer drains: decode 182.82 → **216.08 tok/s** (+18.2%), per-step latency at parity with native TensorFold (14.50 vs 14.46 ms/step); drafter block pass 5.13 → 1.80 ms (baseline 1.82 ms); `max_draft_width 15` rejected (`ShortDraftChain`; chain lattice is 8 deep) |

## Per-step profile (sampled decode, c=1)

| Component (median ms/step) | SubFrame before | SubFrame after | Native TensorFold |
| --- | ---: | ---: | ---: |
| Client decode tok/s | 189.4 | **211.0** | 240.5 |
| Tokens/update | 3.35 | 3.07 | 3.48 |
| Total ms/step | 17.63 | **14.50** | 14.46 |
| Target forward host encode | 0.917 | 1.087 | 1.327 |
| Target forward GPU wait + logits read | 14.064 | **11.317** | 11.455 |
| Draft forward (hold) | 1.992 | 1.947 | 1.998 |
| Commit/keep | 0.300 | **0.007** | ~0.000 |
| Absorb | 0.004 | 0.005 | ~0.000 |
| Rust/scheduler residual | ~0.28 | ~0.04 | ~0.00 |

Fused multi-threadgroup top-K + LSE partial/merge kernels replaced the single-threadgroup top-K + separate LSE, and redundant command-buffer drains were removed. Per-step latency is now at parity with native TensorFold; the remaining decode gap is tokens/update (flat-chain ABI vs 15-node tree draft).

## Credits & Licence

The core wraps TensorFold's Metal Qwen4 engine (Apache-2.0, `ashhart/TensorFold`), the shared
Qwen-VL Metal tower, and the DFlash2 drafter runtime. SubFrame is MIT/Apache-2.0. The checkpoint
is Apache-2.0; the RadixArk DFlash2 drafter repository declares no licence.
