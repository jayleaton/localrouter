# Qwen4-35B-A3B on Apple M5 Ultra — Baseline & Roofline Gap

## Measured hardware roof (M5 Ultra, 96 GiB, macOS 27.3.1, Metal 4)

Source: `lane-r1-baseline/receipts/roofline-m5-ultra-96gb.json` (measured 2027-01-01, `roofline-probe`):

| Ceiling | Measured |
| --- | ---: |
| DRAM read bandwidth | **1043.3 GB/s** |
| DRAM read+write bandwidth | **1095.7 GB/s** |
| FP16 tensor GEMM | **100.4 TFLOPS** |
| BF16 tensor GEMM | **98.8 TFLOPS** |
| INT8 tensor GEMM | **186.4 TFLOPS** |
| FP4 tensor GEMM | **98.3 TFLOPS** |
| FP8 e4m3 tensor GEMM | **103.5 TFLOPS** |
| simdgroup MMA (no tensor units) | 16.8 TFLOPS |
| recommendedMaxWorkingSetSize | 83,494,174,720 B (79.63 GiB) |

## Active weight traffic per decode token (EXL3 4.08 bpw, 8-bit LM head)

From the checkpoint's safetensors headers (excluding MTP, vision, and the memory-mapped n-gram table):

| Component | Bytes/token |
| --- | ---: |
| Active routed experts (top-8 of 256) | 0.521 GB |
| Non-expert text layer weights (GDN/QSA/HC/shared/router/norms) | 1.838 GB |
| LM head (EXL3 8-bit, `lm_head.trellis` + `svh`) | 0.509 GB |
| Embedding lookup (one BF16 row) | 0.004 GB |
| **Total active weight traffic** | **2.876 GB/token** |

- Decode roof at 1043.3 GB/s with the full 8-bit head: **362.7 tok/s**.
- With the certified 4-bit LM-head screen (head traffic ~0.254 GB): **~398 tok/s**.
- At 32K context, KV reads add ~0.67 GB/token (10 QSA layers × K/V × 2 KV heads × 256 dim × 2 B × 32K), lowering the effective roof to **~296 tok/s**.

Prefill roof is compute-bound: ~100 TFLOPS FP16/BF16 (and ~186 TFLOPS INT8) on the M5 Ultra tensor units; the model's active FLOPs per prompt token are dominated by the 40 layers' projections and top-8 MoE.

## Baseline (TensorFold RC13 Metal, `tensorfold-native`)

Measured on Apple M5 Ultra (96 GiB, macOS 27.3.1) with the pinned RC13 engine
(`df7412d4` + patches 0001-0033, tree `34dbdde`), checkpoint `jayleaton/Qwen4-35B-A3B-EXL3` @
`b1234ee8328f`, DFlash2 drafter `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, `--context 40960 --parallel 8 --prompt-cache-gib 4 --vision --vision-urls --drafter ... --no-update-check`.

### Reference numbers from the LocalRouter Mac baseline (`docs/dev/CHAT.md`, engine `5b49ef108c`, `--parallel 1`)

| Metric | Baseline |
| --- | ---: |
| Load (warm page cache) | 7.6 s |
| `phys_footprint` loaded / peak | 24.15 / 29.48 GiB |
| Decode, code, 512 tokens | 188.5 tok/s |
| Prefill at 3,095 / 9,530 / 31,612 prompt tokens | 2,076.2 / 2,475.0 / 2,460.6 tok/s |
| Decode at 3,095 / 9,530 / 31,612 prompt tokens | 140.0 / 127.3 / 121.8 tok/s |
| Cached next turn (~2.5k conversation) | TTFT 0.196 s, cached 3,356 of 3,377 |
| 2560×1440 PNG + question (vision) | TTFT 4.232 s at 3,653 prompt tokens, decode 108.2 tok/s |

### BetterBench baseline (measured this lane, `baseline/`)

BetterBench 26.12.1.1, corpus v1.0, temp 0.7, 10 passes, cold prefix cache, server `--name qwen4-35b --context 40960 --parallel 8 --prompt-cache-gib 4 --vision --vision-urls --drafter ... --no-update-check`.

**Decode (single stream, 80 runs, 10 per category):** median **269.69 tok/s** decode, 237.24 tok/s total, 943.4 tok/s prefill, TTFT 95.5 ms, wall 1,704.6 ms.

| Category | Median decode tok/s | Median total tok/s | Median TTFT ms | Median wall ms |
| --- | ---: | ---: | ---: | ---: |
| chat | 208.83 | 193.01 | 97.0 | 1,248.6 |
| code | 287.76 | 270.92 | 90.7 | 2,090.2 |
| file_edit | 298.50 | 274.43 | 96.5 | 1,785.9 |
| json | 331.57 | 272.58 | 90.6 | 705.4 |
| math | 344.08 | 283.61 | 152.0 | 1,654.2 |
| prose | 182.92 | 173.71 | 89.8 | 2,836.6 |
| reasoning | 212.89 | 186.69 | 94.5 | 2,676.3 |
| summarization | 272.38 | 199.98 | 106.3 | 598.9 |

**Concurrency (48 requests per level, all ok):**

| Level | Aggregate tok/s | Median decode tok/s | Median TTFT ms | Wall s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 234.9 | 279.7 | 99.8 | 84.7 |
| 2 | 247.1 | 140.5 | 110.3 | 80.9 |
| 4 | 329.2 | 97.2 | 115.9 | 60.2 |
| 8 | 412.0 | 62.0 | 126.9 | 48.2 |

**Prefill (cold prefix cache, 8 runs per depth):**

| Target depth | Prompt tokens (med) | TTFT p50 ms | PP tok/s median | PP tok/s min–max |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1,522 | 250.6 | 6,063.1 | 5,632.7–6,506.2 |
| 8,000 | 5,966 | 667.3 | 8,933.7 | 8,796.3–9,056.1 |
| 16,000 | 11,835 | 1,047.8 | 11,295.5 | 11,199.9–11,394.0 |
| 32,000 | 23,570 | 1,952.9 | 12,069.2 | 11,571.9–12,902.5 |
| 64,000 | — | — | skipped (needs ~64,272 > context 40,960) | — |

## SubFrame Metal Zig core (candidate)

Final core: `libqwen4_35b_a3b_metal.dylib` (sha256 `b23a6b28e9d8…`), TensorFold RC13 engine + `patches/subframe-core.patch`, Q4 DFlash2 drafter (block pass ~1.8 ms), sampled chain drafting, depth costs seeded from load-time window timings, `max_draft_width 7`, R1B vision ingress (raw encoded PNG/JPEG/WebP decode + image-row expansion), fused multi-threadgroup top-K/LSE kernels, and redundant command-buffer drains removed. Server: `subframe serve --core ... --model ... --drafter ... --spec-mode auto --model-name qwen4-35b-a3b --max-batch-size 8 --max-context-tokens 40960 --prefill-chunk-cold 8192 --prefill-chunk-mixed 1536 --allow-teacher-force`.

BetterBench 26.12.1.1, corpus v1.0, temp 0.7, 10 passes, cold prefix cache.

**Decode (single stream, 80 runs, 10 per category):** median **216.08 tok/s** decode, 208.31 tok/s total, 1,762.7 tok/s prefill, TTFT 50.5 ms, wall 1,820.8 ms, 2.90 tokens/update.

| Category | Median decode tok/s | Median total tok/s | Median TTFT ms | Median wall ms | Tokens/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| chat | 159.34 | 155.19 | 51.9 | 1,461.3 | 2.18 |
| code | 228.54 | 224.46 | 50.4 | 2,486.1 | 3.21 |
| file_edit | 245.18 | 239.72 | 53.0 | 2,019.3 | 3.35 |
| json | 254.39 | 239.47 | 49.1 | 981.3 | 3.53 |
| math | 288.75 | 279.61 | 47.7 | 1,836.2 | 4.06 |
| prose | 154.36 | 152.78 | 50.1 | 3,364.1 | 1.93 |
| reasoning | 179.12 | 173.72 | 50.5 | 3,275.6 | 2.23 |
| summarization | 216.20 | 206.11 | 53.4 | 814.7 | 3.23 |

**Concurrency (48 requests per level, all ok):**

| Level | Aggregate tok/s | Median decode tok/s | Median TTFT ms | Wall s | Tokens/update |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 202.7 | 230.2 | 54.4 | 98.7 | 3.15 |
| 2 | 250.2 | 141.7 | 64.4 | 79.8 | 2.80 |
| 4 | 322.5 | 97.8 | 66.8 | 61.2 | 2.41 |
| 8 | 422.8 | 60.4 | 68.6 | 47.3 | 1.31 |

**Prefill (cold prefix cache, 8 runs per depth):**

| Target depth | Prompt tokens (med) | TTFT p50 ms | PP tok/s median | PP tok/s min–max |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1,538 | 205.2 | 7,549.4 | 6,791.7–7,781.9 |
| 8,000 | 5,915 | 583.5 | 10,189.3 | 9,820.6–10,477.8 |
| 16,000 | 11,804 | 1,075.9 | 10,956.1 | 10,837.8–11,155.8 |
| 32,000 | 23,537 | 2,059.4 | 11,439.8 | 11,290.1–11,556.1 |
| 64,000 | — | — | skipped (context 40,960) | — |

### Hill-climb notes

- v1 (BF16 drafter, greedy chain, unseeded depth costs): decode **157.52 tok/s**, concurrency c=1 **147.0** / c=8 **356.0** tok/s, prefill 7,400.5 / 10,183.1 / 10,903.3 / 11,428.0 tok/s.
- v2 (Q4 drafter, sampled chain, seeded depth costs): decode **182.82 tok/s** (+16.1%), concurrency c=1 **171.9** / c=8 **373.2** tok/s, prefill unchanged. Drafter block pass fell from 5.13 ms to 1.85 ms (baseline 1.82 ms).
- v3 (fused multi-threadgroup top-K/LSE partial+merge kernels, redundant command-buffer drains removed): decode **216.08 tok/s** (+18.2% over v2, +37.2% over v1), concurrency c=1 **202.7** / c=8 **422.8** tok/s, per-step latency at parity with native TensorFold (14.50 vs 14.46 ms/step). `max_draft_width 15` was rejected earlier — the DFlash2 chain lattice is 8 deep, so a 15-token chain request fails with `ShortDraftChain`; reverted to 7.
- Remaining decode gap vs baseline is dominated by the SubFrame v1 ABI's flat-chain draft/verify path (baseline TensorFold native uses a 15-node tree draft): tokens/update 2.90 vs 3.76; prefill is faster than baseline at 2K/8K and slightly slower at 16K/32K.

## Per-step profile (sampled decode, c=1, code prompt, 512 tokens)

Measured with temporary `Q4PROF`/`TFNPROF` instrumentation in the core and native lanes adapter (removed before the final build), one request per server under the GPU lock. `ms/step` is `decode_s / rounds`; core components are medians.

| Component (median ms/step) | SubFrame before | SubFrame after | Native TensorFold |
| --- | ---: | ---: | ---: |
| Client decode tok/s | 189.4 | **211.0** | 240.5 |
| Rounds (512 tokens) | 153 | 167 | 147 |
| Tokens/update | 3.35 | 3.07 | 3.48 |
| Total ms/step (client) | 17.63 | **14.50** | 14.46 |
| Target forward host encode | 0.917 | 1.087 | 1.327 |
| Target forward GPU wait + logits read | 14.064 | **11.317** | 11.455 |
| Draft forward (hold) | 1.992 | 1.947 | 1.998 |
| Commit/keep | 0.300 | **0.007** | ~0.000 |
| Absorb | 0.004 | 0.005 | ~0.000 |
| Rust/scheduler overhead (residual) | ~0.28 | ~0.04 | ~0.00 |

- **What changed:** fused multi-threadgroup top-K + LSE partial kernel (`q4_topk_part`) and merge kernel (`q4_topk_merge`) replaced the single-threadgroup `q4_topk` + separate `q4_lse`; redundant command-buffer drains in `slot_commit_batch`/`draft_absorb` were removed when the step already drained. Target GPU wait dropped 14.064 → 11.317 ms/step; commit drain 0.293 → 0.000 ms/step.
- **Correctness:** new top-K/LSE vs the previous core: `kl-eval` decode16/verify16 mean KL 5.97e-10 (peak 6.43e-8), prefill mean KL 9.18e-8 (peak 3.12e-6), top-1 match 1.0, missing support 0.
- **Remaining gap:** per-step latency is now at parity with native TensorFold (14.50 vs 14.46 ms/step). The remaining decode gap is tokens/update (3.07 vs 3.48 here; BetterBench median 2.90 vs 3.76), i.e. the SubFrame v1 ABI's flat-chain draft/verify path vs native's 15-node tree draft. The chain lattice is 8 deep and the shell's width ladder caps at 7; `max_draft_width 15` fails with `ShortDraftChain`.

## Gap to the M5 Ultra roof

Decode roof (short context, full 8-bit LM head): **362.7 tok/s** at 1043.3 GB/s over 2.876 GB/token active weight traffic; with the certified 4-bit LM-head screen (~0.254 GB head traffic) the roof is **~398 tok/s**; at 32K context KV reads add ~0.67 GB/token, lowering the roof to **~296 tok/s**.

| Metric | Baseline (TensorFold RC13 native) | Candidate (SubFrame core) | Candidate / baseline | Candidate / roof |
| --- | ---: | ---: | ---: | ---: |
| Decode, single stream (median) | 269.69 tok/s | 216.08 tok/s | 0.801× | 59.6% of 362.7 |
| Concurrency c=1 aggregate | 234.9 tok/s | 202.7 tok/s | 0.863× | 55.9% of 362.7 |
| Concurrency c=8 aggregate | 412.0 tok/s | 422.8 tok/s | 1.026× | 116.6% of 362.7 (batched; roof is per-stream) |
| Prefill 2K / 8K / 16K / 32K (median) | 6,063 / 8,934 / 11,296 / 12,069 tok/s | 7,549 / 10,189 / 10,956 / 11,440 tok/s | 1.245× / 1.141× / 0.970× / 0.948× | — |

- **Baseline vs roof:** baseline decode is 74.4% of the 362.7 tok/s short-context roof (93.0 tok/s gap); its 32K-context decode from the LocalRouter reference run (121.8 tok/s) is 41.1% of the ~296 tok/s 32K roof.
- **Candidate vs baseline:** candidate decode is 19.9% slower than baseline (53.6 tok/s gap), and 40.4% below the short-context roof. Per-step latency is at parity with native TensorFold (14.50 vs 14.46 ms/step); the remaining gap is tokens/update (BetterBench median 2.90 vs 3.76), dominated by the SubFrame v1 ABI's flat-chain draft/verify path: baseline TensorFold native drafts a 15-node tree, while the ABI's `draft_propose` returns a flat chain capped at 7 drafts (the DFlash2 chain lattice is 8 deep; a 15-token chain fails with `ShortDraftChain`).
- **Prefill:** candidate prefill is faster than baseline at shallow depths (2K/8K) and slightly slower at deep depths (16K/32K); prefill is compute-bound against the ~100 TFLOPS FP16/BF16 tensor-unit ceiling, and neither engine is near that ceiling at these depths.
- **Remaining hill-climb levers:** (1) a tree-capable SubFrame draft/verify ABI (or a tree-to-chain adapter) to recover baseline's 3.76 tokens/update; (2) deeper prefill chunking/head-screen tuning at 16K–32K.

## Notes

- All live Metal runs were serialized with `/tmp/studio01-gpu.lock` (Python `fcntl.flock`, max 10 min/slot).
- Other lanes on the host also run Metal servers; measurements are taken under the shared lock.
- Vision: the core decodes R1B's raw encoded PNG/JPEG/WebP bytes in `vision_encode` and the R1B shell's HTTP `image_url` ingress is wired; `subframe gate --only image_prefix_cache` passes in `mode=vision` (img_cached=4709, post_text_cached=4709), and LocalRouter `bench_macos.py` image requests return HTTP 200 with an accurate description of the 2560x1440 gradient test image (57 tokens, TTFT 3.672 s, decode 123.3 tok/s). GIF is accepted by the ingress header parser but rejected by the core's TensorFold picture decoder (PNG/JPEG/WebP only), matching TensorFold native.
