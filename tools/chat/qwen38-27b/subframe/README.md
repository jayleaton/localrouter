# Qwen3.8-27B SubFrame Metal Zig core (Apple Silicon)

A standalone SubFrame model core for `TensorFold/Qwen3.8-27B-MLX-4bit` with the
`z-lab/Qwen3.8-27B-DFlash2` drafter, built on TensorFold's native Metal MLX 4-bit
dense hybrid Gated DeltaNet + attention kernels. The core implements the SubFrame
C11 Model Core ABI v1.0-candidate (`include/subframe_core.h`) as a Zig 0.17
`.dylib` and runs under the stock `subframe serve` shell.

## Pinned inputs

| Part | Revision | Notes |
| --- | --- | --- |
| Checkpoint | `TensorFold/Qwen3.8-27B-MLX-4bit` @ `22d8d538154e0e5b6f8dcb1fcc74a60a0798104c` | MLX affine 4-bit, group 64; 64 layers (48 GDN, 16 full attention), hidden 5120, vocab 248320 |
| Drafter | `z-lab/Qwen3.8-27B-DFlash2` @ `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | BF16, 5 layers, block 8, taps at layers 5/19/33/47/61; loaded as prepared q4 reference for MTP |
| SubFrame | `jayleaton/subframe` dev @ `6717e8a` | `subframe` CLI 0.1.0, ABI v1.0-candidate |
| TensorFold | native Metal checkout | Zig 0.17.0; kernels under `zig/kernels/metal/qwen27` and `zig/src/families/qwen27` |
| Hardware | Apple M5 Ultra (64 GPU cores, 96 GiB unified memory, macOS 27.3, Metal 4.1) | TP=1 |

## Files

| File | Does |
| --- | --- |
| `src/core.zig` | Zig 0.17 Metal core: ABI vtable, slot lifecycle, hybrid GDN/KV state, DFlash2 MTP, prefix-cache clone/commit, top-K logits |
| `build_subframe.zig`, `build.sh` | Builds `libqwen38_27b_subframe.dylib` against a TensorFold checkout (Zig 0.17.0) |
| `subframe.toml.in`, `setup-macos.sh` | Writes `subframe.toml` and the think-off model view for this Mac |
| `chat_template.jinja` | Qwen3.8-27B chat template with thinking off by default |
| `hardware/m5-ultra-96gb.toml` | Measured M5 Ultra hardware profile (roofline receipt referenced) |
| `smoke.sh` | Boots `subframe serve` and checks one short completion |
| `receipts/` | check-abi, kl-eval, gate, BetterBench, memory, cold-boot and roofline receipts |
| `GAP.md` | Baseline, roofline gap, candidate results and hill-climb log |

## Build

```sh
./build.sh /path/to/TensorFold [OUT_DIR]
```

The script copies `src/core.zig`, `build_subframe.zig` and the SubFrame headers
into the TensorFold checkout, disables TensorFold's two environment overrides
(`TF_PROMPT_ROWS`, `TF_ANE_COLUMNS`) in that copy, exports the DFlash2
`round_gpu` matcher from `zig/src/families/qwen27/dflash/root.zig`, and builds
`libqwen38_27b_subframe.dylib` with `zig build --build-file build_subframe.zig`.
No tuning environment variables are read by the core.

## Configure and serve

```sh
./setup-macos.sh --core OUT_DIR/libqwen38_27b_subframe.dylib \
  --model /path/to/Qwen3.8-27B-MLX-4bit --drafter /path/to/Qwen3.8-27B-DFlash2
subframe serve --manifest subframe.toml
# smoke test (boots serve on a loopback port and checks one short completion)
./smoke.sh --core OUT_DIR/libqwen38_27b_subframe.dylib \
  --model /path/to/Qwen3.8-27B-MLX-4bit --drafter /path/to/Qwen3.8-27B-DFlash2
```

`setup-macos.sh` creates a model view (default
`$HOME/.local/share/localrouter/chat/qwen38-27b-model`, override with
`--model-dir`) that symlinks the checkpoint files and installs the recipe's
`chat_template.jinja`, whose default is thinking off; request-level
`enable_thinking=true` still turns it on. It then fills `subframe.toml.in` into
`subframe.toml`. The manifest uses `spec_mode = "mtp"`, `drafter = "none"`, and
passes the DFlash2 directory through `[core].aux_dir`; the core loads the
drafter internally and runs DFlash2 tree verification through
`SF_STEP_DECODE | SF_STEP_FLAG_USE_MTP`. `max_batch_size = 8`,
`max_context_tokens = 57344`, `prefill_chunk_cold = 2048`,
`prefill_chunk_mixed = 512`. The core uses 15 draft nodes for single-slot
rounds and 7 nodes per slot for multi-slot chunks, which keeps the c=8 verify
round bounded.

## Verification receipts

| Check | Result | Receipt |
| --- | --- | --- |
| `subframe check-abi --json` | PASS (12 checks incl. slot_cow, logits_topk, in_model_mtp) | `receipts/check-abi.json` |
| `subframe kl-eval` decode16 (self, 64 tokens, top-k 64) | mean_kl 0.0, peak_kl 0.0, top1_match_rate 1.0 | `receipts/kl-decode16.json` |
| `subframe gate --only cache_parity,cold_warm,coding_acceptance` | PASS: cache_parity (resumed == fresh, cached 269 tokens), cold_warm (cold 2.123 s, warm 0.126 s, 16.85x, cached 3165, decode 17.93 tok/s), coding_acceptance 4/4 | `receipts/gate.json` |
| BetterBench decode A/B/B/A vs TensorFold 1.1.4 | Candidate wins 6/8 categories; math +4.99% SIG; file_edit/reasoning slightly behind | `receipts/` |
| BetterBench prefill 2K..32K | Candidate beats baseline at all depths: 1515.6 vs 1330.6 tok/s at ~1.5k, 1479.4 vs 1328.6 at ~5.9k, 1438.4 vs 1296.5 at ~11.8k, 1366.7 vs 1239.7 at ~23.5k | `receipts/baseline-prefill.json`, `receipts/candidate-prefill.json` |
| BetterBench concurrency c=1..8 | Candidate beats baseline at every level: c=1 188.0 vs 182.9 agg tok/s, c=2 260.7 vs 245.1, c=4 302.0 vs 289.4, c=8 357.7 vs 299.4 | `receipts/baseline-concurrency.json`, `receipts/candidate-concurrency.json` |
| Cold boot / peak footprint | Cold load (purged): baseline 4.955 s, candidate 5.222 s. Loaded: baseline 20.56 GiB, candidate 17.24 GiB. Peak: baseline 24.61 GiB, candidate 35.36 GiB at bs=8, ctx=57344 | `receipts/` |
| Roofline receipt | DRAM 1043.3 GB/s, FP4 98.3 TFLOPS, BF16 98.8 TFLOPS | `receipts/roofline-m5-ultra-96gb.json` |
| Smoke test | PASS: `smoke.sh` boots serve and returns `ready` (finish_reason stop, 2 completion tokens) | `smoke.sh`, `receipts/smoke.json` |

## Credits and licences

The core ports TensorFold's native Metal Qwen3.8-27B kernels and DFlash2 runtime
(Apache-2.0, `ashhart/TensorFold`). The checkpoint is `TensorFold/Qwen3.8-27B-MLX-4bit`
(MLX affine 4-bit of Qwen3.8-27B); the drafter is `z-lab/Qwen3.8-27B-DFlash2`.
SubFrame is Apache-2.0 (`jayleaton/subframe`).
