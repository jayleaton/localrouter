# Qwen4 35B-A3B chat on a Mac (EXL3, SubFrame Metal Zig core)

The `qwen4-35b-a3b` chat tool runs
[jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (EXL3, 4.08 bits per weight)
on the standalone **SubFrame Metal Zig core** (`libqwen4_35b_a3b_metal.dylib`, built from the pinned TensorFold
RC13 Metal engine behind `include/subframe_core.h`), served by the SubFrame CLI (`subframe serve --core ...`, R1B's
vision-ingress build at commit `71569551`), with its vision tower hooks and the
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) DFlash2 drafter
(`--drafter`). It is optional (its core is built locally). When it is installed it is the Mac's default chat
model and stays loaded; `qwen3.8-27b` then loads on demand when a request names it. Without it, `qwen3.8-27b`
stays the default. docs/dev/CHAT.md has the measured numbers and the memory booking.

The core is built locally from the recipe (TensorFold RC13 engine + `patches/subframe-core.patch` +
`zig build core`); nothing here fetches or pins the engine source. `setup-macos.sh --engine SUBFRAME_BIN --core CORE_DYLIB`
checks both, records their sha256s and commits in `ROOT/engine.json`, and every bench run records them again
beside its numbers.

| File | Does |
| --- | --- |
| `pins-macos.json` | the checkpoint's and the drafter's revisions and every file by size and sha256 (`tools/install/hf_pinned.py` manifests), and what the SubFrame binary and core must be |
| `fetch-macos.sh ROOT [--models DIR]` | the checkpoint into `DIR/Qwen4-35B-A3B-EXL3` (default `ROOT/models`; ~62 GB, resumable) and the drafter into `DIR/Qwen4-35B-A3B-Dflash2` (0.79 GB), every file checked; an existing copy is only verified |
| `setup-macos.sh ROOT --engine SUBFRAME_BIN --core CORE_DYLIB [--models DIR]` | the checkpoint and the drafter against the pins; the SubFrame CLI and core checked (exports `sf_core_export_v1`, `sf_core_query_extension_v1`, takes every server flag); writes `ROOT/engine.json` and `ROOT/config.json` and prints the tool |
| `config.macos.example.json` | the tool config: `keep_loaded` true, `priority` 100, `idle_ttl_s` 600, `subframe serve --core ... --model ... --drafter ... --spec-mode auto`, `resident_bytes` from this Mac's measurement |
| `subframe.toml` | the SubFrame recipe manifest for the core (`zig-out/lib/libqwen4_35b_a3b_metal.dylib`) |
| `recipe/` | the pinned TensorFold RC13 reconstruction recipe: `build.sh`, `Makefile`, `src/qwen4_subframe_core.zig`, `zig/build/qwen4_subframe_core.zig`, `include/`, `hardware/apple_m5.toml`, `patches/metal/0001-0033`, `patches/subframe-core.patch`, `subframe.toml` |
| `receipts/` | `check-abi`, `kl-eval` (decode16 / verify16 / prefill), `kl_*_new_vs_old` (fused top-K/LSE vs the previous core) and `subframe gate` JSON receipts from the final core, plus `gate-image.json` (the standalone `image_prefix_cache` receipt from the bug-fix rebuild; 4709 cached tokens) |
| `GAP.md` | baseline vs SubFrame core BetterBench numbers and the M5 Ultra roofline gap |
| `prompts.json` | `qwen3.8-27b`'s eight prompts (temperature 0, seed 7) |
| `baseline-macos.json` | this Mac's greedy replies to them, with the engine commit they came from |
| `bench_macos.py daemon\|record\|doc` | the measurement through a separate LocalRouter (pairing required, this tool alone): load, memory, prompts against the baseline, speed at ~2.5k and ~8k tokens, a cached next turn, idle unload; `--record` writes `results-macos.json` (engine and core sha256s) and the CHAT.md block |
| `results-macos.json` | the last recorded run's numbers and engine/core commits |
| `test_bench_macos.py` | `record` and `doc` without a GPU |
| `parity_macos.py run\|matrix`, `parity_images.swift` | feature parity against another Mac chat tool (images, tools, thinking, streaming, sampling fields, context limit, prompt cache, logprobs, n, drafter, `/v1/responses`, MCP chat): the same real requests to each through a separate LocalRouter, every request and reply kept, then a matrix. Functional checks, not evals. R1B's HTTP `image_url` vision ingress is wired; the core decodes raw encoded PNG/JPEG/WebP bytes and expands the image rows at the placeholder (GIF is accepted by the ingress header parser but rejected by the core's TensorFold picture decoder) |

```sh
tools/chat/qwen4-35b/fetch-macos.sh ROOT --models $MODELS
tools/chat/qwen4-35b/setup-macos.sh ROOT --models $MODELS --engine /path/to/subframe --core /path/to/libqwen4_35b_a3b_metal.dylib
# one model on the GPU at a time; the run starts its own daemon on 127.0.0.1:8191
python3 -I tools/chat/qwen4-35b/bench_macos.py daemon --bin zig-out/bin/localrouter --config ROOT/config.json \
  --out /tmp/qwen4-bench-N --record
```

A newer core that changes a greedy reply fails the baseline checks: look at the differences, then record a new
baseline deliberately with `--write-baseline`.

Parity with another chat tool, one model at a time, each from its own config (the images are drawn once):

```sh
swift tools/chat/qwen4-35b/parity_images.swift OUT/images
python3 -I tools/chat/qwen4-35b/parity_macos.py run --bin zig-out/bin/localrouter --config ROOT/config.json \
  --tool qwen4-35b-a3b --out OUT --images OUT/images
python3 -I tools/chat/qwen4-35b/parity_macos.py run --bin zig-out/bin/localrouter --config OTHER.json \
  --tool qwen3.8-27b --out OUT --images OUT/images
python3 -I tools/chat/qwen4-35b/parity_macos.py matrix --out OUT --tools qwen3.8-27b qwen4-35b-a3b
# after an engine change, re-run some sections into the same OUT: --only images[,context,...]
```
