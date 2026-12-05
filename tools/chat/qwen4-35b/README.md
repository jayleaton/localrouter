# Qwen4 35B-A3B chat on a Mac (EXL3, TensorFold Metal)

The `qwen4-35b-a3b` chat tool runs
[jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (EXL3, 4.08 bits per weight)
on a TensorFold build with Qwen4 EXL3 Metal support (`tensorfold-native serve`), behind LocalRouter's
`openai_server` engine, with its vision tower (`--vision`, `--vision-urls`) and the
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) DFlash2 drafter
(`--drafter`). It is optional (its engine is built locally). When it is installed it is the
Mac's default chat model and stays loaded; `qwen3.8-27b` then loads on demand when a request names it. Without it,
`qwen3.8-27b` stays the default. docs/dev/CHAT.md has the measured numbers and the memory booking.

The engine's source is not public, so nothing here fetches or pins it. Build it locally and name its binary:
`setup-macos.sh --engine BIN` checks it and records its sha256 and git commit, and every bench run records them again
beside its numbers.

| File | Does |
| --- | --- |
| `pins-macos.json` | the checkpoint's and the drafter's revisions and every file by size and sha256 (`tools/install/hf_pinned.py` manifests), and what the engine must be |
| `fetch-macos.sh ROOT [--models DIR]` | the checkpoint into `DIR/Qwen4-35B-A3B-EXL3` (default `ROOT/models`; ~62 GB, resumable) and the drafter into `DIR/Qwen4-35B-A3B-Dflash2` (0.79 GB), every file checked; an existing copy is only verified |
| `setup-macos.sh ROOT --engine BIN [--models DIR]` | the checkpoint and the drafter against the pins; the engine runs here, is Metal with the qwen4 family in EXL3, takes every server flag, has `lib/libtfgrammar.dylib`; writes `ROOT/engine.json` and `ROOT/config.json` (with the drafter's path) and prints the tool |
| `config.macos.example.json` | the tool config: `keep_loaded` true, `priority` 100, `idle_ttl_s` 600, `--vision --vision-urls --drafter`, `resident_bytes` from this Mac's measurement |
| `prompts.json` | `qwen3.8-27b`'s eight prompts (temperature 0, seed 7) |
| `baseline-macos.json` | this Mac's greedy replies to them, with the engine commit they came from |
| `bench_macos.py daemon\|record\|doc` | the measurement through a separate LocalRouter (pairing required, this tool alone): load, memory, prompts against the baseline, speed at ~2.5k and ~8k tokens, a cached next turn, idle unload; `--record` writes `results-macos.json` and the CHAT.md block |
| `results-macos.json` | the last recorded run's numbers and engine commit |
| `test_bench_macos.py` | `record` and `doc` without a GPU |
| `parity_macos.py run\|matrix`, `parity_images.swift` | feature parity against another Mac chat tool (images, tools, thinking, streaming, sampling fields, context limit, prompt cache, logprobs, n, drafter, `/v1/responses`, MCP chat): the same real requests to each through a separate LocalRouter, every request and reply kept, then a matrix. Functional checks, not evals |

```sh
tools/chat/qwen4-35b/fetch-macos.sh ROOT --models ~/models
tools/chat/qwen4-35b/setup-macos.sh ROOT --models ~/models --engine /path/to/zig-out/native/bin/tensorfold-native
# one model on the GPU at a time; the run starts its own daemon on 127.0.0.1:8191
python3 -I tools/chat/qwen4-35b/bench_macos.py daemon --bin zig-out/bin/localrouter --config ROOT/config.json \
  --out /tmp/qwen4-bench-N --record
```

A newer engine that changes a greedy reply fails the baseline checks: look at the differences, then record a new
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
