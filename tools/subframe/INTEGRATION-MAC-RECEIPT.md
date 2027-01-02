# Mac SubFrame Integration Receipt (R7)

Date: 2027-01-01. Branch: `feat/subframe-mac-integration` (from `origin/main` at `8541d9b`).
Hardware: Apple M5 Ultra (96 GiB unified memory, 77.8 GiB / 79,626 MiB wired ceiling), macOS 27.

## Merged branches

| Lane | Branch | Tip | Merge commit |
| --- | --- | --- | --- |
| R1 | `feat/subframe-baseline-mac` | `f588dc7` | `52a4b78` |
| R3 | `feat/subframe-mac-qwen38-27b` | `b4bb9cd` | `ec73c2c` |
| R2 | `feat/subframe-mac-qwen4-35b` | `8a9ddf1` (incl. `f3de991`) | `ec21431`, `7cf02e3` |
| R4 | `feat/subframe-mac-inkling-knowline` | `3b824d9` | `3417b02` |
| R5 | `feat/mac-speech-subframe-opt` | `deff21a` | `107e0fa` |
| R6 | `feat/mac-media-3d-opt` | `28f4839` (incl. `83544b9`) | `57f5560` |
| R8B | `feat/mac-newer-media-speech-eval` | `66b1952` | `119d227` |

R8A (`feat/subframe-mac-muse-glimmer-30b`) is pending Pass 2 and is not part of this integration.

## Conflicts resolved

- `docs/dev/MAC-PORT.md` (R5, R6, R8B): combined the R5 Drama 3 / Whisper 0.75 GiB working booking with the R6
  Qwen-Image MLX-Serve 26.12.6 and Idol native rows and the R8B Qwen3-TTS / FLUX.2 klein rows; updated the memory
  policy and on-demand table for the SubFrame chat bookings.
- `deploy/profiles/mac-apple-silicon.json` auto-merged R4/R5/R6; SubFrame wiring was added for Qwen3.8-27B and
  Qwen4-35B-A3B and the chat bookings were split into resident and working bytes.
- No other conflicts.

## Engine wiring

- `qwen3.8-27b`, `qwen4-35b-a3b` and `Inkling-2-Mini` use the R1 `subframe` engine adapter
  (`engine: "subframe"`) with per-model `subframe.toml` manifests, the shared `SUBFRAME_BIN`, and the measured
  resident/working bookings.
- `knowline-4b` remains `engine: "openai_server"` because its System One front end serves `/v1/systemone`; the
  SubFrame adapter serves chat completions only. It still loads the SubFrame Metal Zig core via `--core`.
- `idol-native` is the Mac profile's `image_to_3d` model (a `cmd` worker using TensorFold Metal
  `tf-idol-generate` with `preprocess: "native"`, 0.25 GiB resident + 3.00 GiB working); the PyTorch `idol`
  remains the disabled fallback in `tools/asset3d/idol/config.example.json`.
- `tools/chat/inkling2-mini/check_args.py` now validates an `engine: "subframe"` tool's options against the
  recipe's launch JSON (flag-set comparison), with a refusal test in `test_check_args.py`.

## Test results

- `zig build test --summary all`: **74/74 passed, 0 failures**. The R1 guard for the Linux-only `minimax_h3` test
  is present; on macOS the CUDA engine is absent and the test skips instead of failing.
- `RENDER_ONLY=1 bash deploy/mac/install.sh`: valid JSON, zero unresolved `@...@` placeholders, for both the
  default selection (6 models) and the all-models selection (8 models).
- Python unit tests across `tools/` (Mac speech/media/3D and shared suites):

| Suite | Result |
| --- | --- |
| `tools/chat/inkling2-mini/test_check_args.py` | 9 tests OK |
| `tools/chat/qwen4-35b/test_bench_macos.py` | 7 tests OK |
| `tools/asset3d/idol/test_worker.py` | 26 tests OK |
| `tools/image/flux2-klein/test_worker.py` | 15 tests OK |
| `tools/image/qwen-mlx/test_worker.py` | 19 tests OK |
| `tools/speech/qwen3-tts/test_worker.py` | 14 tests OK |
| `tools/speech/drama3/test_worker_macos.py` | 5 tests OK |
| `tools/speech/drama3/test_qualify.py` | 5 tests OK |
| `tools/speech/openai_audio/test_worker.py` | 0 failures (portable process-alive check for macOS) |
| `tools/comfyui/test_worker.py` | all passed (portable process-alive check for macOS) |
| `tools/speech/kitten/test_kitten_worker.py` | 12 tests OK (1 skipped) |
| `tools/video/wan/test_worker.py` | 12 tests OK |
| `tools/video/wan/test_fetch.py` | 4 tests OK |
| `tools/decide/knowline/macos/test_serve_mlx.py` | 7 tests OK (skipped=7; front-end snapshot absent) |
| `tools/install/test_check_hashes.py` | 0 failures |
| `tools/install/test_cuda_redist.py` | 4 tests OK |
| `tools/install/test_hf_pinned.py` | 0 failures |
| `tools/spark/jarvis/test_client_check.py` | 2 tests OK |

The `tools/twin` kernel-port tests are CUDA/GB10-specific (they require CUDA, Triton and Pillow) and are outside
the Mac speech/media/3D scope.

## Memory budget (rendered config and profile)

Bookings from the rendered `deploy/mac/config.json` and `deploy/profiles/mac-apple-silicon.json` (GiB = 2^30 B):

| Model | Engine | Resident | Working | Residency (default) | Measured basis |
| --- | --- | ---: | ---: | --- | --- |
| `qwen3.8-27b` | subframe | 16.75 | 13.25 | always (on_demand when qwen4 is selected) | 16.66 loaded / 29.69 peak at 4 streams, 33792 context |
| `qwen4-35b-a3b` | subframe | 34.00 | 9.00 | optional; always when selected | 33.81 loaded / 42.74 peak at 8 streams, 32768 context |
| `Inkling-2-Mini` | subframe | 22.00 | 0.00 | optional; on_demand when selected | carried from the earlier recipe; SubFrame receipts have no memory measurement |
| `fishaudio/drama-3` | cmd | 29.25 | 0.00 | always | 31,406,948,352 B booked |
| `whisper-large-v3-turbo` | cmd | 3.25 | 0.75 | always | 3.2 GB resident, 3.47 GB peak |
| `knowline-4b` | openai_server | 9.45 | 0.00 | on_demand | 9.10 GiB loaded / 9.20 GiB peak; peak + 256 MiB |
| `qwen-image-2.1-turbo` | cmd | 9.50 | 6.50 | on_demand | 9.87 GB resident; +2 GiB per reference image |
| `idol-native` | cmd | 0.25 | 3.00 | on_demand | 13 MB resident / 2.78–2.98 GB peak; 0.03 s load, ~30 s asset |

Default warm set (qwen3.8-27b, Drama 3, Whisper): 49.25 GiB resident + 14.00 GiB working = **63.25 GiB**.
On-demand beside it (booked): KnowLine 58.70 GiB (72.71 GiB with spare-room headroom), Qwen-Image text-to-image
65.25 GiB, image edit 1 reference 67.25 GiB, image edit 2 references 69.25 GiB, Idol-native 52.50 GiB (PyTorch Idol
fallback 61.75 GiB). All fit under the 77.8 GiB wired ceiling.

All-models selection (qwen4-35b-a3b warm, qwen3.8-27b on demand): warm set 66.50 GiB resident + 9.75 GiB working =
**76.25 GiB**. On-demand extras: qwen3.8 96.50 GiB, Inkling 88.50 GiB, KnowLine 85.70 GiB with headroom, Qwen-Image
82.50 GiB (over 77.8 GiB by the conservative bookings), and Idol-native 69.75 GiB (fits). Live admission uses actual
wired memory: the smoke loaded all models and recorded one eviction (Qwen-Image evicted for qwen4: needed 44,032 MiB,
30,246 MiB free in the budget, host 57,880 MiB available, 3,072 MiB reserve), then reloaded Qwen-Image cleanly.

## Live daemon smoke (ports 19170–19179, GPU lock serialized, max 10 min per slot)

The integrated release daemon was booted on loopback port 19170 (Drama 3 on 19179) with the rendered all-models
config and the existing installed model/venv/qualified roots. All GPU slots ran under the host GPU lock.

- **Boot / models:** `/health` ok; `/v1/models` listed all 8 models with their capabilities; warm models loaded
  (qwen4-35b-a3b, Drama 3, Whisper).
- **Chat (slot 1):** qwen4-35b-a3b 2.759 s ("ready"), streamed "1, 2, 3, 4, 5!" in 0.589 s with `[DONE]`;
  qwen3.8-27b 15.184 s ("ready"); Inkling-2-Mini 11.162 s ("ready", 128 max tokens, 205 reasoning chars);
  qwen3.8-27b second request 2.679 s with 19 cached prompt tokens. No evictions (actual wired memory fit).
- **Speech (slot 2):** Drama 3 TTS 1.232 s, 176,172-byte WAV; Whisper STT 122 ms, exact transcript
  "Hello from the integrated Mac stack."; 6 named voices listed.
- **Decision / image / eviction (slot 3):** KnowLine decide 3.209 s (route `generate_image` 0.9978, noul 0.023,
  urgency score 0.46); Qwen-Image text-to-image 4.283 s, 627,300-byte PNG, seed 42; Qwen-Image edit 4.246 s,
  496,302-byte PNG; qwen4 reload chat 16.138 s ("ready"); **evictions=1** (Qwen-Image evicted for qwen4).
- **3D / reload (slot 3b + idol-native promotion):** Idol-native (the Mac profile's `image_to_3d`) completed in
  10.556 s at 10 steps / 32,768 Gaussians (PLY, asset/manifest/input URLs present, manifest runtime
  `backend: tensorfold`, `preprocess: native`); qwen4 reload chat 7.972 s; Qwen-Image reload 8.041 s, 627,300-byte PNG.

The smoke used the existing R5-qualified Drama 3 root whose pins hash matches the merged `pins-macos.json`; a
production deploy reruns the profile steps to rebuild and qualify the Drama 3 engine.

## Public hygiene

Commit author: Jay Leaton <58495321+jayleaton@users.noreply.github.com>. Zero AI trailers, zero private IPs,
hostnames, usernames, local paths or secrets in tracked files. No push, PR or upload performed.

## Defaults taken

- Mac profile uses the measured 4-stream / 33792-context envelope for qwen3.8-27b (16.75 GiB resident + 13.25 GiB
  working) so the default warm set leaves room for KnowLine and media models under 77.8 GiB; the standalone recipe
  manifest remains 8 streams / 57344 context.
- Chat bookings split into resident (measured loaded footprint) and working (peak minus loaded), rounded up to
  0.25 GiB; qwen4-35b-a3b books 34.00 + 9.00 GiB.
- KnowLine-4b stays on `openai_server` (System One front end); the other three SubFrame chat models use the
  `subframe` adapter.
- Inkling-2-Mini's 22 GiB booking is carried from the earlier recipe because the SubFrame receipts do not include a
  memory measurement.
- R8B recipes (Qwen3-TTS, FLUX.2 klein) are merged as recipes; they are not added to the Mac profile/config by R8B.
- The two Linux-only `/proc` process-alive checks in the openai_audio and comfyui tests were made portable so the
  Mac test suites pass.
- Promoted R6's `idol-native` into the Mac profile/config as the `image_to_3d` default; the profile builds
  `tf-idol-generate` from TensorFold `f0490dad5` + `tools/asset3d/idol/patches/0001-birefnet-alpha-bilinear-fma.patch`.
- Added `HF_HUB`, `INKLING_MODEL`, `QWEN4_MODEL`, `QWEN4_DRAFTER`, `IDOL_NATIVE_BIN` and `IDOL_TF_SRC` to the
  profile env block so bootstrap exports them; fixed the qwen3.8 setup invocation to `sh` (POSIX shell script).
