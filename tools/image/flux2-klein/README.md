# FLUX.2 klein 4B worker on macOS (Apple Silicon, MLX-Serve)

A `cmd` worker (see [the cmd adapter](../../../docs/ARCHITECTURE.md#any-program-the-cmd-adapter)) for FLUX.2 klein 4B
on Apple Silicon: text to image and instruction edits on MLX. It starts [MLX-Serve](https://github.com/ddalcu/mlx-serve)
26.12.6 (its `flux2` plugin) on 127.0.0.1 and is its client, the "models that wrap their own server" shape. The pack is
`mlx-community/flux2-klein-4b-4bit` (mflux's MLX layout: 4-bit affine DiT and text encoder, dense bf16 VAE with its
encoder, Qwen3 prompt encoder), Apache-2.0. It runs the distilled 4-step schedule, text to image, variation and
instruction edits with up to four in-context references (the primary plus three), and is the fast Apache-2.0 image
model on the Mac: 3.7 s for 1024² text to image and 4.59 GB resident against Qwen-Image 2.1 Turbo's 8.33 s and 9.87 GB.

| File | Does |
| --- | --- |
| `worker.py` | the worker: `load`, `generate` (writes `0.png`, …), `exit`, soft cancel on SIGUSR1, progress, mask composite |
| `fetch.sh` | downloads the pinned MLX-Serve 26.12.6 binary, the 4-bit pack and the worker venv (Pillow), checking digests |
| `pins.json` | the runtime pin and the pack's revision, licence and file digests |
| `requirements-macos.txt` | Pillow 13.0.0 with hashes |
| `config.example.json` | the Mac tool entry: 4-bit pack, 4 steps, 4 references, measured bookings |
| `baseline.py` | drives the worker over its protocol: load, fixed t2i/edit/mask cases, memory |
| `test_worker.py` | protocol and unit tests against a fake MLX-Serve (no model, no GPU) |
| `receipts/macos.json` | the measured M5 Ultra receipt |

## Sources and licences

| Part | Source | Licence |
| --- | --- | --- |
| Runtime | MLX-Serve 26.12.6 release binary `mlx-serve-bin-macos-arm64.tar.gz`, sha256 `0fc4cddd1fdb2ec8735685be384a15e49909de6186fb05c8b172ffdd93635fdf` (source `a00efdb9d1a65c1dbfd7ba9433ed2ab041bad42c`) | MIT; bundled MLX libraries Apache-2.0 |
| 4-bit pack | [`mlx-community/flux2-klein-4b-4bit@860e871`](https://huggingface.co/mlx-community/flux2-klein-4b-4bit/tree/860e87183ceb29e39627c0612ebd66d8ea66e68c), 4,619,702,304 B | Apache-2.0 (base `black-forest-labs/FLUX.2-klein-4B`) |
| Worker Python | Pillow 13.0.0 (`requirements-macos.txt`, hashes required) | HPND |

## Install

```sh
tools/image/flux2-klein/fetch.sh ROOT     # MLX-Serve 26.12.6, the 4-bit pack, the Pillow venv
```

Then a tool entry like `config.example.json`: `cmd` is `ROOT/venv/bin/python -I tools/image/flux2-klein/worker.py`,
`weights` is `ROOT/flux2-klein-4b-4bit`, and the server defaults to `ROOT/mlx-serve-macos-arm64/mlx-serve`. Tests
without a model: `ROOT/venv/bin/python -I tools/image/flux2-klein/test_worker.py`.

## Protocol and options

```
{"op":"load"} -> {"ok":true,"resident":<bytes>,"cancel":"signal"}
{"op":"generate","id","dir","request":{"image":{"prompt","width","height","n","seed","steps",
    "references":["ref_0.png",…],"mask":"mask_0.png"}}}
  -> {"progress":{"phase":"denoise","step":k,"of":4}} … then {"ok":true,"files":["0.png",…],"seed":7,"ms":…}
SIGUSR1 during a generate -> {"ok":false,"type":"cancelled"} (still loaded)
{"op":"exit"}
```

Options: `server`, `max_side` (1536), `max_pixels` (1048576), `edit_refs` (4, at most 4), `steps` (4), `w8a8`
(false: MLX-Serve's lossy int8 × int8 DiT linears stay off, the documented Mac baseline), `warmup` (true: a 256×256
image at load), `port` (0: a free one), `load_timeout_s` (600), `verify` (`size` | `sha256` | `none`).

- **Limits.** Sizes are multiples of 32 (FLUX.2 klein's crop grid), at least 256 a side, at most `max_side` and
  `max_pixels`. `steps` is 0 (the 4-step default) or 4. `n` is 1 to 4, seeds `seed`, `seed+1`, …; a seed wraps as u64.
  `guidance` and `negative_prompt` are not used: distilled klein runs guidance 1.0 without CFG. Output is RGB (FLUX.2
  has no alpha path).
- **Edits.** Input images in order (the first is edited, the others guide it) become MLX-Serve's `image` and
  `ref_images`; at most four in all. Without a size, MLX-Serve keeps the primary reference's own aspect at about one
  megapixel; an explicit size is honoured within the limits. Each input is conditioned at about one megapixel; one past
  4:1 or under 32 pixels a side is refused. WebP inputs are converted to PNG losslessly (MLX-Serve decodes PNG and JPEG).
- **Mask.** A mask (alpha 0 where the edit goes, as OpenAI's) keeps the first image wherever it is opaque: both are
  resized to the output (Lanczos, premultiplied for RGBA) and the mask's alpha blends the two, as on the Spark tool.
  The mask must be the first image's size.
- **Output.** MLX-Serve's PNG with `prompt` and `seed` text chunks added (pixels untouched); the daemon adds the
  machine-generated label.
- **Cancel and memory.** SIGUSR1 closes the connection; MLX-Serve stops at its next denoise step and stays loaded. A
  server that dies takes the worker with it (no reply; the daemon fails the job with 503 and starts the model again).
  `resident` is the larger of MLX's active bytes and the server's resident set; the server's own load pre-flight is off
  (`--skip-mem-preflight`) because LocalRouter's scheduler is the admission authority.

## Measured on M5 Ultra (2027-01-01)

Apple M5 Ultra, 96 GiB, macOS 27.3.1, MLX-Serve 26.12.6 (MLX 0.33.0), under the machine's GPU lock. Command:
`ROOT/venv/bin/python -I tools/image/flux2-klein/baseline.py $ROOT $OUT`. Memory is the physical footprint (`proc_pid_rusage`) of
the worker plus its `mlx-serve` child, sampled every 50 ms; `/props` is MLX's own figure. Seeds 7 and 8.

| Case | Inputs | Seconds (seed 7 / 8) | Peak footprint |
| --- | --- | --- | --- |
| load, warm-up included | | **1.36 s** | 10.77 GB (load) |
| text to image 1024×1024 | | **3.70 / 3.67 s** | 17.20 / 16.31 GB |
| edit1 "make it night time…" | woman | **8.02 / 7.74 s** | 16.67 / 17.45 GB |
| edit2 "…wearing the red beanie from image 2" | woman, hat | **10.31 / 10.20 s** | 17.74 / 17.58 GB |
| edit3 "…and holding the turquoise cup from image 3" | woman, hat, cup | **14.31 / 14.30 s** | 16.82 / 17.01 GB |
| edit4 "…with the dog from image 4 at her feet" | woman, hat, cup, dog | **18.60 / 18.55 s** | 16.75 / 17.05 GB |
| masked edit "give her a bright yellow sweater" | woman + mask | **7.79 / 7.78 s** | 17.63 / 16.63 GB |

- Resident after load is **4,590,127,952 B (4.59 GB / 4.28 GiB)**; `/props` active 4.59 GB, weights 4.61 GB. Peak
  footprint over the whole run is **17,738,143,408 B (17.74 GB / 16.52 GiB)**; the server alone peaks at 17.67 GB.
  `/props` `peak_bytes` is 14.84–14.95 GB per request (the physical footprint includes MLX's 6.4 GB buffer pool).
- **Mask check.** On `mask-7.png`, all 811,008 opaque pixels equal the first input exactly (0 differing); the 237,568
  clear pixels changed.
- **Quality.** Visual inspection of t2i, edit1, edit2, edit4 and mask is coherent and prompt-following; OCR of the
  1024² t2i sign reads "Local Runter" (the Qwen-Image 2.1 Turbo baseline's sign OCRs empty). The Qwen-Image baseline
  images are in `docs/dev/IMAGE-EDIT.md`.

Against Qwen-Image 2.1 Turbo (q4, MLX-Serve 26.12.6, R6 baseline): 1024² t2i **8.33 s → 3.69 s** (2.26× faster),
edit1 **10.02 s → 7.88 s** (1.27×), edit2 **12.63 s → 10.26 s** (1.23×), mask **10.13 s → 7.79 s** (1.30×), resident
**9.87 GB → 4.59 GB** (2.15× smaller), peak footprint **18.05–27.71 GB → 17.74 GB**, and licence Qwen Research
(non-commercial) → **Apache-2.0**. Qwen-Image 2.1 Turbo with `--w8a8` is 4.73 s t2i, 8.45 s edit1, 10.38 s edit2,
8.21 s mask; FLUX.2's baseline (no `w8a8`) is faster on t2i and comparable on edits. FLUX.2 caps edits at four
references; Qwen-Image supports five (edit5 22.21 s).

## Tests

```sh
ROOT/venv/bin/python -I tools/image/flux2-klein/test_worker.py
```

Covers lifecycle, memory, warm-up, t2i, edits (input order, WebP conversion, no-size primary resolution, explicit
size), mask compositing, refusals (references, steps, sizes, mask, inputs), cancel, server failures, old MLX-Serve
refusal, pinned-file checks and bad config (15 tests).

## Limits and not verified

- Mac (Apple Silicon) only; measured on one M5 Ultra. No TensorFold engine is involved: MLX-Serve is the Mac engine.
- Edits take at most four references (MLX-Serve's `edit_ref_cap`); Qwen-Image 2.1 Turbo remains the tool for five.
- No alpha/transparent output; no variation/strength field through LocalRouter's image request (MLX-Serve supports
  variation, the worker exposes text to image and edits).
- `--w8a8` was not measured on this pack; the baseline keeps it off.
- Qwen-Image-Edit-2511 is a different architecture (`QwenImageEditPlusPipeline`, 60-layer/24-head DiT) and is not
  supported by MLX-Serve 26.12.6's `qwen_image` plugin, which claims `qwen_image21` / `QwenImage21Pipeline`.
