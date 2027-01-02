# Qwen-Image 2.1 Turbo worker (macOS, MLX-Serve)

A `cmd` worker for Qwen-Image 2.1 Turbo: text to image and instruction edits of one to five input images, on Apple
Silicon. It starts MLX-Serve (a native Zig/MLX server) on 127.0.0.1 and is its client, the "model's own server" shape
of docs/ARCHITECTURE.md. The kind is `image`; the capabilities are `text_to_image` and `image_edit`.

| File | Does |
| --- | --- |
| `qwen_mlx_worker.py` | the worker: `load`, `generate` (writes `0.png`, …), `exit`, soft cancel on SIGUSR1 |
| `fetch.sh` | downloads the pinned MLX-Serve binary, the pack (`--pack q8|q4`) and the worker venv; checks every digest |
| `pins-macos.json` | the MLX-Serve release pin and the 8-bit pack; `pins-macos-q4.json` is the 4-bit pack |
| `baseline.py` | drives the worker through the protocol, times the fixed cases, samples physical footprint and `/props` |
| `test_worker.py` | protocol and unit tests against a fake MLX-Serve (no model, no GPU) |
| `config.example.json` | the Mac profile's tool entry: 4-bit pack, 8 steps, 5 references, measured bookings |

## Sources and licences

| Part | Source | Licence |
| --- | --- | --- |
| Runtime | MLX-Serve 26.12.6 release binary `mlx-serve-bin-macos-arm64.tar.gz`, sha256 `0fc4cddd1fdb2ec8735685be384a15e49909de6186fb05c8b172ffdd93635fdf` (source `a00efdb9d1a65c1dbfd7ba9433ed2ab041bad42c`) | MIT; bundled MLX libraries Apache-2.0 |
| 4-bit pack (the Mac profile's) | `ddalcu/Qwen-Image-2.1-Turbo-MLX-Serve-4bit@394f9477`, 10.5 GB | Qwen Research License Agreement: non-commercial research or evaluation only |
| 8-bit pack (alternative) | `ddalcu/Qwen-Image-2.1-Turbo-MLX-Serve-8bit@214ca346`, 17.7 GB | Qwen Research License Agreement |
| Worker Python | Pillow 13.0.0 (`requirements-macos.txt`, hashes required) | HPND |

The checkpoint is `Qwen/Qwen-Image-2.1-Turbo`; the packs keep its own unshifted eight-node `sample_sigmas` schedule
(8 steps). MLX-Serve 26.10.2 is the first release that runs that schedule on Turbo, so the worker refuses older.

## Install

```sh
tools/image/qwen-mlx/fetch.sh ROOT --pack q4     # binary, 4-bit pack, venv; without --pack the 8-bit pack
```

Then a tool entry like `config.example.json`. Tests without a model: `ROOT/venv/bin/python -I
tools/image/qwen-mlx/test_worker.py`.

## Protocol and options

```
{"op":"load"} -> {"ok":true,"resident":<bytes>,"cancel":"signal"}
{"op":"generate","id","dir","request":{"image":{"prompt","width","height","n","seed","steps",
    "references":["ref_0.png",…],"mask":"mask_0.png"}}}
  -> {"progress":{"phase":"denoise","step":k,"of":8}} …
  -> {"ok":true,"files":["0.png",…],"seed":7,"ms":…}
SIGUSR1 during a generate -> {"ok":false,"type":"cancelled"} (still loaded)
{"op":"exit"}
```

Options: `pack` (`q4` | `q8`), `server` (the mlx-serve binary), `max_side` (1360), `max_pixels` (1048576),
`edit_refs` (5), `steps` (8), `alpha` (true), `w8a8` (false), `warmup` (true: a 256x256 image at load),
`port` (0: free), `load_timeout_s` (600), `verify` (`size` | `none`). `reference_working_bytes` is the daemon's
option; the worker leaves it alone.

The worker applies the Spark tool's rules itself: `max_side` / `max_pixels` on the output, steps 0 or 8, `n` images
with seeds `seed`, `seed+1`, …, up to `edit_refs` (at most 5) input images in order (the first is edited), an edit
without a size gets the last image's shape at about one megapixel within the limits, inputs under 32 pixels a side or
past 4:1 are refused, and a mask (alpha 0 where the edit goes) keeps the first image where it is opaque. `guidance`
and `negative_prompt` are not used. Output is RGBA with `prompt` and `seed` text chunks; the daemon adds the
machine-generated label. Cancel closes the stream and MLX-Serve stops at its next step; a dead server takes the worker
with it (the daemon restarts the model).

## Measured (2027-01-01, M5 Ultra, 96 GiB, macOS 27.2)

`ROOT/venv/bin/python -I tools/image/qwen-mlx/baseline.py ROOT OUT --pack q4` under the GPU lock. Memory is
`ri_phys_footprint` of the worker plus its `mlx-serve` child, sampled every 50 ms; `/props` is MLX's own figure.
The baseline keeps `--w8a8` off.

| Case | Inputs | Seconds (seed 7) | Peak footprint (worker + server) |
| --- | --- | --- | --- |
| load, cache warm | | 1.10 | 11.31 GB |
| load, cache cold (after `purge`) | | 1.97 | 11.30 GB |
| text to image 1024x1024 | | 8.33 | 18.05 GB |
| edit "make it night time…" | woman | 10.02 | 18.03 GB |
| edit "…wearing the red beanie from image 2" | woman, hat | 12.63 | 18.67 GB |
| edit "…sitting in the armchair of the room in image 5…" | all five | 22.21 | 27.71 GB |
| masked edit "give her a bright yellow sweater" | woman + mask | 10.13 | 17.73 GB |

Resident after load is 9.87 GB (`/props` active 9.86 GB); `/props` `peak_bytes` is 9.89 GB for a 1 MP image and
4.93 to 5.21 GB for the edits, after the text encoder is freed. The physical footprint includes MLX's 6.4 GB
buffer-pool cache.

- **26.10.3 vs 26.12.6 (same 4-bit pack, `--no-w8a8`).** 26.12.6 is faster on edits (edit1 10.02 vs 10.81 s, edit2
  12.63 vs 13.63 s, edit5 22.21 vs 23.35 s, mask 10.13 vs 10.86 s), the same on text to image (8.33 vs 8.32 s), lower
  in memory (resident 9.87 vs 9.97 GB, load footprint 11.30 vs 12.09 GB, t2i peak 18.05 vs 18.15 GB), and faster to
  load (cold 1.97 vs 2.06 s, warm 1.10 vs 1.24 s). The images agree closely (PSNR 37.95 dB t2i, 45.44 dB edit1,
  37.81 dB edit2, 20.96 dB edit5, 48.17 dB mask; the lower edit5 is the sampler's own chaos); the mask keeps every
  opaque pixel exactly (0 differing kept pixels).
- **`--w8a8` on (lossy int8 x int8 DiT linears).** 1024x1024 text to image 4.73 s (1.76x), edit1 8.45 s, edit2
  10.38 s, edit5 19.47 s, mask 8.21 s; resident 12.93 GB, load footprint 16.22 GB, t2i peak 21.50 GB, edit5 peak
  30.83 GB. The images look right (the "LocalRouter" sign reads clearly, the edits match the prompts, the mask keeps
  every opaque pixel), but it costs about 3 GB resident and 3.5 GB peak. The Mac profile keeps it off so the 4-bit
  pack fits beside the warm set; set `w8a8: true` when memory allows.
- **Native TensorFold Metal.** `tf-qwen-image` is the denoiser only (bf16, 0.74 s a forward at 1344x768, 8 steps
  about 5.9 s); the Qwen3-VL prompt encoder, the VAE decoder, the VAE encoder and the edit path's reference latents
  and image slots are not ported to Metal. It is not a full text-to-image and edit engine, so MLX-Serve stays the Mac
  engine. With `--w8a8` on, MLX-Serve's 8-step denoise at 1024x1024 is about 4 s (4.4 s measured on 26.10.3),
  faster than the bf16 TensorFold denoiser alone, so a native port would need those missing pieces and a faster
  denoiser to be strictly better.

## Tests

```sh
ROOT/venv/bin/python -I tools/image/qwen-mlx/test_worker.py
```

The fake MLX-Serve covers lifecycle, memory, refusals, cancellation, failures, outputs, the `--w8a8` flag, the
version floor and the pinned-file checks.
