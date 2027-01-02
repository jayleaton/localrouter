# Whisper large-v3-turbo worker on macOS (Apple Silicon, MLX)

The macOS counterpart of [the Spark worker](../README.md): the same `cmd` protocol, request fields, refusals and
`transcript.json`, with the same Silero gate. It runs Whisper through [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)
on the GPU (Metal) instead of transformers on CUDA. It has its own uv project and lock. The Linux worker, its
`uv.lock` and its pins are unchanged.

| File | Does |
| --- | --- |
| `worker.py` | the worker: `load`, `generate` (writes `transcript.json`), `exit`, soft cancel on SIGUSR1 |
| `mlx_core.py` | the one transcription code path (`transcribe(model, model_dir, dtype, samples, opts)`) and the gate |
| `check.py` | the worker over its protocol, real weights: failed loads hold nothing, lifecycle, refusals, transcript shape, memory after each job, soft and hard cancellation, a daemon that goes away; exit 1 on any failure |
| `bench.py` | cold load, resident and peak footprint, per fixture text/WER/CER/RTF, word timestamps, greedy, warm runs; `--compare` against another engine's transcripts |
| `fetch_model.py` | downloads the pinned MLX weights and checks their sha256 (stdlib only) |
| `pyproject.toml`, `uv.lock` | the macOS arm64 environment (nothing else resolves in it) |

## Setup

```sh
export UV_PROJECT_ENVIRONMENT=$HOME/.cache/localrouter-speech/venv-mlx   # outside the repository
uv sync --locked --python 3.12 --project tools/speech/whisper/macos
python3 -I tools/speech/whisper/macos/fetch_model.py   # -> ~/.cache/localrouter-speech/models/whisper-large-v3-turbo-mlx/<revision>/
curl -fL -o silero_vad.jit https://raw.githubusercontent.com/snakers4/silero-vad/5cd7945676eb32225748052e2e6a0580e4686a08/src/silero_vad/data/silero_vad.jit
shasum -a 256 silero_vad.jit   # e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720
```

A tool entry for the daemon:

```json
{"id": "whisper-large-v3-turbo", "kind": "transcription",
 "cmd": ["/Users/me/.cache/localrouter-speech/venv-mlx/bin/python", "/path/to/tools/speech/whisper/macos/worker.py"],
 "weights": "/Users/me/.cache/localrouter-speech/models/whisper-large-v3-turbo-mlx/a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
 "resident_bytes": 3489660928, "working_bytes": 805306368, "keep_loaded": true, "priority": 90, "lane": "realtime",
 "options": {"dtype": "float16", "threads": 4, "vad": "silero", "vad_model": "/path/to/silero_vad.jit"}}
```

The bookings are measured: the load reports a footprint of 3.12–3.19 GB and peaks at 3.47 GB (the 280 s file with word
timestamps under the 1 GiB MLX cache limit, down from 4.35 GB without it), so 3.25 GiB resident plus 0.75 GiB working
leaves headroom on both. The Mac profile
(`deploy/profiles/mac-apple-silicon.json`, model key `stt`) installs this venv, the weights and the VAD.

`options`: `dtype` auto|float16|float32 (auto is float16, the checkpoint's own precision), `threads` (torch CPU
threads, used by the gate), `max_new_tokens` (mlx-whisper's `sample_len`), `vad`, `vad_model` (as on Linux: the gate
must be configured or explicitly `"off"`). `device`/`attn` do not apply.

## Pins and why

| Pin | Why |
| --- | --- |
| Python 3.12 | as the Linux worker |
| mlx 0.32.4, mlx-whisper 0.4.3 | current releases, with macOS 14+ arm64 cp312 wheels; mlx-whisper is OpenAI's transcription algorithm (long-form, temperature fallback, DTW word timestamps) on MLX |
| torch 2.13.0 | the Silero gate only (TorchScript on the CPU), the Linux worker's release, from PyPI's macOS arm64 wheel |
| numpy 2.5.4 | as the Linux worker |

`[tool.uv] environments` restricts the lock to `sys_platform == 'darwin' and platform_machine == 'arm64'`.

Model: `mlx-community/whisper-large-v3-turbo` at revision `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb`, FP16
(`weights.safetensors` 1,613,977,612 B, `config.json`; sha256 in `fetch_model.py`). It is OpenAI's MIT checkpoint
converted to MLX. The conversion card declares no licence of its own. mlx-whisper's tokenizer (tiktoken) ships in the
pinned package, so nothing else is fetched.

## Decoding: the Linux policy in mlx-whisper's terms

| Linux (transformers) | macOS (mlx-whisper) |
| --- | --- |
| `temperature` (0.0, 0.2, …, 1.0), or the one requested temperature | the same |
| `condition_on_prev_tokens=False` | `condition_on_previous_text=False` (mlx defaults True) |
| `compression_ratio_threshold=1.35` (zlib ratio in token space) | `2.4` (the same rule on text, OpenAI's default; transformers documents 1.35 as its token-space equivalent) |
| `logprob_threshold=-1.0`, `no_speech_threshold=0.6` | the same |
| `decode: "greedy"`: one pass at temperature 0, no thresholds | the same (all three thresholds `None`) |
| `language` "" detects on the first 30 s | the same (mlx-whisper's own detection) |
| `prompt` → `prompt_ids` | `initial_prompt` |
| `timestamps: "word"` → cross-attention DTW over the alignment heads | mlx-whisper's `word_timestamps` (DTW over the checkpoint's 6 alignment heads) |
| seed → `torch.manual_seed` | `mx.random.seed` |

Two details make the outputs line up:

* **Audio up to 30 s is padded with silence.** mlx-whisper (like openai-whisper, and transformers' long-form loop)
  cuts each window to the audio's frames and pads the log-mel with zeros. Zero is not the log-mel of silence. With
  that padding, large-v3-turbo drops casing and punctuation on short clips: "mr quilter is the apostle of the middle
  classes and we…" against the recipe's "Mr. Quilter is the apostle of the middle classes, and we…". The Linux
  recipe pads the *audio* of a short request to 30 s. `mlx_core._ShortForm` does the same in the mel domain: it pads
  with a silent frame of the same log-mel. Longer audio keeps the zero-padded last window, as transformers does.
* **The weights must fit the config.** mlx-whisper's `load_model` copies whatever the file holds into the model, so a
  config that does not match would run with random layers. `mlx_core.load` uses MLX's strict `load_weights`: every
  tensor name and shape must match. The checkpoint's own `alignment_heads` are kept.

The gate is the Linux one, unchanged: the same pinned `silero_vad.jit` and vendored `get_speech_timestamps`
(`../vendor`, both sha256-checked), threshold 0.5, 250 ms minimum speech, 30 ms padding. It runs on the CPU while
the GPU decodes. A segment that overlaps no speech interval is dropped. mlx-whisper leaves empty or instantaneous
segments in its output as blank text; they are not sent.

Differences from the Linux worker:

* **Soft cancel.** The load reply says `"cancel": "signal"`, so the daemon's cancel sends SIGUSR1. The decode stops at
  its next Python step and Silero at its next 32 ms chunk. The reply is `{"ok":false,"type":"cancelled"}` and the
  model stays loaded. Protocol lines are never cut mid-write. A signal can arrive before the decode starts: the
  generate may still be unread on stdin, or its audio still being read. It is then held and honoured as the decode
  starts. A signal with no generate in hand raced a reply that was already sent, so it is ignored and can never cancel
  the next job.
* **A truncated WAV is refused.** If the data is shorter than its header says, the request is refused. The daemon
  already refuses such uploads.
* **A daemon that goes away.** macOS has no `PR_SET_PDEATHSIG`, so a thread checks `LOCALROUTER_PARENT` every second,
  also during a decode.
* **Warm-up.** After loading, the worker decodes a second of silence with word timestamps and the gate. That
  compiles the Metal kernels, numba's DTW and TorchScript's optimised Silero. The first word-timestamp request after
  a load took 2.4 s without it; with it, the first request is warm (0.18 s).
* **`resident` and memory.** `resident` is the process's physical footprint (`proc_pid_rusage`, what `footprint` and
  Activity Monitor report). On unified memory that includes the GPU buffers MLX holds. After every job the worker
  returns MLX's buffer cache to the system, so between jobs only the model stays resident.
* **Buffer cache limit.** `mlx_core.load` sets `mx.set_cache_limit(1 GiB)`; the 280 s word-timestamp peak falls from
  4.36 GB to 3.47 GB with identical transcripts and no slower decode (warm 5.9 s clip 0.135 s to 0.131 s).
* **`debug`** writes the segment tokens and times and the model's own transcript before the gate. The Linux worker
  also writes feature and score digests; those are twin.py's bit-level proof against transformers, which does not
  apply here.

## Mac reference baseline (M5 Ultra, 96 GiB, macOS 27.2, 2026-10-30)

This is a different engine from the Spark's, so its transcripts are a reference of their own (CONTRIBUTING.md,
engine correctness). They are not bit-identical to the Spark's. Measured with `bench.py` and `check.py` on
the fixtures from `tools/speech/fixtures` (LibriSpeech dev-clean and FLEURS, CC BY 4.0), under the machine's model
lock. The comparison engine is the Linux worker's own code path (`whisper_core.transcribe`: transformers 5.19.0,
`openai/whisper-large-v3-turbo` at its pinned revision, CPU float32, same gate) run on the same Mac. No Spark
transcript fixture exists to compare against.

| | |
| --- | --- |
| cold start (process start → load reply, warm-up included) | 1.51 s (weights in the page cache; the load itself 0.1–0.6 s) |
| resident after load (footprint) | 3.18 GB (2.96 GiB); MLX active 1.62 GB (the FP16 weights) |
| peak footprint over the whole run | 4.35 GB (4.06 GiB): the 280 s file with word timestamps |
| footprint after the run | 3.22 GB (MLX cache 0) |
| 5.9 s English turn, recipe / greedy (voice) / word timestamps | 0.134 s / 0.093 s / 0.174 s (warm, median of 3) |
| 10–23 s FLEURS clips (de, fr, es, ja, zh) | 0.14–0.24 s, RTF 0.008–0.017 |
| 60.8 s and 280 s long-form | 0.45 s (RTF 0.0074) and 1.76 s (RTF 0.0063) |
| silence 10 s / white noise 10 s | no text (the gate dropped 1 and 2 segments) |
| text identical to the transformers recipe | 15 of 18 fixtures; normalised WER 0 on 17, 0.016 on fr_fleurs_02 |
| greedy (voice) text identical to the recipe | 17 of 17 speech fixtures |
| WER against the human references | en 0–0.09 (LibriSpeech references are unpunctuated upper case; normalised), de/fr/es 0–0.035; CER ja 0, zh 0–0.048 |
| word timestamps | in order, inside the audio and their segments, one per text word, on every fixture |
| soft cancel (SIGUSR1 mid-decode on 280 s) | replied in 2 ms; the next request needed no reload |
| `check.py` | 45 of 45 |

The three that differ from the recipe: `en_librispeech_1272-128104-0001` (recipe "Nor is Mr. Quilter's manner…",
here lower case without punctuation; the same in float32, so not a precision effect), `speech_in_pink_noise_10db` (one
comma) and `fr_fleurs_02` ("pourraient être mieux servis", where the recipe has "pour être mieux servis"; the human
reference has "pourraient"). With word timestamps, the long-form text may differ from the same file without them. As
in openai-whisper, the next window then starts at the last word's end rather than at the last timestamp token.


## Optimized on the M5 Ultra (2027-01-01)

The pinned FP16 model and `mlx-whisper` 0.4.3 are unchanged; `mlx_core.load` sets a 1 GiB MLX buffer cache limit and
`working_bytes` is booked at 805,306,368 (0.75 GiB) beside the unchanged 3.25 GiB resident booking. Measured with
`bench.py`, `check.py` and a 50-request sequential soak, under the GPU lock alone.

| | Baseline (2026-10-30) | Optimized (2027-01-01) |
| --- | ---: | ---: |
| Peak footprint (280 s, word timestamps) | 4.36 GB (4.06 GiB) | 3.47 GB (3.23 GiB) |
| Warm 5.9 s clip, recipe / greedy | 0.135 s / 0.092 s | 0.131 s / 0.087 s |
| 280 s clip, recipe / word timestamps | 1.852 s / 2.519 s | 1.797 s / 2.398 s |
| Median fixture wall (recipe) | 0.148 s | 0.146 s |
| Transcripts identical on all 19 fixtures | — | yes (0 diffs) |
| `check.py` | 45 of 45 | 45 of 45 |
| Sequential soak (50 requests) | — | 50/50, 0 errors, 37 MB footprint drift |

**Newer STT evaluated (not adopted).**

- **Whisper large-v3-turbo q4** (`mlx-community/whisper-large-v3-turbo-q4@660c343`, 464 MB `weights.npz`): resident
  1.78 GB, peak 2.21 GB, median 0.143 s (FP16 0.148 s), 280 s 1.57 s (FP16 1.852 s), but mean WER 0.18 against FP16
  0.1615 and mean CER 0.0187 against 0.0162; `zh_fleurs_02` regressed from WER 0.667 / CER 0.048 to 1.0 / 0.095. Not
  strictly better on accuracy, so FP16 stays the default and q4 remains an opt-in needing its own qualification.
- **Qwen3-ASR-0.6B on TensorFold Metal** (`Qwen/Qwen3-ASR-0.6B@5eb1441`, TensorFold branch
  `upstream/lead/exlr8-qwen3-asr`, `tf-qwen3-asr-metal`): weights 1.46 GiB plus 0.23–1.04 GiB scratch, warm load
  0.24 s. A 5.86 s clip took 0.223 s (mel 41 ms, tower 22 ms, prompt 24 ms, decode 0.137 s at 190 tok/s) against
  Whisper's 0.135 s; 60.8 s took 3.93 s against 0.46 s; 280 s took 50.4 s (867 tokens at 20.3 tok/s) against 1.80 s.
  Mean WER 0.1513 against Whisper's 0.1615, mean CER 0.0404 against 0.0162; the 280 s clip was WER 0.0449 / CER
  0.0232 against 0.0449 / 0.0245. Comparable accuracy, much slower on long audio: not strictly better on accuracy and
  speed, so `mlx-whisper` stays. TensorFold has no Whisper core, and SubFrame's serving shell has no audio ingress or
  egress (its audio encoder and TTS codec kinds are extension tables, not `step()` execution), so there is no native
  Whisper engine to unify onto today. Receipts: `tools/speech/whisper/receipts/macos-opt.json`.

## Through the daemon (M5 Ultra, 2026-10-30)

The daemon was built from this branch (`zig build -Doptimize=ReleaseSafe` on `feat/mac-foundation`) and configured
with the tool entry above, `keep_loaded`, the `realtime` lane, and `stt.language` set to `auto` for the
qualification. The voice turns set their own language.

| | |
| --- | --- |
| `../qualify.py` (`/v1/audio/transcriptions` and MCP `transcribe_audio`: every fixture including the MP3/Opus/FLAC uploads, refusals, formats, cancel, release) | 83 of 83 |
| booked against measured | `keep_loaded` load reported 2,906–3,045 MiB (resident 3.12–3.19 GB); booking `resident_bytes` 3,489,660,928 plus `working_bytes` 805,306,368, against a 3.47 GB measured peak under the 1 GiB cache limit |
| cold HTTP request (released → loaded → transcript, 5.9 s clip) | 1.6–1.8 s |
| warm HTTP request, 5.9 s clip (recipe) | 0.13 s; repeats identical |
| MCP `cancel_job` on the 280 s file | 0.26 s (MCP polls every 250 ms); the tool stays `ready` and the next request is served without a reload |
| `release` | the tool unloads; 2.3–4.7 GB of available memory comes back (`vm_stat`, on a shared machine) |
| `../hearing.py`: the voice loop's hearing path over `/v1/realtime` (server VAD, early and final transcripts, greedy) | 6 turns in en/de/fr/ja, fixed language: all heard, WER 0–0.06 (CER 0 for ja); speech end → final transcript median 466 ms with `silence_duration_ms` 500 (VAD stop → transcript 0 ms: the early transcript was the final one) |
| the same, `auto` language, partials every 1 s | 4 turns in en/de/fr/es: languages detected, WER 0–0.03, 10–18 partials a turn, speech end → transcript median 590 ms |
| 10 s of silence over `/v1/realtime` | no turn started |
| daemon stopped with SIGTERM | the worker exited with it |

## Checks

```sh
V=$HOME/.cache/localrouter-speech/venv-mlx/bin/python
LOCK="python3 -I /path/to/gpulock.py"   # on a shared machine: whatever serialises model loads
$LOCK $V tools/speech/whisper/macos/check.py --weights $W --vad-model silero_vad.jit --fixtures ~/.cache/localrouter-speech/fixtures
$LOCK $V tools/speech/whisper/macos/bench.py --weights $W --vad-model silero_vad.jit --fixtures ~/.cache/localrouter-speech/fixtures
# with a daemon running this tool (keep_loaded, stt.language "auto"):
python3 -I tools/speech/whisper/qualify.py --url http://127.0.0.1:8190 --model whisper-large-v3-turbo --fixtures ~/.cache/localrouter-speech/fixtures --report out/qualify.json
python3 -I tools/speech/whisper/hearing.py --url http://127.0.0.1:8190 --fixtures ~/.cache/localrouter-speech/fixtures
python3 -I tools/speech/whisper/hearing.py --url http://127.0.0.1:8190 --fixtures ~/.cache/localrouter-speech/fixtures --auto --partial-ms 1000
```

Outputs go to `~/.cache/localrouter-speech/out/` (never the repository).
