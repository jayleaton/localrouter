# Qwen3-TTS 12 Hz worker on macOS (Apple Silicon, MLX)

A `cmd` worker (see [the cmd adapter](../../../docs/ARCHITECTURE.md#any-program-the-cmd-adapter)) for Qwen3-TTS on
Apple Silicon: text to speech at 24 kHz, whole or streamed, with nine named speakers and emotion/style instructions
(`mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit`), and voice cloning from a reference clip and its transcript
(`mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16`). Both are Apache-2.0 and run through [mlx-audio](https://github.com/Blaizzy/mlx-audio)
0.6.13 on Metal. It is the lightweight Apache-2.0 complement to Drama 3 on the Mac: 3.74 GiB resident and 0.176 warm
RTF against Drama 3's 29.25 GiB and 0.602.

| File | Does |
| --- | --- |
| `worker.py` | the worker: `load`, `generate` (speech or clone), `exit`, soft cancel on SIGUSR1, streaming WAV, memory accounting |
| `fetch_model.py` | downloads the pinned MLX pack and checks every file's sha256 (stdlib only) |
| `fetch.sh` | the venv from `uv.lock`, then the weights (`--variant customvoice|base`) |
| `pins.json` | both packs' revisions, licences and file digests |
| `pyproject.toml`, `uv.lock` | the macOS arm64 Python 3.12 environment (mlx 0.33.0, mlx-audio 0.6.13, numpy 2.6.0) |
| `config.example-macos.json` | the two Mac tool entries: CustomVoice (default speech) and Base (voice cloning) |
| `baseline.py` | drives the worker over its protocol: load, per-speaker lines, voice switches, interval sweep, clone, memory |
| `test_worker.py` | protocol and unit tests against a fake model (no weights, no GPU) |
| `receipts/macos.json` | the measured M5 Ultra receipt |

## Sources and licences

| Part | Source | Licence |
| --- | --- | --- |
| CustomVoice pack | [`mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit@41d3337`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit/tree/41d3337e8b7f2843a75841595fc14e4b9a7a4b96), 3,080,141,538 B | Apache-2.0 |
| Base pack | [`mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16@1eccf1c`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16/tree/1eccf1cb2519b5a4e8a95b5f0544f3303568164f), 2,516,143,009 B | Apache-2.0 |
| Runtime | mlx 0.33.0, mlx-audio 0.6.13, numpy 2.6.0 (pinned in `uv.lock`) | MIT / Apache-2.0 |

## Install

```sh
tools/speech/qwen3-tts/fetch.sh ROOT --variant customvoice   # venv + 1.7B CustomVoice 8-bit
tools/speech/qwen3-tts/fetch.sh ROOT --variant base          # venv + 0.6B Base bf16
```

Then a tool entry like `config.example-macos.json`: `cmd` is `ROOT/venv/bin/python -I tools/speech/qwen3-tts/worker.py`,
`weights` is `ROOT/models/<dir>`, and `options.variant` selects the pack. Tests without a model:
`ROOT/venv/bin/python -I tools/speech/qwen3-tts/test_worker.py`.

## Protocol and options

```
{"op":"load"} -> {"ok":true,"resident":<bytes>,"cancel":"signal"}
{"op":"generate","id","dir","request":{"speech":{"input","voice","speed","preset","seed","stream",
    "references","voice_references","clone"}}}
  -> {"progress":{...}}* then {"ok":true,"files":["speech.wav"],"seed":<n>,"ms":<ms>,"finish_reason":"stop"}
  -> a clone: {"ok":true,"files":["voice.json"],"seed":0,"ms":<ms>}
SIGUSR1 during a generate -> {"ok":false,"type":"cancelled"} (still loaded)
{"op":"exit"}
```

Options: `variant` (`customvoice` | `base`), `voices`, `default_voice`, `streaming_interval` (0.32 s), `max_input_chars`
(4096), `instructions` (a template with one `{s}`), `verify` (`size` | `sha256` | `none`), `clone_rate` (24000) and
`clone_working_bytes`. The daemon's own limits (`min_speed`, `max_speed`, `stream`, `references`, `presets`) are
declared in the config; the worker refuses anything the model cannot honour with `invalid_request_error`.

- **Speakers.** CustomVoice lists the nine released speakers (Ryan, Aiden, Vivian, Serena, Uncle_Fu, Eric, Dylan,
  Ono_Anna, Sohee); names are matched case-insensitively. Base has no preset speakers: it speaks with its built-in
  voice when no reference is given, or clones one from `voice_references`.
- **Instructions.** Qwen3-TTS takes a separate `instruct` field, while LocalRouter writes `instructions` into `input`
  through the tool's template. The config uses `"⟦{s}⟧ "`; the worker splits that prefix back out and passes it as
  `instruct`, so the direction is not spoken. The daemon refuses instructions containing `⟦` or `⟧`, control
  characters, or `<|`, and caps them at 500 characters.
- **Speed and presets.** mlx-audio does not implement a speed factor here, so the config declares speed 1 only; there
  are no presets.
- **Streaming.** `stream: true` writes a canonical 44-byte WAV header with placeholder sizes, then each PCM16 chunk as
  it is decoded, and fixes the sizes at the end. The daemon forwards each new run of samples as HTTP chunks.
  `streaming_interval` is the model's chunk interval (0.32 s default; 0.16 s lowers first audio to ~0.066 s, 2.0 s
  raises it to ~0.45 s).
- **Voice cloning (Base).** `clone.json` holds `{name, references: [{audio, text}]}` at the tool's `clone_rate`
  (24000 Hz, mono 16-bit WAV). Qwen3-TTS clones from audio and transcript, not discrete codec codes, so `voice.json`
  stores each reference as one row of 16-bit PCM samples in the daemon's integer grid (`frames` = sample count).
  `voice_references` reconstructs the waveform and transcript; several references are concatenated in order. The
  daemon reads a saved voice file with a 16 MB limit (the clone job's `voice.json` is read up to 64 MB); 60 s at
  24 kHz is about 8.6 MB of JSON. Up to eight references are accepted.
- **Cancel and memory.** SIGUSR1 interrupts a decode and replies `cancelled`; the model stays loaded. `resident` is
  the process's physical footprint (`proc_pid_rusage`), measured after the warm-up decode; MLX's cache is cleared after
  every job so only the model stays resident.

## Measured on M5 Ultra (2027-01-01)

Apple M5 Ultra, 96 GiB, macOS 27.3.1, mlx 0.33.0, mlx-audio 0.6.13, under the machine's GPU lock. Commands:
`ROOT/venv/bin/python -I tools/speech/qwen3-tts/baseline.py --weights $WEIGHTS --out $OUT --variant customvoice` and
`--variant base --ref-audio $REF --ref-text $TEXT`. Five lines of `tools/speech/drama3/compare-texts.txt` per speaker,
streamed at 0.32 s; warm figures are lines 2–5.

### CustomVoice 1.7B 8-bit (3.08 GB pack)

| | |
| --- | --- |
| Load to ready (load + warm-up) | **1.40 s** |
| Resident after load | **4,020,456,496 B (3.74 GiB)** baseline; 4,099,542,064 B through the daemon |
| Peak footprint (whole run) | **7,914,196,160 B (7.37 GiB)** |
| Warm first audio p50 | **0.064–0.068 s** (per speaker) |
| Warm RTF p50 | **0.175–0.178** (per speaker 0.175–0.178; range 0.173–0.180) |
| Voice switch, first audio p50 (round-robin, 2 rounds × 6 speakers) | **0.068 s** (max 0.068 s) |
| Whole reply (one line, non-streamed) | 0.973 s total, RTF 0.162 |
| Instructed line (`⟦whispering, nervous⟧`) | first audio 0.065 s, RTF 0.180 |
| Streaming interval sweep (one line) | 0.16 s: 0.066 s / RTF 0.174; 0.32 s: 0.066 s / 0.176; 0.64 s: 0.068 s / 0.175; 2.0 s: 0.068 s / 0.176 |
| Quality (Parakeet transcribing the generated WAVs) | WER 0.000–0.071 on the six normal lines (Aiden 0.000; Eric/Ryan/Serena/Uncle_Fu/Vivian 0.071, mostly "20" vs "twenty" and one "cattle" for "kettle"); instructed line 0.400 ("Uh uh. I'm fine. Thank you.") |
| Greedy parity (temperature 0, same text twice) | identical PCM |

Against the Drama 3 baseline (M5 Ultra, R5): warm RTF **0.602 → 0.176** (3.4× faster), voice switch **0.551 s → 0.068 s**
(8.1× faster), load **4.96 s → 1.40 s**, resident **29.25 GiB → 3.74 GiB** (7.8× smaller), and licence FACL v1.0
(non-commercial, no Hosted Service) → **Apache-2.0**.

### Base 0.6B bf16 (2.52 GB pack)

| | |
| --- | --- |
| Load to ready | **1.18 s** |
| Resident after load | **3,497,167,560 B (3.26 GiB)** |
| Peak footprint | **5,776,263,952 B (5.38 GiB)** |
| Clone encode (5.855 s reference, 140,520 samples at 24 kHz) | **0.023 s** |
| Cloned voice, first audio (first line) | 0.135 s |
| Cloned voice, warm first audio p50 | **0.113 s** |
| Cloned voice, warm RTF p50 | **0.203** (range 0.198–0.205) |
| Built-in voice (no reference) | first audio 0.068 s, RTF 0.186 |
| Clone quality (Parakeet on the first cloned line) | WER 0.000 |

## Tests

```sh
ROOT/venv/bin/python -I tools/speech/qwen3-tts/test_worker.py
```

Covers load/resident, whole and streamed WAV output, instruction splitting, voice case/default, refusals (unknown
voice, speed, preset, references, clone on CustomVoice, empty input), cancel, stats, Base clone → `voice.json` → cloned
speech, bad clone rate, Base no-reference speech, and the real worker protocol over stdin/stdout with a fake
`mlx_audio` package (14 tests).

## Limits and not verified

- Mac (Apple Silicon) only; measured on one M5 Ultra. No TensorFold engine is involved: this is the MLX baseline.
- Speed is fixed at 1; no presets; CustomVoice cannot clone; Base has no named speakers.
- Long-form segmentation and the silence guard are not implemented; the model's own EOS ends a reply.
- Voice cloning stores PCM samples in `vq_codes` (one row) because the model clones from audio + transcript; a voice
  file is capped by the daemon at 64 MB.
- Speaker similarity, real-person clips, and co-residence with the chat model were not measured.
