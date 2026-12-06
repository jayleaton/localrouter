# Chat: Qwen3.8 27B, Inkling 2 Mini and Qwen4 35B-A3B on TensorFold

LocalRouter is one "Jarvis box" on a single GB10: a chat model that is always warm and does most of the work, with
image and video generation and speech to text and text to speech beside it. The chat model is
[TensorFold/Qwen3.8-27B-MLX-4bit](https://huggingface.co/TensorFold/Qwen3.8-27B-MLX-4bit) with the
[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) drafter, served by
[TensorFold](https://github.com/ashhart/TensorFold) 1.1.1's own OpenAI-compatible server (`tensorfold serve`, the
release binary `bin/tensorfold-native`). LocalRouter does not reimplement the model: it runs TensorFold's server as the
tool's worker and proxies requests to it.

**Status: qualified on DGX-01 (GB10)** by `tools/chat/qwen38-27b/qualify.sh`: TensorFold 1.1.1 by run2 at commit
685f517 on 2026-10-21, and 1.1.4 by the run at commit 37755e0 on 2026-10-25, each 273 of 273 checks with one named
exception (see [Exceptions](#exceptions)). The pin is 1.1.1: 1.1.4 was deployed on 2026-10-25 and taken back the same
day (see [Why not 1.1.4](#why-not-114-yet)). The deployed marker comes from the run on the deployed commit. Every
other machine runs qualify.sh itself: the tool is refused (503) on a host until its own marker says qualified.

| Run | Commit | Checks | Result |
| --- | --- | --- | --- |
| run1 | 6e83844 | 269 of 273 | not qualified: P1 and P2 stream vs whole `reasoning_content`, TensorFold's trailing `\n` (direct and through LocalRouter alike) |
| run2 | 685f517 | 273 of 273 | qualified, with `tensorfold-1.1.1-stream-reasoning-trailing-newline` used by exactly those four checks (599 vs 598 B, 352 vs 351 B, tail `\n`). Memory drop 20.0 GiB (configured 24 GiB); cold load 12.5 s; servers stopped on SIGTERM in 0.8 s |
| 1.1.4 | 37755e0 | 269 of 273, then 273 of 273 | TensorFold 1.1.4: the same four checks, the same bytes (599 vs 598 B, 352 vs 351 B, tail `\n`): the newline is still upstream's, so the exception (renamed `tensorfold-stream-reasoning-trailing-newline`) lists 1.1.4 beside 1.1.1, and compare passes with it. Every prompt's greedy reply (content, reasoning, tool calls, finish reason, token count) equals run2's on 1.1.1, 8 of 8. Memory drop 20.8 GiB |

Marker (sha256 `f64c573b5341c50d7d5fc4474c4b6e84df94d71eabe6c1d5ffd9f20748c5a61e`): `qualified: true`, host
`dgx-01`, GPU `NVIDIA GB10`, `pins_sha256` `3be3ea41…`, `tensorfold_sha256` `2e0103a5…`, 273 checks, `exceptions:
["tensorfold-1.1.1-stream-reasoning-trailing-newline"]`. Receipts on DGX-01 in `~/jarvis/qualify-chat/run2/` (manifest
`SHA256SUMS` `2c1f290d…`).

## What it serves

| | |
| --- | --- |
| Route | `POST /v1/chat/completions`, whole or streamed (`"stream": true`, server-sent events); MCP `chat` |
| Request | OpenAI's chat body. LocalRouter checks it is a JSON object with a non-empty `messages` array and a boolean `stream`, sets `model` to the tool id, and passes every other field through |
| Passed through | `messages` (system, user, assistant with `tool_calls`, tool), `tools`, `tool_choice`, `parallel_tool_calls`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `max_tokens`, `max_completion_tokens`, `stop`, `response_format` (JSON object or schema), `stream_options.include_usage`, `reasoning_effort`, `chat_template_kwargs` (`enable_thinking`), `thinking_budget` |
| Reasoning | on by default (the template's `xhigh`); `"reasoning_effort": "none"` or `"chat_template_kwargs": {"enable_thinking": false}` turns it off per request (MCP: `"reasoning": false`). The thinking arrives as `reasoning_content` |
| Reply | the server's own JSON or event stream, byte for byte (`data: [DONE]` ends a stream) |
| Refused by the server (400) | `n` other than 1, image/audio/video input, `logprobs`, malformed sampling fields, a bad `tool_choice`, a context overflow (`context_length_exceeded`) |

Errors keep LocalRouter's mapping: the server's 4xx (but 401/403) is a 400 with its message, its 503 (busy, draining)
a 503, anything else a 500. A server that is gone mid-request is a 503 and the next request starts it again. A stream
refused before its first event gets the plain JSON error; one that breaks off later ends with
`data: {"error": {...}}` and `data: [DONE]`.

## How it runs

The tool uses the compiled-in `openai_server` engine (`src/engines/openai_server.zig`; the protocol is in
[ARCHITECTURE.md](../ARCHITECTURE.md#a-models-own-server-openai_server)):

1. **Load.** The scheduler admits the model by `resident_bytes` against the budget, like every other model, and holds
   the host's GPU lock for LocalRouter as a whole ([The GPU lock](#the-gpu-lock)); the worker takes no lock. The
   worker picks a free loopback port, starts
   `tensorfold-native serve ... --host 127.0.0.1 --port {port} --name {id}` in its own process group with the server's
   output in the tool's log (`<data>/logs/qwen3.8-27b.log`), and polls `GET /health` every 250 ms until it answers 200
   (the server exiting first fails the load with its status). The load reply names the port.
2. **Requests.** The daemon POSTs each request to `127.0.0.1:{port}/v1/chat/completions` on its scheduler thread, one
   at a time like every LocalRouter job (the server runs `--parallel 1`), and writes the reply into the job directory
   as it arrives (`completion.json`, or `completion.sse` that the route forwards while it grows).
3. **Cancel.** A client that closes a stream, or `cancel_job`, closes that request's connection. The worker, the
   weights and the prompt cache stay loaded.
4. **Unload.** SIGTERM (TensorFold drains for `TF_DRAIN_S`, set to 5 s in the example), SIGKILL after
   `stop_timeout_s` (8 s). If the daemon dies, the worker kills the server before it exits.

The server reads the checkpoint and drafter from the Hugging Face cache that `fetch.sh` fills
(`HF_HUB_CACHE=/data/models/chat/hf`, `HF_HUB_OFFLINE=1`), pinned to their revisions by `refs/main`.

## Memory

| | |
| --- | --- |
| `resident_bytes` | **25,769,803,776 (24 GiB)**: the measured 21.1 GiB peak plus room for the 4 GiB prompt cache |
| `working_bytes` | 0: the server sizes its KV and prompt cache at start, inside the resident figure |
| Server flags | `--parallel 1 --prompt-cache-gib 4 --context 32768`, drafter on: one user at a time, as LocalRouter runs one job at a time |

Measured on DGX-01 (GB10) by the bring-up, `docs/dev/JARVIS-BRINGUP.md` (PR #16), TensorFold 1.1.1 (the pin then) at its
archive:

| Setting | Resident | Speed |
| --- | --- | --- |
| `--parallel 1 --prompt-cache-gib 2`, drafter | 19.2 GiB; 21.1 GiB with a 30k-token prompt | 29.9 s cold load; about 40 tok/s chat, 75 tok/s code; 1.5 s to first token at 1k tokens |
| TensorFold's defaults (8 parallel, 8 GiB prompt cache), drafter | 38.4 GiB | the same speed |
| `--parallel 1`, no drafter | 35.6 GiB | 13.3 tok/s |

A 30k-token prompt takes 120 s to its first token; a cached 20k-token conversation's next turn 0.61 s, and a 30k
conversation needs about 2 GiB of the prompt cache, so 4 GiB keeps one long conversation and its neighbours warm.

The scheduler cannot see a model server's memory: it plans with `resident_bytes` while the tool is loaded, so the
figure must cover the server's peak. TensorFold's CUDA server also sizes its window from `MemAvailable` less a reserve;
`--context 32768`, `--parallel 1` and `--prompt-cache-gib 4` bound it. `qualify.sh` samples `MemAvailable` every 0.5 s
during both of its server runs and reports the largest drop in `report.json`.

## Expected speed

**TensorFold 1.1.4 against 1.1.1** on DGX-01 (GB10), 2026-10-25: the same checkpoint, drafter and flags (`--context
32768 --parallel 1 --prompt-cache-gib 4`, drafter on), one server at a time in the order 1.1.1, 1.1.4, 1.1.4, 1.1.1,
beside the live service with its image and decision models unloaded and no other GPU process. `chat_bench.py`: fresh
prompts (a new nonce each), greedy; the footprint is the server process's nvidia-smi memory plus RssAnon and RssShmem
at 0.5 s.

| | 1.1.1 | 1.1.4 | |
| --- | --- | --- | --- |
| TTFT, 2.1k-token prompt | 3.09–3.12 s (676 tok/s) | 1.90–1.91 s (1,102 tok/s) | 1.63x |
| TTFT, 8.1k | 15.04–15.08 s (538 tok/s) | 7.36–7.38 s (1,098 tok/s) | 2.04x |
| TTFT, 30.1k | 125.4–125.8 s (240 tok/s) | 29.38–29.39 s (1,024 tok/s) | 4.27x |
| Decode, 512 tokens (chat and code, 3 runs each a server start: 12) | 37.3–47.7 tok/s, mean 44.4 | 47.5–52.9 tok/s, mean 49.6 | +12% |
| Load (warm page cache) | 13.7–19.6 s | 14.3 s (92.5 s at its first start on the box) | |
| Peak footprint, with the 30k prompt | 22.7 GiB (18.2 GiB of it device) | 22.6 GiB (19.4 GiB device) | the same |

Both versions answer every fixed prompt of the qualification with the same bytes (above). A new executable misses
TensorFold's cache of measured decode-window costs (keyed by the executable) and measures them once, which is the
likely cause of 1.1.4's slow first start; later starts took 14 s.

### Why not 1.1.4 yet

The table above has only fresh prompts. A conversation's next turn is the voice loop's every turn, and there 1.1.4 is
slower: its prompt cache resumes only at its 4,096-row prompt chunks, so a conversation shorter than 4,096 tokens is
prefilled again from the start each turn. On DGX-01 (1.1.4 deployed, `chat_bench.py turn`): a 1,569-token
conversation's next turn had `cached_tokens` 0 and took 1.46 s to its first token (1.1.1 cut prompts in 128-row chunks, per
upstream's c50b59a2); at 5,084 tokens, `cached_tokens` was exactly 4,096. In the voice smoke the chat's first token came
1.45 to 1.70 s after each turn's request, against 0.1 to 0.3 s on 1.1.1, and every voice latency check failed (first
audio 2.3 to 2.5 s). The pin went back to 1.1.1 the same day. Before a later TensorFold moves it, `chat_bench.py turn`
(a cached next turn) must stay at 1.1.1's speed as well as the fresh prompts.

Measured on DGX-01 (GB10) on 2026-10-22 against the live Jarvis service, with `tools/spark/jarvis/chat_speed.py`.
It sends the web client's request shape (its system prompt, the image and video tools, thinking off, no temperature)
and reads TensorFold's own `tensorfold` and `speculative` figures. Each user turn has a fresh nonce, so only the shared
prefix comes from the prompt cache.

| State | Prose (client request) | Code | TTFT |
| --- | --- | --- | --- |
| Chat with Drama 3, Whisper and Kitten loaded but idle (the GPU is at 0% while they idle, so this is also chat alone) | 34–39 tok/s, 3.2–3.4 tokens a drafter round | 70–87 tok/s, 6.7–7.6 a round | 0.14–0.16 s |
| The same through the daemon (`/v1/chat/completions` on :8190), identical greedy requests | 39.0 vs 38.9 tok/s direct | 86.5 vs 86.9 | the same |
| While Drama 3 synthesizes | 14–19 tok/s, 2.8–3.7 a round | 34–38 tok/s | 0.32–0.55 s (1.4 s once) |

- **Prose against code.** A drafter round costs about 90 ms either way. DFlash2's drafts are accepted about 3.3
  tokens a round on prose and about 7.5 on code. Qualification's 83 tok/s came from short, predictable answers; open
  prose runs at about 35–39 tok/s, and that is the model and drafter's lossless speed on this GPU. Without the drafter it
  is 13 tok/s (JARVIS-BRINGUP.md). TensorFold's CUDA engine has no other drafting setting, and it refuses a bf16
  drafter (`--drafter-bits 0`).
- **Sampling.** The client sends no temperature, so the server samples (`"sampling": "exact"`): about 8% slower than
  greedy (`temperature: 0`), which accepts more drafts. The client keeps sampling.
- **The prompt cache works.** The client's system prompt and tools (384 of about 480 prompt tokens) and a voice
  conversation's history (512–640) come from the cache on every turn. The voice loop's one-token primes keep it warm.
- **The daemon costs nothing measurable.** Thinking is off by default in the client, which sets no `max_tokens` (the
  server's 4096). Typed chat never calls text to speech: the client speaks only in voice mode and for voice previews.
- **Contention.** Two processes on the GPU time-slice it; TensorFold exposes no priority between processes. While
  Drama 3 synthesizes, chat runs at about 40% of its speed (drafter acceptance is unchanged), and Drama 3 slows too:
  its real-time factor goes from 0.66 alone to 1.47–1.52 while chat decodes, that is, slower than playback. In a voice
  turn chat is still about four times faster than speech. What suffers is the audio, while the two overlap: a long reply
  decoding while the first sentences are spoken can starve playback. Typed chat is slowed only when something else
  (a voice turn, a test batch) is using the GPU at the same time.

## Priority and eviction

A chat tool defaults to `keep_loaded: true` and `priority: 100` (every other tool defaults to 0): it is loaded when the
daemon starts, never unloaded for idleness, unloaded last when a request needs memory, and loaded again on its own once
the memory is free. At its measured 24 GiB, the chat model and the FP8 image model (about 40 GiB) fit side by side
in GB10's 128 GB with the default 8 GiB reserve; a MiniMax H3 video job, which needs most of the machine, evicts the
image model first and then the chat model, and the chat model comes back after the video model idles out.

The box's voice models sit beside it the same way: chat (priority 100), text to speech and speech to text (give them
priorities below 100, e.g. 50 and 10, and `keep_loaded`) are loaded together whenever their `resident_bytes` fit the
budget, and a job that needs the machine evicts them lowest priority first: transcription, then speech, then chat.
They all come back by themselves once it is done. `tests/jarvis.zig` checks both: the three warm together under one
GPU lock, serving in turn without a reload, and the eviction order and return.

## The GPU lock

LocalRouter's scheduler is the one admission authority on the box: it decides which models are loaded together from
their `resident_bytes` against the budget, nothing else. `gpu_lock` only keeps GPU users outside LocalRouter out (they
take the file exclusively): the scheduler takes it once, `flock(LOCK_SH | LOCK_NB)`, when the first model loads, holds
it while any model is loaded or loading, and releases it when none is. If an outside job holds it, nothing loads; the
request (or explicit load, or `keep_loaded` start) fails with a 503 naming the lock, and `keep_loaded` models retry
after a minute.

No LocalRouter worker takes the host lock. Each worker's environment says so: `LOCALROUTER_GPU_LOCK_HELD=1`, the host
lock's path in `LOCALROUTER_HOST_GPU_LOCK`, and in `LOCALROUTER_GPU_LOCK` a lock file of its own,
`<data>/locks/<id>.lock` ('/' in the id becomes '_'), created and uncontended. A launcher that insists on taking a lock
gets that file: Drama 3's worker (PR #13) passes `LOCALROUTER_GPU_LOCK` to `pilot.py --gpu-lock` unchanged, so its
exclusive, non-blocking take succeeds and never keeps the chat model, or any other LocalRouter model, out. Run outside
LocalRouter, the same launcher is given the host lock and guards the machine as before.

## Setup

```sh
tools/chat/qwen38-27b/fetch.sh /opt/localrouter/chat --hf /data/models/chat/hf   # TensorFold 1.1.1, checkpoint, drafter (~20 GB)
tools/chat/qwen38-27b/setup.sh /opt/localrouter/chat --hf /data/models/chat/hf   # runs the binary here; prints the tool config
```

Then merge the printed tool (as in `tools/chat/qwen38-27b/config.example.json`) into the daemon's config, with
`gpu_lock` set to the lock every GPU job on the host already takes, stop the daemon, and run the qualify step on the
GB10 (it refuses another host, a server already running, or under 64 GiB `MemAvailable`):

```sh
tools/chat/qwen38-27b/qualify.sh /opt/localrouter/chat /opt/localrouter/bin/localrouter /tmp/qwen38-qualify-1 \
  /data/models/chat/qwen38-27b-qualification.json
```

Restart the daemon: the tool is served once the marker says `"qualified": true`. See `tools/chat/qwen38-27b/README.md`.

## Qualification

The tool's config names `qualification: /data/models/chat/qwen38-27b-qualification.json`. Until that file says
`"qualified": true`, `/v1/models` lists the model with `"qualified": false`, and every request, explicit load and
`keep_loaded` start is refused with a 503 naming the file. `qualify.sh` writes it only when every step passes:

1. **Pins:** the TensorFold archive and every checkpoint and drafter file against `pins.json` (sha256).
2. **Direct:** TensorFold's server started with exactly the tool's command line and environment; the fixed prompts
   (`prompts.json`: a short answer, reasoning on, reasoning off, a required tool call, a tool result round trip, a JSON
   schema, `stop` with `max_tokens`, a long multi-turn prompt) at `temperature: 0`, `seed: 7`, each whole twice and
   streamed once.
3. **Through LocalRouter:** a separate daemon (port 0, its own data directory, the tool without the gate) serving the
   same prompts whole and streamed through `/v1/chat/completions`. The tool must start unloaded, so the first prompt
   loads it on demand. After the prompts, `POST /v1/tools/{id}/unload` must leave it `unloaded`, holding 0 bytes, with
   its server process gone.
4. **Compare:** per prompt, the two direct runs are equal (deterministic tokens at temperature 0), LocalRouter's
   reply equals TensorFold's (content, reasoning, tool calls, finish reason, completion tokens), each stream's joined
   deltas equal its whole reply, and each stream ends with `data: [DONE]`.
5. **Marker:** `{"qualified": true, "host", "gpu", "pins_sha256", "tensorfold_sha256", "checks", "report",
   "qualified_at"}`, written atomically, plus `exceptions` (the names of the exceptions below that the run used, `[]`
   when none) and `exception_evidence`.

The daemon checks only `"qualified": true`; the marker's other fields record what was qualified. A new pin (TensorFold,
checkpoint or drafter) needs a new run.

### Exceptions

Every comparison is exact, with one named exception, defined in `qualify.py` (`EXCEPTIONS`) and listed in the marker
when a run used it:

| Name | `tensorfold-stream-reasoning-trailing-newline` (until 2026-10-25: `tensorfold-1.1.1-stream-reasoning-trailing-newline`) |
| --- | --- |
| Scope | `reasoning_content` only; a stream against the whole reply of the same server only (direct stream vs direct whole, LocalRouter stream vs LocalRouter whole); the joined stream may be the whole reply's text followed by whitespace, nothing else. TensorFold 1.1.1 and 1.1.4 only (the versions it was observed on) |
| Still exact | tokens (`completion_tokens`), `content`, `tool_calls`, `finish_reason`, determinism (two whole runs), LocalRouter against TensorFold, and every other field |
| Evidence | DGX-01 run1 (commit 6e83844, 1.1.1) and the 1.1.4 run (commit 37755e0): P1 stream 599 B vs whole 598 B, P2 352 B vs 351 B, on both. The stream's last reasoning delta ends with `\n` (`"…Canberra.\"\n"`) that the whole reply strips; the bytes are the same direct and through LocalRouter, so it is TensorFold's, not the proxy's |
| Upstream | drafted, not posted: `tools/chat/qwen38-27b/upstream-issue-stream-reasoning-newline.md` |

LocalRouter passes both forms through unchanged: a streaming client gets the newline, a whole reply does not. Any
other mismatch, including any difference inside the reasoning text, fails the run.

## Pins

`tools/chat/qwen38-27b/pins.json` holds every hash; `fetch.sh` refuses anything else.

| What | Pin |
| --- | --- |
| TensorFold | v1.1.1, tag `92d71a3c`, commit `b10231b94f8adf3d4132acebdc0a1ac87e53a838`; `tensorfold-1.1.1-linux-aarch64.tar.gz` sha256 `2e0103a5…f9139cb39`, `-linux-x86_64` `e1785e32…6185fbdf` |
| Checkpoint | TensorFold/Qwen3.8-27B-MLX-4bit @ `22d8d538154e0e5b6f8dcb1fcc74a60a0798104c` (4-bit affine, group 64; three shards, 16,054,541,349 B) |
| Drafter | z-lab/Qwen3.8-27B-DFlash2 @ `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` (BF16, 3,848,817,896 B; served in 4 bits, `--drafter-bits` default) |

## Known interactions

- **PR #13 merge.** #13 sets `LOCALROUTER_GPU_LOCK` to the host lock in `process.zig`; this PR replaces that line
  with the environment above. Take this PR's version when the two meet. Drama 3's own memory checks (its launcher wants
  88 GiB of `MemAvailable` before it starts) still apply beside the warm chat model; its `resident_bytes` (80 GiB) makes
  the scheduler free that room first.
- **One request at a time.** Chat requests queue behind image, video and speech jobs like any other job, and vice
  versa; a long reply holds the queue for its length (`max_tokens`, 4096 by default).

## macOS (Apple Silicon)

The same tool on a Mac: TensorFold **1.1.4**'s `macos-arm64` release (native Zig/Metal server, no Python or MLX
install) serving the same checkpoint and drafter revisions as the Spark, behind the same `openai_server` engine, with
the same flags (`--context 32768 --parallel 1 --prompt-cache-gib 4`, drafter on). Files:
`tools/chat/qwen38-27b/{pins-macos.json, fetch-macos.sh, setup-macos.sh, config.macos.example.json, bench_macos.py,
baseline-macos.json}`; the Spark files are unchanged and the Spark stays on 1.1.1. The Mac config has no
`qualification` marker: that gate and its receipts are the GB10's, and `bench_macos.py` is the Mac's qualification.

**Mac reference baseline.** Metal arithmetic is not CUDA arithmetic, so the Mac is a deliberate numerical change
(CONTRIBUTING.md): no bit parity with the Spark is claimed. `baseline-macos.json` holds this Mac's greedy replies to
prompts.json (temperature 0, seed 7: content, reasoning, tool calls, finish reason, token count), and every
`bench_macos.py` run on 1.1.4 compares against it. The replies with and without the drafter are identical, 8 of 8.
They also equal DGX-01's qualification replies (`direct.json` of run2 on 1.1.1 and of the 1.1.4 run), 8 of 8 on
every compared field: agreement on these short greedy replies, not a bit-parity claim for logits or longer outputs.

Measured 2026-10-30 on a Mac Studio, Apple M5 Ultra, 96 GiB, macOS 27.2, `bench_macos.py serve` (one server under
the host's GPU lock, nothing else loaded), greedy, reasoning off for speed, every speed prompt cold (a unique prefix).
Prompt sizes are the server's `prompt_tokens`. Decode tok/s is (tokens - 1) / (wall - TTFT) of a stream.

| | Drafter (DFlash2) | No drafter |
| --- | --- | --- |
| Load to `/health` | 15.2 s (first load after download); 3.0 s warm | 3.0 s |
| `phys_footprint` loaded | 20.8 GiB | 19.0 GiB |
| Peak `phys_footprint` (rusage lifetime maximum) | **25.6 GiB** | 24.1 GiB |
| Decode, code, 512 tokens | **196 tok/s** | 47.3 tok/s |
| Decode, document summary, 256 tokens at 2.5k / 9.5k / 31.2k-token prompts | 148 / 127 / 104 tok/s | 47.0 / 45.0 / 42.4 tok/s |
| TTFT at 2.5k / 9.5k / 31.2k tokens (prefill) | 2.05 / 7.75 / 27.3 s (1,222 / 1,226 / 1,143 tok/s) | 1.96 / 7.63 / 26.9 s (1,274 / 1,246 / 1,160 tok/s) |
| TTFT, short prompt (74 tokens) | 0.08 s | 0.08 s |
| Next turn of a 2.1k-token conversation | **0.066 s**, `cached_tokens` 2,086 of 2,115 (cold 2.6k: 2.06 s) | 0.065 s, the same |
| Next turn of a 9.7k-token conversation | 0.071 s, 9,627 of 9,656 cached (cold 11.4k: 9.35 s) | 0.069 s, the same |
| SIGTERM to exit | 0.69 s | 0.71 s |

- **Features:** prompts.json whole twice and streamed once: required tool call (`get_weather` with JSON arguments),
  tool result, `response_format` JSON schema (via `lib/libtfgrammar.dylib`), reasoning on and off, stop and
  `max_tokens`, SSE ending in `data: [DONE]`; whole = whole, stream = whole and = the baseline: 188 of 188 checks
  (the drafter run, before the baseline existed, 148 of 148). The `tensorfold-stream-reasoning-trailing-newline`
  exception is used on Metal by the same checks with the same bytes as on the GB10 (P1 599 vs 598 B, P2 352 vs 351 B).
- **The cached next turn works on Metal.** The 4,096-row resume of 1.1.4 on CUDA ([Why not 1.1.4](#why-not-114-yet))
  does not show here: a 2k-token conversation's next turn takes all but its last 29 tokens from the cache.
- **Speed against upstream.** TensorFold's recipe (M5 Ultra, macOS 27, 100 greedy tokens) reports plain decode 51.6 /
  49.4 / 46.2 tok/s at 2k / 8k / 32k and prefill 1,325 / 1,269 / 1,171 tok/s; this host is within 10%. The drafter is
  2.5 to 4.1 times plain decode here (4.1 on code, 2.5 at a 31k-token prompt), against about 3 on the GB10 (prose 35–39 against 13 tok/s).
- **Memory.** `resident_bytes` is **26.75 GiB** (28,723,101,696) at the 4 GiB prompt cache, in
  `config.macos.example.json` and the Mac profile; `working_bytes` 0 as on the Spark. It covers the largest measured
  peak: **26.06 GiB** on the live Mac stack (the integration run: the whole LocalRouter Mac configuration, chat
  measured after four 16–31k-token prompts), against 25.6 GiB direct and 26.0 GiB through the daemon in
  `bench_macos.py`. On that stack chat loaded in 4.9 s (5.1 s after `sudo purge`, so with a cold file cache), answered
  its first token 0.09–0.12 s after the load, and a 30k-token prompt took 28 s cold and 1–2 s when cached. Unified
  memory is counted once: the footprint includes the Metal buffers. The research estimate was 32 GiB; TensorFold's
  published Mac figure 26.5 GiB (M5 Max).
- **Through LocalRouter** (`bench_macos.py daemon`: `localrouter serve` built on this Mac from `feat/mac-foundation`,
  the tool alone): `/v1/models` lists it as chat; MCP `load_model` loads it in 3.9 s (warm page cache) and MCP `chat`
  answers in 1.9 s; through `/v1/chat/completions` 188 of 188 checks, the same replies as the baseline; decode 198 /
  153 / 127 / 105 tok/s (code; 2.5k / 9.5k / 31.2k prompts), TTFT 2.02 / 7.72 / 27.3 s, cached next turns 0.065 s
  (2.1k) and 0.105 s (9.7k); peak `phys_footprint` 26.0 GiB. The daemon adds nothing measurable. After SIGTERM the
  model server was gone, but that run's daemon did not exit within 15 s and was killed: on macOS, `shutdown()` of the
  listening socket does not wake a blocked `accept()`. The daemon now connects to itself on macOS instead
  (`feat/mac-foundation` 64bcb59, checked by `tests/orphans.zig`); the chat daemon run has not been repeated with it.
- **A smaller prompt cache (an option, not the default).** `setup-macos.sh ROOT --prompt-cache-gib 1` writes the same
  tool with `--prompt-cache-gib 1` and `resident_bytes` **about 23.75 GiB** (25,501,876,224): the 4 GiB booking less
  the 3 GiB of cache this size cannot hold. It is an **estimate**, not a measurement, assuming the four long prompts
  behind the 26.06 GiB peak filled the 4 GiB cache. A 30k-token conversation needs about 2 GiB of cache (above), so 1
  GiB keeps short and mid-length conversations warm but not a long one, whose next turn may be prefilled again (28 s
  instead of 1–2 s at 30k). The default stays 4 GiB / 26.75 GiB; measure the 1 GiB footprint and cached-turn latency
  with `bench_macos.py serve` before booking it.

## Inkling 2 Mini on the Spark

`Inkling-2-Mini` is a second chat tool on the GB10. It is optional (`bootstrap.sh --models ...,inkling`); a default
install leaves it out. It loads on demand beside `qwen3.8-27b`, which stays the default.

- **Model.** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a looped mixture
  of experts, 26.4B parameters with 3.4B active, NVFP4 experts and MXFP8 layers 20–23. It serves with its vision tower
  and drafts with Inco AI's DFlash2 drafter,
  [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2).
- **Engine.** The recipe [jayleaton/inkling-2-mini-recipe](https://github.com/jayleaton/inkling-2-mini-recipe)'s
  `spark-mia-lane` profile:
  - Mia's AI Lab's Inkling 2 Mini DGX Spark recipe v3.5 (`patches/mia` 0001–0050, unmodified);
  - on Jürgen Schmied's Inkling 2 Mini CUDA engine (TensorFold #4441, `jschmied/TensorFold`
    [`dc2ca8a1`](https://github.com/jschmied/TensorFold/tree/dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568));
  - plus the recipe's Compute Lane (`patches/mia-lane` 0001–0012).
- **Build.** The box builds it with the TensorFold recipe kit release that the recipe's public tree carries. No
  credentials are needed.

The Mac runs the same tool id from the same recipe's `mac` profile, on TensorFold's Metal build (`deploy/mac`,
[MAC-PORT.md](MAC-PORT.md)).

**Status: qualified on DGX-01 (GB10)** by `tools/chat/inkling2-mini/qualify.sh` on 2026-12-04, from a clean `fetch.sh
--engine cuda` (recipe v1.0.0 at b53b4f5, the engine built with the pinned CUDA 13.3.1 toolkit, no sudo):
- **342 of 342 checks, no exceptions.** P1-P10 direct (twice whole, once streamed) and through LocalRouter (whole and
  streamed), every reply equal.
- **On demand, then unloaded.** The tool started unloaded; the first prompt loaded it (59 s direct, 61 s through
  LocalRouter, with the first reply). `POST /v1/tools/Inkling-2-Mini/unload` took 1.2 s and left it `unloaded`, 0 bytes,
  with the server gone.
- **The lane.** P10 got the exact `2427775640326329221` from two sandboxed `python` calls
  (`tensorfold.compute_executed`), and no call reached the client.
- **Memory.** The largest fall in `MemAvailable` was 67.70 GiB (72,690,003,968 B), under the 69 GiB booked.

Every other machine runs qualify.sh itself: until its own marker says qualified, the tool is refused on that host (503,
not GPU-qualified).

What the recipe measured on one DGX Spark (its README and `docs/` at the pinned commit):
- **Speed.** Prefill is within 4% of Mia's AI Lab's published sparkDash speeds, from 4,096 to 131,072 tokens.
- **The lane's cost.** None at decode: every `recipe bench` cell is within 0.2% of `spark-mia`, with equal greedy tokens.
- **The lane's gain.** Stock OpenCode passes 48 of 48 compute-heavy function-calling tasks with the lane, against 44
  without it.
- **Block Verification.** Mia's AI Lab's Block Verification keeps a sampled reply's distribution exact, but not its
  seeded tokens across batching, so the kit gate's seeded sampled rows fail. Greedy rows match.

### How it runs

It uses the same `openai_server` engine as `qwen3.8-27b`:
- `options.server` is the kit-built `tensorfold-native serve` itself, in the worker's process group.
- It listens on `127.0.0.1`, on the free port the worker picked.

Its flags are the ones `recipe serve spark-mia-lane ENGINE MODEL --dry-run` prints at the pinned recipe. `fetch.sh` saves
them as `ROOT/serve-spark-mia-lane.json`. Only what the daemon owns is changed: `--name {id}`, `--port {port}`, and an
added `--host 127.0.0.1`. `check_args.py` holds the config to that file in three places, so the config cannot drift from
the recipe:
- `setup.sh`;
- qualify's pins step;
- `deploy/jarvis/install.sh`.

| Server flag or env | Why |
| --- | --- |
| `--context 262144 --parallel 8 --kv-cache fp8` | Mia's AI Lab's default: eight windows of 262,144 tokens with fp8 attention caches. LocalRouter sends one request at a time |
| `--drafter incoai/Inkling-2-Mini-DFlash2` | the DFlash2 drafter, read from the Hugging Face cache `fetch.sh` fills (`ROOT/hf`, the tool's `HF_HUB_CACHE`, `HF_HUB_OFFLINE=1`). Block Verification keeps sampled replies' distribution exact |
| `--vision` | the vision tower: `image_url` parts (data URLs). PNG needs nothing else; JPEG and WebP need libjpeg-turbo 3.1.4.1 and libwebp 1.6.0 on the loader path |
| `--thinking`, `--temperature 1.0 --top-p 1.0 --top-k 0`, `--max-tokens 32768` | the checkpoint's generation config, as the recipe serves it |
| `TF_INKLING2_ATTN_FP8`, `_PREFILL_TC`, `_ATTN_FP8_TC` = 1, `TENSORFOLD_MEMORY_RESERVE_GIB=9` | Mia's AI Lab's engine settings, as her `start.sh` passes them: FP8 attention projections and tensor-core prompt paths (lossy, hers) |
| `TF_INKLING2_COMPUTE_LANE*` | the Compute Lane. The engine offers a built-in Python tool to every thinking chat and runs its calls in a Landlock and seccomp sandbox inside the reply. No lane call reaches the client. A request opts out with `"tensorfold": {"compute_default": false}` |

`TENSORFOLD_NO_UPDATE_CHECK=1` is set as the other chat tools set it. Unload is SIGTERM to the server: TensorFold drains
for `TF_DRAIN_S` (5 s), then SIGKILL follows after `stop_timeout_s` (default 8).

### What it serves

It serves everything `qwen3.8-27b` serves (the route, the fields passed through, the errors), plus images: a user
message's `image_url` content parts go to the server unchanged.

Reasoning is on. `chat_template_kwargs.reasoning_effort` (`none`, `low`, `medium`, `high`) sets its effort per request;
the model card says the lowest still reasons a little. The thinking arrives as `reasoning_content`.

### Memory

`resident_bytes` is **69 GiB** (74,088,185,856) and `working_bytes` is 0. The figure comes from a live run on one DGX
Spark (2026-12-04): the published `spark-mia-lane` tree's binary served `config.example.json`'s argv and env, answered
one chat and one request whose reply made three lane calls.
- The largest fall in `MemAvailable` was 72,324,505,600 B (67.36 GiB).
- The server's `/health` `memory.peak` was 70,040,171,432 B.

The booking keeps 1.6 GiB above that fall. The qualification's largest fall, with LocalRouter's daemon as well, was
72,690,003,968 B (67.70 GiB). It does not cover the RAM prompt cache: that cache is bounded at 16 GiB, but
short prompts leave it nearly empty, so long conversations can add up to 16 GiB. qualify's `free` precondition is 72 GiB.

### Setup and qualification

```sh
tools/chat/inkling2-mini/fetch.sh ~/jarvis/inkling2-mini --engine cuda   # recipe and kit, 21 GB of weights, recipe prepare
tools/chat/inkling2-mini/setup.sh ~/jarvis/inkling2-mini                 # checks, prints the tool config
tools/chat/inkling2-mini/qualify.sh ~/jarvis/inkling2-mini /path/to/localrouter OUT \
  ~/jarvis/inkling2-mini/inkling2-mini-qualification.json
```

`fetch.sh` needs zig 0.17.0 and nvcc 13.2 or later: Mia's AI Lab's native FP4/FP8 decode needs that version, and a
GB10's stock CUDA 13.0 is older. When `NVCC` (default `/usr/local/cuda/bin/nvcc`) is older, fetch.sh installs
`pins.json`'s `cuda_toolkit` in `ROOT/cuda` with `tools/install/cuda_redist.py`: NVIDIA's CUDA 13.3.1 redistributable
archives for linux-sbsa (nvcc, crt, cudart, libnvvm, CCCL), each checked by size and sha256, unpacked user-local with
no sudo, and builds with that nvcc. A rerun keeps an install whose `ROOT/cuda/.verified` matches the pins.
We chose this over building inside the CUDA container image: it needs no Docker or registry pull (about 74 MB against
several GB), and the engine is built on the host it runs on.
- **xgrammar.** The kit clones xgrammar from GitHub for libtfgrammar, unless `XGRAMMAR=DIR` names a checkout.
- **Existing models.** `--models` may name a directory that already holds `Inkling-2-Mini`; fetch.sh then only verifies
  it.
- **Drafter cache.** `--hf` may name another Hugging Face cache for the drafter; pass the same to `setup.sh`.
- **No GitHub.** A host without GitHub points git's `url.<mirror>.insteadOf` at mirrors of the recipe and TensorFold;
  the commits stay pinned.

The steps are `qwen3.8-27b`'s: pins, direct, daemon, compare, marker (`tools/chat/qualify.sh` and `qualify_lib.py` are
shared).
- **Pins** checks:
  - the recipe checkout is at its commit, clean, and carries the pinned kit release;
  - the config runs the binary recipe prepare built in `ROOT/engine`;
  - its server argv is the recipe's (`check_args.py` against `ROOT/serve-spark-mia-lane.json`);
  - it drafts with the pinned drafter;
  - every checkpoint and drafter file matches `pins.json` by size and sha256.
- **Direct** and **daemon** send `tools/chat/inkling2-mini/prompts.json`:
  - P1 to P7 are Qwen's (reasoning at low or no effort);
  - P8 is a 64x64 PNG data URL (the reply must name its colour);
  - P9 is the 2k-token conversation.

The marker records the engine binary's sha256, and `deploy/jarvis/install.sh` refuses a marker whose engine is not the
one `ROOT/engine` holds now.

### Pins

`tools/chat/inkling2-mini/pins.json`:

| What | Pin |
| --- | --- |
| Recipe | jayleaton/inkling-2-mini-recipe `v1.0.0` (`b53b4f5`) (public). Spark: `jschmied/TensorFold` `dc2ca8a1` + `patches/mia` 0001–0050 + `patches/mia-lane` 0001–0012, patched tree `e0f0358a`, profile `spark-mia-lane` (Mia's AI Lab's default plus the Compute Lane, armed by the engine for every thinking chat) |
| Kit | the release the recipe carries in `kit/`: `e98657dd`, the recipe's `[kit] rev`, sha256 `9ecd0dd7…` |
| Checkpoint | thinkingmachines/Inkling-2-Mini @ `7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6`: 13 files, 20,191,641,791 B; `model-00001-of-00001.safetensors` sha256 `65e60f51…` |
| Drafter | incoai/Inkling-2-Mini-DFlash2 @ `4f9088ea66c21f2b99ed657d1941c306b03e84d2`: 3 files; `model.safetensors` sha256 `217980ab…` |

The engine binary is built on the box, so it is not pinned by hash. The recipe pins the patched tree, and each box's
marker names the binary it qualified.

## Qwen4 35B-A3B on the Mac (EXL3, TensorFold Metal)

`qwen4-35b-a3b` is an optional chat tool on the Mac (`bootstrap.sh --models ...,qwen4`; its engine is built locally).
When it is installed it is the Mac's default chat model and stays loaded (residency `always`); `qwen3.8-27b` stays
available and loads on demand when a request names it (the profile's `warm_unless`). A Mac without it keeps
`qwen3.8-27b` as the warm default. The Spark and Strix Halo profiles are unchanged.

- **Model.** [jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3): Qwen4-35B-A3B (a
  mixture of experts, 256 experts with 8 active a token) in EXL3 at 4.08 bits per weight. The checkpoint carries a
  41 GB BF16 n-gram embedding table that the engine memory-maps, and its vision tower (`model-vision.safetensors`).
- **Drafter.** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @
  `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, a DFlash2 draft for Qwen4-35B-A3B (BF16, 790,326,352 B), pinned in
  `pins-macos.json` beside the checkpoint and fetched into `~/models/Qwen4-35B-A3B-Dflash2` (`QWEN4_DRAFTER` in
  `deploy/mac`). Drafted replies equal plain ones token for token (the engine's gate: 18 of 18 greedy runs). Its
  repository declares no licence, unlike z-lab's drafter for `qwen3.8-27b`.
- **Engine.** A TensorFold build with Qwen4 EXL3 Metal support. Its source is not public, so LocalRouter neither
  fetches nor pins it: the tool's `options.server[0]` is the path of a locally built `tensorfold-native` (`zig build
  native`, plus `zig build grammar` for `lib/libtfgrammar.dylib`), as the Inkling 2 Mini Mac tool runs a locally built
  engine. `setup-macos.sh --engine BIN` checks it (Metal, the qwen4 family in EXL3, every server flag, where the
  native server's own flags such as `--vision` that `serve --help` leaves out must be named by the binary, the grammar
  library) and records its sha256 and git commit in `ROOT/engine.json`; every measurement below names the engine
  commit it came from.
- **Images.** `--vision` loads the tower: `image_url` parts (data URLs, and with `--vision-urls` public HTTPS links)
  in user messages, PNG, JPEG or WebP, at most 4 a request (`--vision-max-images`) and 4,096 image tokens
  (`--vision-image-tokens`, so 1,024 an image). LocalRouter passes chat requests' image parts through to the model a
  request routes to, so with `qwen4-35b-a3b` the default chat model, `/voice`'s pictures and the MCP `chat` tool's
  `image_url` parts reach it. `/v1/responses` still refuses `input_image` (it takes text only).

Files: `tools/chat/qwen4-35b/{pins-macos.json, fetch-macos.sh, setup-macos.sh, config.macos.example.json, prompts.json,
bench_macos.py, baseline-macos.json, results-macos.json, parity_macos.py, parity_images.swift}`.

| | |
| --- | --- |
| Server | `tensorfold-native serve {weights} --name {id} --host 127.0.0.1 --port {port} --context 32768 --parallel 1 --prompt-cache-gib 4 --vision --vision-urls --drafter DRAFTER --no-update-check`: one window of 32,768 tokens, as LocalRouter sends one request at a time (below), a 4 GiB prompt cache as `qwen3.8-27b` has, images, and the DFlash2 drafter |
| Reasoning | on by default (the template's `high`); `"reasoning_effort": "none"` or `"chat_template_kwargs": {"enable_thinking": false}` turns it off (the server maps `none` to the template's `off`). The thinking arrives as `reasoning_content` |
| Residency | `keep_loaded: true` (residency `always` when installed), `priority` 100, `idle_ttl_s` 600 |
| Timeouts | `load_timeout_s` 900, `generate_timeout_s` 600: a 31.6k-token prompt takes about 13 s to its first token and a reply filling the rest of the window about 350 s at 94 tok/s |
| Serves | what `qwen3.8-27b` serves ([What it serves](#what-it-serves)), and images, `n` > 1, and `presence_penalty` / `frequency_penalty` (the parity matrix below) |

**Memory.** `phys_footprint` counts the model's Metal buffers and its anonymous memory but not clean file-backed pages;
the n-gram table is such a mapping, so the server's RSS also counts the table pages it has touched (they are read from
the file again if the host reclaims them). Wired memory over the host's value before the load is measured beside it.
`resident_bytes` books the larger of the peak footprint and the peak wired increase, plus 1.5 GiB, rounded up to
0.25 GiB; the RSS above that (the touched table pages) is not booked. At `5b49ef108c` with the 4 GiB prompt cache, the
vision tower and the drafter, over a 31.6k-token prompt and a 2560x1440 picture, that is 29.48 GiB + 1.5 = **31.00 GiB**
(33,285,996,544): 5.25 GiB more than at `3a72469d6f` without them (25.75 GiB), of which about 2.2 GiB is the tower and
the drafter (`45c454b6ae`: 26.68 GiB peak) and about 2.7 GiB the newer engine's larger loaded footprint (24.15 against
21.48 GiB).

**Mac reference baseline.** As for `qwen3.8-27b` on the Mac, `baseline-macos.json` holds this Mac's greedy replies to
`prompts.json` (the same eight prompts) on the engine commit it names, and every `bench_macos.py` run compares against
it. A newer engine that changes a reply needs a deliberate new baseline (`--write-baseline`).

**Measured** (`bench_macos.py daemon`, through a separate LocalRouter with pairing required and only this tool, under
the host's GPU lock):

<!-- qwen4-35b-a3b bench: begin (bench_macos.py doc writes this block) -->
Measured 2026-12-06 on Apple M5 Ultra (96 GiB, macOS 27.2), engine commit `5b49ef108c` (`tensorfold-native 1.0.0`, binary sha256 `88539ebea4c9…`), jayleaton/Qwen4-35B-A3B-EXL3 @ `b1234ee8328f`, through LocalRouter (localrouter serve, pairing required, this tool alone); flags `--name {id} --host 127.0.0.1 --port {port} --context 32768 --parallel 1 --prompt-cache-gib 4 --vision --vision-urls --drafter DIR/Qwen4-35B-A3B-Dflash2 --no-update-check`. Greedy, reasoning off, every speed prompt cold.

| | |
| --- | --- |
| Load (MCP `load_model`, warm page cache) | 7.6 s |
| `phys_footprint` loaded / peak | 24.15 / **29.48 GiB** |
| Host wired memory over its value before the load, loaded / peak | 21.19 / 26.33 GiB |
| RSS loaded / peak (counts the n-gram table's touched, file-backed pages) | 23.77 / 28.27 GiB |
| Decode, code, 512 tokens | **188.5 tok/s** |
| Document summary at 3,095 prompt tokens | TTFT 1.483 s (prefill 2,076.2 tok/s), decode 140.0 tok/s |
| Document summary at 9,530 prompt tokens | TTFT 3.844 s (prefill 2,475.0 tok/s), decode 127.3 tok/s |
| Document summary at 31,612 prompt tokens | TTFT 12.841 s (prefill 2,460.6 tok/s), decode 121.8 tok/s |
| Next turn of that ~2.5k conversation | TTFT 0.196 s, `cached_tokens` 3,356 of 3,377; uncached (a new `cache_salt`) 1.388 s, the same 37 tokens |
| A 2560x1440 PNG and a question (`--vision`) | TTFT 4.232 s at 3,653 prompt tokens, decode 108.2 tok/s |
| The voice loop's request (thinking off, `reasoning_effort` none, `top_p` 0.8, temperature 0.7) | TTFT 0.109 s, 171 tokens, no reasoning returned |
| prompts.json (whole twice, streamed once; = baseline-macos.json) | 188 of 188 checks pass |
| Idle unload (`idle_ttl_s` 30 for the run) | `unloaded` 30.7 s after the last reply, server gone |
| `--parallel 2` (direct, engine `232f6161b6`) | footprint 17.76 GiB loaded, 21.94 GiB peak (wired +21.59 GiB); one stream 100.5 tok/s, 2 at once 154.5 tok/s in all (78.7 each) |
| `--parallel 4` (direct, engine `232f6161b6`) | footprint 17.76 GiB loaded, 25.56 GiB peak (wired +25.23 GiB); one stream 96.5 tok/s, 4 at once 225.3 tok/s in all (57.8 each) |
| `resident_bytes` | 33,285,996,544 (31.00 GiB): the measured peak 29.48 GiB plus 1.5 GiB, rounded up to 0.25 GiB |
<!-- qwen4-35b-a3b bench: end -->

The load is fast because the weights are memory-mapped; the first reply after it pays for touching them. Decode is
108 to 189 tok/s with the drafter, from short prompts to 31.6k tokens, and prefill about 2,460 tok/s past 9k. The
GPU is shared with other work on this host, so a single run can come out up to 1.6 times slower; the numbers above are
from back-to-back runs of this engine and the previous release candidate under one hold of the GPU lock. Against the
first commit measured (`96277aaa44`, 2026-12-05) that is 8 to 13 times the decode (14 tok/s) and 33 to 39 times the
prefill (63 to 74 tok/s): TTFT at 9.5k tokens went from 128 s to 3.8 s, and at 31.6k from 438 s to 12.8 s.

- **The engine** is stage commit `5b49ef108c`, a build that passed every engine gate: KL 0.02130, top-1
  95.78%; alone = serial = concurrent; drafted = plain 18 of 18 with the drafter, MTP drafts and auto; cached =
  uncached 18 of 18, the 4-turn chat included; the penalty, image and cancel-mid-reply checks. It adds tensor-unit
  prefill, the drafter's full-width taps (the 128-row prompt-chunk cap with a drafter loaded is gone) and one-row
  launch fusions to `9492d86334`. Back to back against `cefb443e3b` it prefills 5 to 7% faster (TTFT 12.6 to 12.8 against
  13.4 to 13.6 s at 31.6k) and decodes the same. An earlier build of the same stack (`4b8d12c5ce`) failed here: a cached
  next turn's greedy reply differed from the uncached one, and penalties were ignored; this one fixes both.
- **Drafting: `--drafter` alone.** The engine also offers MTP drafts (`--mtp-drafts N`, the checkpoint's own head) and
  auto (both and prompt lookup). Measured here on the same engine, auto prefilled faster in that run (TTFT 1.7 / 4.3 /
  14.5 s at 3.1k / 9.5k / 31.6k against 3.0 / 6.9 / 22.0 s; the drafter-only parity run's 31.8k took 13.7 s) and
  decoded documents slightly faster, but decoded code slower (138 against 156 tok/s), peaked 2.8 GiB higher (32.29 GiB)
  and is the mode whose cached and uncached replies diverged on `4b8d12c5ce`, so the tool runs the drafter alone.
- **Images and the drafter.** A 2560x1440 picture costs 4.0 to 4.2 s to the first token (its 3,653 prompt tokens are
  mostly image rows); the parity run reads the text in it, and in a 64-pixel colour swatch, but misreads two 512x256
  labels (below; the engine's teacher-forced check puts it in the tower's precision against HF's). The drafter is
  lossless and drafts 4.7 tokens a round on the parity run's code prompt, which decodes at 140 to 156 tok/s against
  about 100 without it; `qwen3.8-27b`'s DFlash2 drafts 8 tokens a round and decodes code at 205 tok/s. The engine's own
  bench reports 265 tok/s on its code prompt.
- **A long prompt after other requests.** At `9492d86334` the parity run's 31.8k-token prompt, sent after the drafter
  and code cases, took 44.8 s against 28.2 s alone. At `cefb443e3b` it took 13.7 to 16.2 s either way.
- **The page cache.** The n-gram table's pages are file-backed, so when the host reclaims them (another model loading,
  a large download) the next prompts read them from disk again. With a cold page cache the bench at `45c454b6ae`
  took 46 s to the first token at 31.6k tokens, 14.6 s at 9.5k and decoded code at 77 tok/s; a warm rerun gave 28 s.
- **A second new baseline.** `45c454b6ae` (and so `5b49ef108c`) routes experts on the bf16 router output, as HF does,
  which flips two near-ties: P1 now says Canberra became the capital "when federation occurred in 1901", and P3
  capitalises the colours. `baseline-macos.json` was rewritten deliberately, and the replies were identical across the
  run's repeats and a second load.
- **The prompt cache.** At `232f6161b6` any `--prompt-cache-gib` above 0 stopped the engine on its first request
  (`prompt cache: keeping 16 tokens failed (Qwen4SnapshotLogits)`), so that version of the tool ran without a cache.
  `3a72469d6f` fixes it: prompt snapshots keep the last logits in fp32. The tool is back at 4 GiB, as `qwen3.8-27b`
  is. A conversation's next turn at 3.4k tokens now takes 0.29 s with all but 21 tokens cached. The same turn resent
  under a new `cache_salt` (nothing cached) takes 2.83 s and gives the same 33 tokens; the bench requires that. The
  cache raises the peak footprint from 20.25 to 24.20 GiB, hence the booking.
- **A new baseline.** The new kernels change four of the eight greedy replies (P1, P3, P4, P5). All are still correct:
  P1 says Canberra was founded in 1913 rather than "when federation in 1901", P3 lower-cases the colours, P4 adds
  `"unit": "celsius"`, P5 drops the markdown. `baseline-macos.json` was rewritten deliberately at `232f6161b6`, and
  the replies were identical across two separate loads.
- **`--parallel`.** The engine serves 225 tok/s in all with four streams at once (58 each) and 155 with two (79
  each), against 94 to 100 alone (table above, measured directly with `bench_macos.py parallel`). LocalRouter cannot
  use that: its scheduler runs one job at a time on each lane, and every chat tool shares the chat lane, so the server
  never gets two requests at once. The extra windows would only cost memory: peak footprint 21.94 GiB at 2 and 25.56 GiB
  at 4, against 20.25 GiB (wired +21.59 and +25.23 GiB against +20.63). The tool stays at `--parallel 1`. Concurrent chat
  through LocalRouter would need the scheduler to run several jobs on one tool first.
- **Next to the warm models.** As the Mac's warm default it replaces `qwen3.8-27b` (26.75 GiB) in the warm set: with
  Drama 3 and Whisper it books 64.2 GiB of a 77.8 GiB budget (this M5 Ultra's), which leaves 13.6 GiB for on-demand
  models. At `--parallel 4` the tool would book about 2 GiB more (25.56 against 24.20 GiB peak footprint, measured
  without the cache).

Run it again when the engine changes; this rewrites `results-macos.json` and the block above:

```sh
python3 -I tools/chat/qwen4-35b/bench_macos.py daemon --bin zig-out/bin/localrouter --config ROOT/config.json \
  --out /tmp/qwen4-bench-N --record
```

Setup:

```sh
tools/chat/qwen4-35b/fetch-macos.sh ROOT --models ~/models     # ~63 GB: the checkpoint and the drafter, or verifies them
tools/chat/qwen4-35b/setup-macos.sh ROOT --models ~/models --engine /path/to/zig-out/native/bin/tensorfold-native
```

Then merge the printed tool into the daemon's config. On an install from `deploy/mac` it is the optional profile
model `qwen4` (`bootstrap.sh --models ...,qwen4`, or `TOOLS="... qwen4-35b-a3b" deploy/mac/install.sh`), with the
engine at `QWEN4_BIN`, the checkpoint at `QWEN4_MODEL` and the drafter at `QWEN4_DRAFTER` (`deploy/mac/env.sh`).

**Parity with `qwen3.8-27b`.** `parity_macos.py` sends the same requests to both through a separate LocalRouter, one
model at a time, and keeps every request and reply. `qwen3.8-27b` ran as the live Mac tool runs it (TensorFold 1.1.4,
the DFlash2 drafter); `qwen4-35b-a3b` at `5b49ef108c` with this config:

| | `qwen3.8-27b` | `qwen4-35b-a3b` |
| --- | --- | --- |
| Images (one, two, a follow-up, 64 px, 2560x1440) | refused (text parts only) | 3 of 5 read right: the follow-up, the swatch's colour and the large picture's text; "LR-4521" read as "LP-4521", "ALPHA 17" / "BRAVO 42" as "ALPHA10;BETA42" |
| Tools (single, parallel, multi-turn, `tool_choice` required / none / named, `json_schema`, `json_object`) | all 8 | all 8 |
| Thinking on / off, `reasoning_effort` none / low / high, the voice request | all; `low` thinks more than `high` (203 against 154 tokens) | all; `low` thinks 13 tokens, `high` 109 |
| Streaming (`include_usage`, stop, length, usage = whole reply) | all 4 | all 4 |
| Sampling: temperature, `top_p`, `top_k`, `min_p`, seed | honoured | honoured |
| `presence_penalty`, `frequency_penalty` | ignored | honoured |
| `repetition_penalty`, DRY | ignored | ignored |
| Context 32,768: 31.8k answered, over the limit refused (400; an error event when streamed) | 26.5 s to the first token | 12.8 s at 31.6k in the bench (33.0 s in a parity run that shared the GPU) |
| Prompt cache, a 3.2k turn 2 cached / cold, same reply | 0.06 / 2.56 s | 0.15 / 1.42 s |
| Code decode with the drafter (512 tokens, streamed) | 205 tok/s (8.1 tokens a round) | 129 to 189 tok/s (4.3 a round) |
| A streamed reply dropped mid-way, then the same question twice | not run | both answered, the same, the tool still loaded |
| `n` = 2 | refused | works |
| `logprobs` | refused | refused |
| `/v1/responses`, MCP `chat` | work | work |

## Licences

| Part | Licence |
| --- | --- |
| TensorFold 1.1.1 (binary, fetched) | Apache 2.0 |
| Qwen3.8-27B-MLX-4bit (TensorFold; base Qwen/Qwen3.8-27B) | Apache 2.0 |
| Qwen3.8-27B-DFlash2 (z-lab) | Apache 2.0 |
| Inkling-2-Mini (thinkingmachines) | Apache 2.0 |
| Inkling-2-Mini-DFlash2 (incoai; the Mac's drafter) | Apache 2.0 |
| inkling-2-mini-recipe and the recipe kit release it carries (built on the box; the patches modify TensorFold, which keeps its own licences) | Apache 2.0 |
| Qwen4-35B-A3B-EXL3 (jayleaton; base Qwen/Qwen4-35B-A3B) | Apache 2.0 |
| Qwen4-35B-A3B-Dflash2 (RadixArk; the Qwen4 tool's drafter) | none declared on its repository |

LocalRouter does not distribute the binaries or the weights: each `fetch.sh` downloads them from their publishers,
Inkling's engine is built on the box from the recipe, and Qwen4's is built locally by its operator.
