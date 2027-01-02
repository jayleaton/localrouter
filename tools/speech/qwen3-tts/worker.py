#!/usr/bin/env python3
"""LocalRouter cmd worker for Qwen3-TTS 12 Hz on Apple Silicon (MLX, mlx-audio 0.6.13).

One JSON object a line on stdin and stdout; stdout carries protocol lines only (anything else that writes to fd 1 is
redirected to stderr), logs go to stderr.
  {"op":"load"}                                   -> {"ok":true,"resident":<bytes>,"cancel":"signal"}
  {"op":"generate","id","dir","request":{"speech":{...}}}
                     -> {"progress":{...}}* then {"ok":true,"files":["speech.wav"],"seed","ms"} or {"ok":false,...}
  {"op":"generate","id","dir","request":{"speech":{"input":"","clone":"clone.json"}}}
                     -> {"ok":true,"files":["voice.json"],"seed":0,"ms":...}
  {"op":"exit"} or EOF                            -> release and exit 0
SIGUSR1 during a generate (from the command's arrival to its reply) ends it with {"ok":false,"type":"cancelled"} and
the model stays loaded (the daemon's soft cancel, src/tool/process.zig); with no generate in hand it is ignored.

The tool's config arrives as JSON in LOCALROUTER_TOOL: `weights` is the MLX model directory (pins.json), `options`
holds variant (customvoice | base), voices, default_voice, streaming_interval, max_input_chars, instructions (a
template with one {s}), verify (size | sha256 | none), clone_rate and clone_working_bytes. The daemon owns the request
limits; the worker refuses anything the model cannot honour with invalid_request_error.

Variants:
- customvoice: mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit (Apache-2.0). Nine speakers, 24 kHz, streaming,
  and emotion/style instructions passed to the model's separate `instruct` field. The daemon writes a request's
  `instructions` into `input` through the tool's template (default "⟦{s}⟧ "); the worker splits that prefix back
  out and hands it to the model as `instruct`, so the direction is not spoken.
- base: mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16 (Apache-2.0). Voice cloning from a reference clip and its exact
  transcript. A LocalRouter cloned voice is stored in voice.json as one row of 16-bit PCM samples per reference
  (the model clones from audio + transcript, not discrete codec codes); `clone` writes it and `voice_references`
  reconstructs the reference waveform at the tool's clone_rate (24000 Hz).

`resident` is the process's physical footprint (proc_pid_rusage: on unified memory it includes the GPU buffers MLX
holds), measured after the warm-up decode. After every job the worker clears MLX's cache so only the model stays
resident. `{"op":"stats"}` (tests and baseline only) replies with the process's memory now and at peak.
"""
import ctypes
import gc
import json
import os
import platform
import select
import signal
import struct
import sys
import threading
import time
import wave

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROTO = os.fdopen(os.dup(1), "w", buffering=1)  # the protocol stream; fd 1 itself now points at stderr
os.dup2(2, 1)
sys.stdout = sys.stderr

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = os.path.join(HERE, "pins.json")
OUTPUT = "speech.wav"
VOICE_OUTPUT = "voice.json"
VOICE_FORMAT = "localrouter-voice/1"
SAMPLE_RATE = 24000
DEFAULT_STREAM_INTERVAL = 0.32
MAX_CLONE_REFERENCES = 8
PARENT = int(os.environ.get("LOCALROUTER_PARENT") or 0)

# options the worker reads; the rest are the daemon's (limits, bookings, residency)
OPTIONS = {"variant", "voices", "default_voice", "streaming_interval", "max_input_chars", "instructions", "verify",
           "clone_rate", "clone_working_bytes", "stream", "references", "min_speed", "max_speed", "presets"}
DAEMON_OPTIONS = {"clone_rate", "clone_codebooks", "clone_working_bytes", "stream", "references", "min_speed",
                  "max_speed", "presets"}


class Refused(Exception):
    """A request this model cannot serve: invalid_request_error (the API's 400)."""


class Cancelled(BaseException):
    """SIGUSR1 during a generate. Not an Exception, so no handler turns it into a server error."""


GENERATING = False


def log(msg):
    print(f"qwen3-tts: {msg}", file=sys.stderr, flush=True)


def send(obj):
    PROTO.write(json.dumps(obj, separators=(",", ":")) + "\n")
    PROTO.flush()


def orphaned():
    return PARENT not in (0, 1) and os.getppid() != PARENT


def watch_parent():
    """macOS has no PR_SET_PDEATHSIG: a thread ends the process within a second of the daemon going away."""
    def run():
        while not orphaned():
            time.sleep(1.0)
        log("daemon gone, exiting")
        os._exit(0)
    if PARENT not in (0, 1):
        threading.Thread(target=run, name="parent", daemon=True).start()


_pending = bytearray()


def generate_waiting():
    """A generate command the daemon has sent and this worker has not started: buffered, or unread on stdin."""
    if b'"generate"' in _pending:
        return True
    try:
        return bool(select.select([0], [], [], 0)[0])
    except (OSError, ValueError):
        return False


def read_line():
    """The next stdin line, or None on EOF or when the daemon is gone (checked at least once a second)."""
    while True:
        nl = _pending.find(b"\n")
        if nl >= 0:
            line = bytes(_pending[:nl])
            del _pending[:nl + 1]
            return line
        if orphaned():
            log("daemon gone, exiting")
            return None
        try:
            ready, _, _ = select.select([0], [], [], 1.0)
        except InterruptedError:
            continue
        if ready:
            chunk = os.read(0, 1 << 16)
            if not chunk:
                return bytes(_pending) if _pending.strip() else None
            _pending.extend(chunk)


class _RusageInfoV4(ctypes.Structure):
    # <sys/resource.h> struct rusage_info_v4: a 16-byte uuid, then 35 uint64 fields (padded generously).
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 64)]


_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True) if sys.platform == "darwin" else None
_PHYS_FOOTPRINT, _LIFETIME_MAX_PHYS_FOOTPRINT, _RESIDENT = 7, 28, 6


def footprint():
    """(physical footprint now, its lifetime peak, resident size) of this process in bytes, from proc_pid_rusage."""
    if _libc is None:
        return 0, 0, 0
    info = _RusageInfoV4()
    if _libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        return 0, 0, 0
    return int(info.v[_PHYS_FOOTPRINT]), int(info.v[_LIFETIME_MAX_PHYS_FOOTPRINT]), int(info.v[_RESIDENT])


def wav_header(rate, data_bytes):
    return (b"RIFF" + struct.pack("<I", 36 + data_bytes) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", data_bytes))


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def load_model(weights):
    """The one model-loading seam (tests replace it with a fake model)."""
    from mlx_audio.tts.utils import load_model as _load
    return _load(weights)


def read_pins():
    with open(PINS, encoding="utf-8") as f:
        return json.load(f)


def pcm16(audio):
    """float32 samples in [-1, 1] -> little-endian signed 16-bit PCM bytes."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def read_wav_pcm16(path, rate):
    """Mono 16-bit PCM WAV at `rate` -> int16 samples."""
    try:
        with wave.open(path, "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise Refused(f"{os.path.basename(path)}: clone audio must be mono 16-bit PCM WAV")
            if w.getframerate() != rate:
                raise Refused(f"{os.path.basename(path)}: clone audio is {w.getframerate()} Hz, the model takes {rate} Hz "
                              "(set the tool's clone_rate to 24000)")
            raw = w.readframes(w.getnframes())
    except (OSError, wave.Error, EOFError) as e:
        raise Refused(f"{os.path.basename(path)}: clone audio could not be read ({e})")
    return np.frombuffer(raw, dtype="<i2").copy()


class Options:
    def __init__(self, tool):
        o = tool.get("options") or {}
        unknown = sorted(set(o) - OPTIONS - DAEMON_OPTIONS)
        if unknown:
            log(f"options not used by the worker: {unknown}")
        self.id = tool.get("id") or "qwen3-tts"
        self.weights = tool.get("weights") or ""
        if not self.weights:
            raise ValueError("weights (the MLX model directory) is required")
        self.variant = o.get("variant", "customvoice")
        if self.variant not in ("customvoice", "base"):
            raise ValueError("variant must be customvoice or base")
        self.voices = [str(v) for v in (o.get("voices") or [])]
        self.default_voice = o.get("default_voice") or ""
        self.streaming_interval = float(o.get("streaming_interval", DEFAULT_STREAM_INTERVAL))
        if not 0.0 < self.streaming_interval <= 10.0:
            raise ValueError("streaming_interval must be in (0, 10] seconds")
        self.max_input_chars = int(o.get("max_input_chars", 4096))
        self.instructions = o.get("instructions") or ""
        self.verify = o.get("verify", "size")
        if self.verify not in ("size", "sha256", "none"):
            raise ValueError("verify must be size, sha256 or none")
        self.clone_rate = int(o.get("clone_rate", SAMPLE_RATE))
        if self.clone_rate != SAMPLE_RATE:
            raise ValueError(f"clone_rate must be {SAMPLE_RATE} (the model's rate)")


class Worker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.opts = Options(cfg)
        self.model = None
        self.generating = False
        self.decoding = False
        self.sending = False
        self.cancel_held = False

    def ready(self):
        return self.model is not None

    def resident(self):
        return footprint()[0]

    def _check_weights(self):
        w = self.opts.weights
        if not os.path.isdir(w):
            raise RuntimeError(f"{w}: the model directory is missing (fetch_model.py)")
        if self.opts.verify == "none":
            return
        pins = read_pins()[self.opts.variant]
        for f in pins["selected_files"]:
            p = os.path.join(w, f["path"])
            if not os.path.isfile(p) or os.path.getsize(p) != f["size_bytes"]:
                raise RuntimeError(f"{p}: missing or not the pinned size ({f['size_bytes']} bytes): run fetch_model.py")
            if self.opts.verify == "sha256" and sha256_file(p) != f["sha256"]:
                raise RuntimeError(f"{p}: sha256 differs from the pin: run fetch_model.py")

    def _warm_up(self):
        """One short streamed decode: compiles the Metal kernels so the first request is warm."""
        if self.opts.variant == "customvoice":
            voice = self.opts.default_voice or (self.opts.voices[0] if self.opts.voices else "")
            if not voice:
                raise RuntimeError("customvoice needs default_voice or voices")
            for _ in self.model.generate(text="Hello.", voice=voice.lower(), stream=True,
                                         streaming_interval=self.opts.streaming_interval):
                pass
        else:
            # Base: a built-in-voice decode if the model takes one; otherwise nothing to warm without a reference.
            try:
                for _ in self.model.generate(text="Hello.", stream=True,
                                             streaming_interval=self.opts.streaming_interval):
                    pass
            except Exception as e:  # noqa: BLE001
                log(f"base warm-up without a reference skipped: {e}")

    def load(self):
        if self.ready():
            return {"ok": True, "resident": self.resident(), "cancel": "signal"}
        self.release()
        try:
            if sys.platform != "darwin" or platform.machine() != "arm64":
                raise RuntimeError("this worker runs on macOS on Apple Silicon only (MLX)")
            self._check_weights()
            t = time.monotonic()
            model = load_model(self.opts.weights)
            loaded = time.monotonic() - t
            self.model = model
            t = time.monotonic()
            self._warm_up()
            warmed = time.monotonic() - t
            import mlx.core as mx
            mx.clear_cache()
        except BaseException:
            self.release()
            raise
        log(f"loaded {self.opts.weights} {self.opts.variant} on {mx.default_device()} in {loaded:.1f}s, warmed in {warmed:.1f}s")
        return {"ok": True, "resident": self.resident(), "cancel": "signal"}

    def release(self):
        self.model = None
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def stats(self):
        try:
            import mlx.core as mx
            mlx = {"mlx_active": int(mx.get_active_memory()), "mlx_cache": int(mx.get_cache_memory()),
                   "mlx_peak": int(mx.get_peak_memory())}
        except Exception:
            mlx = {}
        now, peak, rss = footprint()
        return {"ok": True, "stats": {"footprint": now, "footprint_peak": peak, "rss": rss, **mlx}}

    def _split_instructions(self, text):
        """The daemon writes instructions into input through the tool's template; split them back out."""
        template = self.opts.instructions
        if not template or "{s}" not in template:
            return None, text
        prefix, suffix = template.split("{s}", 1)
        at = len(text) - len(text.lstrip(" \t\r\n"))
        while text.startswith("<|", at):
            end = text.find("|>", at + 2)
            if end < 0:
                break
            at = end + 2
        if not text.startswith(prefix, at):
            return None, text
        start = at + len(prefix)
        end = text.find(suffix, start)
        if end < 0:
            return None, text
        said = text[start:end]
        rest = text[:at] + text[end + len(suffix):]
        return said, rest

    def _speaker(self, voice):
        speakers = [s.lower() for s in self.model.get_supported_speakers()]
        v = (voice or "").lower()
        if v not in speakers:
            raise Refused(f"model '{self.opts.id}' has no voice '{voice}'; its voices: {', '.join(self.model.get_supported_speakers())}")
        return v

    def _clone_audio(self, job_dir, name):
        """voice.json's references -> one reference waveform and transcript for the Base model."""
        path = os.path.join(job_dir, name)
        if os.path.dirname(os.path.normpath(name)) or name.startswith("."):
            raise Refused("voice_references must name a file in the job directory")
        try:
            with open(path, encoding="utf-8") as f:
                obj = json.load(f)
        except (OSError, ValueError) as e:
            raise Refused(f"{name}: voice references could not be read ({e})")
        refs = obj.get("references") if isinstance(obj, dict) else obj
        if not isinstance(refs, list) or not refs:
            raise Refused("voice_references must hold a non-empty list of {text, vq_codes}")
        waves, texts = [], []
        for i, ref in enumerate(refs):
            if not isinstance(ref, dict) or not isinstance(ref.get("text"), str) or not ref["text"].strip():
                raise Refused(f"voice_references[{i}]: text must be the clip's exact words")
            codes = ref.get("vq_codes")
            if not isinstance(codes, list) or len(codes) != 1 or not isinstance(codes[0], list) or not codes[0]:
                raise Refused(f"voice_references[{i}]: vq_codes must hold one row of the reference's 16-bit PCM samples")
            row = codes[0]
            if not all(isinstance(x, int) and -32768 <= x <= 32767 for x in row):
                raise Refused(f"voice_references[{i}]: vq_codes must hold 16-bit PCM samples")
            waves.append(np.asarray(row, dtype=np.float32) / 32768.0)
            texts.append(ref["text"].strip())
        return np.concatenate(waves), " ".join(texts)

    def _generate(self, text, stream, voice=None, instruct=None, ref_audio=None, ref_text=None):
        """Yield the model's GenerationResult chunks (stream) or its one result (whole)."""
        import mlx.core as mx
        kw = {"text": text, "stream": stream, "streaming_interval": self.opts.streaming_interval}
        if voice is not None:
            kw["voice"] = voice
        if instruct:
            kw["instruct"] = instruct
        if ref_audio is not None:
            kw["ref_audio"] = mx.array(ref_audio, dtype=mx.float32)
            kw["ref_text"] = ref_text
        return self.model.generate(**kw)

    def _speak(self, job_dir, r):
        input_text = r.get("input") or ""
        if not input_text.strip():
            raise Refused("the input has nothing to speak")
        speed = r.get("speed", 1)
        if speed not in (None, 1, 1.0):
            raise Refused(f"model '{self.opts.id}' takes only speed 1")
        if r.get("preset"):
            raise Refused(f"model '{self.opts.id}' has no presets")
        if r.get("references"):
            raise Refused(f"model '{self.opts.id}' takes no voice references")
        stream = bool(r.get("stream"))
        seed = int(r.get("seed") or 0)
        import mlx.core as mx
        mx.random.seed(seed)
        instruct, text = self._split_instructions(input_text)
        if len(text) > self.opts.max_input_chars:
            raise Refused(f"model '{self.opts.id}' takes at most {self.opts.max_input_chars} characters of input")
        voice_references = r.get("voice_references") or ""
        if voice_references:
            if self.opts.variant != "base":
                raise Refused(f"model '{self.opts.id}' has no cloned voices")
            wave, ref_text = self._clone_audio(job_dir, voice_references)
            gen = self._generate(text, stream, ref_audio=wave, ref_text=ref_text)
        elif self.opts.variant == "customvoice":
            voice = r.get("voice") or self.opts.default_voice
            if not voice:
                raise Refused(f"model '{self.opts.id}' needs a voice; its voices: {', '.join(self.model.get_supported_speakers())}")
            gen = self._generate(text, stream, voice=self._speaker(voice), instruct=instruct)
        else:
            if r.get("voice"):
                raise Refused(f"model '{self.opts.id}' has no preset voices; clone a voice from recordings")
            gen = self._generate(text, stream)
        out = os.path.join(job_dir, OUTPUT)
        self.decoding = True
        try:
            if self.cancel_held:
                raise Cancelled()
            if stream:
                n = 0
                with open(out, "wb") as f:
                    f.write(wav_header(SAMPLE_RATE, 0xFFFFFFFF - 36))
                    f.flush()
                    for result in gen:
                        if self.cancel_held:
                            raise Cancelled()
                        data = pcm16(result.audio)
                        f.write(data)
                        f.flush()
                        n += len(data)
                    os.pwrite(f.fileno(), wav_header(SAMPLE_RATE, n), 0)
            else:
                audio = np.zeros(0, dtype=np.float32)
                for result in gen:
                    audio = np.concatenate([audio, np.asarray(result.audio, dtype=np.float32).reshape(-1)])
                data = pcm16(audio)
                with open(out, "wb") as f:
                    f.write(wav_header(SAMPLE_RATE, len(data)))
                    f.write(data)
        finally:
            self.decoding = self.sending = self.cancel_held = False
            mx.clear_cache()
        return {"ok": True, "files": [OUTPUT], "seed": seed, "ms": 0, "finish_reason": "stop"}

    def _clone(self, job_dir, name):
        if self.opts.variant != "base":
            raise Refused(f"model '{self.opts.id}' cannot clone a voice")
        if os.path.dirname(os.path.normpath(name)) or name.startswith("."):
            raise Refused("clone must name a file in the job directory")
        try:
            with open(os.path.join(job_dir, name), encoding="utf-8") as f:
                spec = json.load(f)
        except (OSError, ValueError) as e:
            raise Refused(f"clone: {name} cannot be read ({e})")
        refs = spec.get("references") if isinstance(spec, dict) else None
        if not isinstance(refs, list) or not 1 <= len(refs) <= MAX_CLONE_REFERENCES:
            raise Refused(f"clone: references must be a list of 1 to {MAX_CLONE_REFERENCES} {{audio, text}}")
        out_refs = []
        for i, ref in enumerate(refs):
            audio = ref.get("audio") if isinstance(ref, dict) else None
            text = ref.get("text") if isinstance(ref, dict) else None
            if not isinstance(audio, str) or os.path.basename(audio) != audio or audio.startswith("."):
                raise Refused(f"reference {i}: audio must name a file in the job directory")
            if not isinstance(text, str) or not text.strip():
                raise Refused(f"reference {i}: text must be the clip's exact words")
            samples = read_wav_pcm16(os.path.join(job_dir, audio), SAMPLE_RATE)
            if len(samples) == 0:
                raise Refused(f"reference {i}: {audio} holds no audio")
            out_refs.append({"text": text.strip(), "frames": int(len(samples)),
                             "vq_codes": [[int(x) for x in samples.tolist()]]})
        write_json(os.path.join(job_dir, VOICE_OUTPUT), {"format": VOICE_FORMAT, "references": out_refs})
        return {"ok": True, "files": [VOICE_OUTPUT], "seed": 0, "ms": 0}

    def generate(self, cmd):
        t = time.monotonic()
        self.generating = True
        try:
            req = (cmd.get("request") or {}).get("speech")
            if not isinstance(req, dict):
                raise Refused("this tool serves speech requests only")
            job_dir = cmd.get("dir") or ""
            if not os.path.isdir(job_dir):
                raise Refused("job directory does not exist")
            if not self.ready():
                self.load()
            if req.get("clone"):
                reply = self._clone(job_dir, req["clone"])
            else:
                reply = self._speak(job_dir, req)
            reply["ms"] = int((time.monotonic() - t) * 1000)
            return reply
        except Refused as e:
            return {"ok": False, "error": str(e), "type": "invalid_request_error"}
        except Cancelled:
            return {"ok": False, "error": "cancelled", "type": "cancelled"}
        except Exception as e:  # noqa: BLE001
            log(f"generate failed: {type(e).__name__}: {e}")
            return {"ok": False, "error": f"{type(e).__name__}: {e}", "type": "server_error"}
        finally:
            self.generating = False


def main():
    if orphaned():
        return 0
    watch_parent()
    try:
        cfg = json.loads(os.environ.get("LOCALROUTER_TOOL") or "{}")
    except json.JSONDecodeError as e:
        log(f"LOCALROUTER_TOOL is not JSON: {e}")
        return 2
    try:
        w = Worker(cfg)
    except (ValueError, TypeError) as e:
        log(f"bad tool config: {e}")
        return 2

    def on_cancel(signum, frame):
        if w.decoding and not w.sending:
            raise Cancelled()
        if w.decoding or w.generating or generate_waiting():
            w.cancel_held = True
    signal.signal(signal.SIGUSR1, on_cancel)

    while True:
        line = read_line()
        if line is None:
            break
        try:
            cmd = json.loads(line)
            op = cmd.get("op")
        except (json.JSONDecodeError, AttributeError) as e:
            send({"ok": False, "error": f"bad command line: {e}", "type": "protocol_error"})
            continue
        if op == "exit":
            break
        try:
            if op == "load":
                send(w.load())
            elif op == "generate":
                send(w.generate(cmd))
            elif op == "stats":
                send(w.stats())
            else:
                send({"ok": False, "error": f"unknown op {op!r}", "type": "protocol_error"})
        except Cancelled:
            log(f"{op} cancelled")
            send({"ok": False, "error": "cancelled", "type": "cancelled"})
        except Exception as e:  # keep serving: one failed job is not a dead worker
            log(f"{op} failed: {type(e).__name__}: {e}")
            send({"ok": False, "error": f"{op} failed: {type(e).__name__}: {e}", "type": "server_error"})
        finally:
            w.generating = w.cancel_held = False
    w.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
