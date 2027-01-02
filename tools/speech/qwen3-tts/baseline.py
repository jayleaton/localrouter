#!/usr/bin/env python3
"""The macOS Qwen3-TTS baseline: the real worker over its protocol, with times, memory and streaming receipts.

    ROOT/venv/bin/python -I tools/speech/qwen3-tts/baseline.py --weights DIR --out OUT.json
        [--variant customvoice|base] [--texts FILE] [--speakers Ryan,Aiden,...]
        [--ref-audio WAV --ref-text TEXT] [--save-wavs DIR]

CustomVoice: load, then five lines of tools/speech/drama3/compare-texts.txt per speaker (streamed, interval 0.32),
round-robin voice switches, an interval sweep, a whole reply and an instructed line. Base: load, clone a reference
clip (clone.json -> voice.json), speak five lines with the cloned voice, and a no-reference probe. Memory is the
worker's physical footprint (proc_pid_rusage), sampled every 50 ms. Hold the machine's GPU lock while it runs.
The report is sanitized: paths are placeholders, no hostnames or usernames.
"""
import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEXTS = os.path.join(HERE, "..", "drama3", "compare-texts.txt")
SPEAKERS = ["Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Eric"]
SAMPLE_RATE = 24000


class RU(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 64)]


_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)


def footprint(pid):
    r = RU()
    if _libc.proc_pid_rusage(pid, 4, ctypes.byref(r)) != 0:
        return 0, 0
    return int(r.v[7]), int(r.v[28])


class Sampler:
    def __init__(self, pid):
        self.pid = pid
        self.peak = 0
        self.stop = False
        import threading
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop:
            now, peak = footprint(self.pid)
            self.peak = max(self.peak, peak, now)
            time.sleep(0.05)


class Worker:
    def __init__(self, cfg, log_path):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "worker.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  env=dict(os.environ, LOCALROUTER_TOOL=json.dumps(cfg)), start_new_session=True)

    def call(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"worker exited ({self.p.poll()})")
            m = json.loads(line)
            if "progress" not in m:
                return m

    def exit(self):
        self.p.stdin.write(json.dumps({"op": "exit"}) + "\n")
        self.p.stdin.flush()
        return self.p.wait(timeout=120)


def wav_duration(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate()


def wait_first_audio(path, t0, deadline=60.0):
    while time.monotonic() - t0 < deadline:
        try:
            if os.path.getsize(path) > 44:
                return time.monotonic() - t0
        except OSError:
            pass
        time.sleep(0.005)
    return None


def speak(w, root, n, text, voice="", stream=True, interval=0.32, instructions=None, voice_refs=None):
    job = os.path.join(root, f"job{n}")
    shutil.rmtree(job, ignore_errors=True)
    os.makedirs(job)
    said = text
    if instructions:
        said = f"⟦{instructions}⟧ {text}"
    req = {"input": said, "voice": voice, "stream": stream, "seed": n}
    if voice_refs:
        shutil.copyfile(voice_refs, os.path.join(job, "voice.json"))
        req["voice_references"] = "voice.json"
    t0 = time.monotonic()
    w.p.stdin.write(json.dumps({"op": "generate", "id": f"s{n}", "dir": job,
                                "request": {"speech": req}}) + "\n")
    w.p.stdin.flush()
    out = os.path.join(job, "speech.wav")
    first = wait_first_audio(out, t0) if stream else None
    while True:
        line = w.p.stdout.readline()
        if not line:
            raise RuntimeError(f"worker exited ({w.p.poll()})")
        m = json.loads(line)
        if "progress" not in m:
            break
    total = time.monotonic() - t0
    if not m.get("ok"):
        raise RuntimeError(f"generate failed: {m}")
    dur = wav_duration(out)
    return {"first_audio_s": round(first if first is not None else total, 3), "total_s": round(total, 3),
            "audio_s": round(dur, 3), "rtf": round(total / dur, 4) if dur else None}, out


def resample_to_24k(src, dst):
    with wave.open(src, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE:
        n = int(round(len(x) * SAMPLE_RATE / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    pcm = np.clip(x, -32768, 32767).astype("<i2")
    with wave.open(dst, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="customvoice", choices=("customvoice", "base"))
    ap.add_argument("--texts", default=DEFAULT_TEXTS)
    ap.add_argument("--speakers", default=",".join(SPEAKERS))
    ap.add_argument("--ref-audio")
    ap.add_argument("--ref-text")
    ap.add_argument("--save-wavs")
    a = ap.parse_args()
    texts = [ln.strip() for ln in open(a.texts, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
    speakers = [s for s in a.speakers.split(",") if s]
    root = tempfile.mkdtemp(prefix="qwen3-tts-baseline-")
    log_path = os.path.join(root, "worker.log")
    if a.variant == "customvoice":
        options = {"variant": "customvoice", "voices": speakers, "default_voice": speakers[0],
                   "instructions": "⟦{s}⟧ ", "streaming_interval": 0.32, "max_input_chars": 4096,
                   "stream": True, "references": False, "min_speed": 1, "max_speed": 1, "verify": "size"}
    else:
        options = {"variant": "base", "clone_rate": SAMPLE_RATE, "clone_working_bytes": 268435456,
                   "stream": True, "references": False, "min_speed": 1, "max_speed": 1, "verify": "size"}
    cfg = {"id": "qwen3-tts-" + a.variant, "kind": "speech", "weights": a.weights, "options": options}
    w = Worker(cfg, log_path)
    sampler = Sampler(w.p.pid)
    t = time.monotonic()
    r = w.call({"op": "load"})
    if not r.get("ok"):
        raise SystemExit(f"load failed: {r}")
    load_s = round(time.monotonic() - t, 3)
    report = {"date": time.strftime("%Y-%m-%d", time.gmtime()), "host": "Apple M5 Ultra", "model": "Qwen3-TTS",
              "variant": a.variant, "mlx_audio": "0.6.13", "load_s": load_s, "resident_bytes": r["resident"],
              "speakers": speakers if a.variant == "customvoice" else [], "voices": {}, "switch": []}
    print(f"load {load_s} s, resident {r['resident'] / 2**30:.2f} GiB", flush=True)
    n = [0]
    if a.variant == "customvoice":
        for v in speakers:
            rows = []
            for i, text in enumerate(texts[:5]):
                n[0] += 1
                st, out = speak(w, root, n[0], text, voice=v, stream=True, interval=0.32)
                st["line"] = i
                rows.append(st)
                if i == 0 and a.save_wavs:
                    os.makedirs(a.save_wavs, exist_ok=True)
                    shutil.copyfile(out, os.path.join(a.save_wavs, f"qwen3tts_{v}_line0.wav"))
            firsts = [x["first_audio_s"] for x in rows[1:]]
            rtfs = [x["rtf"] for x in rows[1:] if x["rtf"] is not None]
            report["voices"][v] = {"first_line": rows[0],
                                   "warm_first_audio_p50_s": round(statistics.median(firsts), 3) if firsts else None,
                                   "warm_rtf_p50": round(statistics.median(rtfs), 4) if rtfs else None,
                                   "warm_rtf_range": [min(rtfs), max(rtfs)] if rtfs else None}
            print(v, json.dumps({k: report["voices"][v][k] for k in ("first_line", "warm_first_audio_p50_s", "warm_rtf_p50")}), flush=True)
        for rnd in range(2):
            for v in speakers:
                n[0] += 1
                st, _ = speak(w, root, n[0], texts[1 + (rnd % (len(texts) - 1))], voice=v, stream=True, interval=0.32)
                report["switch"].append({"round": rnd + 1, "voice": v, **st})
        sw = [x["first_audio_s"] for x in report["switch"]]
        sw_rtf = [x["rtf"] for x in report["switch"] if x["rtf"] is not None]
        report["switch_summary"] = {"first_audio_p50_s": round(statistics.median(sw), 3), "first_audio_max_s": max(sw),
                                    "rtf_p50": round(statistics.median(sw_rtf), 4)}
        print("switch", json.dumps(report["switch_summary"]), flush=True)
        sweep = {}
        for interval in (0.16, 0.32, 0.64, 2.0):
            n[0] += 1
            st, _ = speak(w, root, n[0], texts[0], voice=speakers[0], stream=True, interval=interval)
            sweep[str(interval)] = st
        report["interval_sweep"] = sweep
        n[0] += 1
        report["nonstream"], _ = speak(w, root, n[0], texts[0], voice=speakers[0], stream=False)
        n[0] += 1
        report["instruct"], _ = speak(w, root, n[0], "I'm fine, thank you.", voice=speakers[0], stream=True,
                                      interval=0.32, instructions="whispering, nervous")
        print("sweep", json.dumps(sweep), flush=True)
        print("nonstream", json.dumps(report["nonstream"]), flush=True)
        print("instruct", json.dumps(report["instruct"]), flush=True)
    else:
        if not a.ref_audio or not a.ref_text:
            raise SystemExit("--variant base needs --ref-audio WAV and --ref-text TEXT")
        job = os.path.join(root, "clone")
        os.makedirs(job)
        resample_to_24k(a.ref_audio, os.path.join(job, "ref0.wav"))
        with open(os.path.join(job, "clone.json"), "w", encoding="utf-8") as f:
            json.dump({"name": "Sam", "references": [{"audio": "ref0.wav", "text": a.ref_text}]}, f)
        t = time.monotonic()
        cr = w.call({"op": "generate", "id": "clone", "dir": job,
                     "request": {"speech": {"input": "", "clone": "clone.json"}}})
        clone_s = round(time.monotonic() - t, 3)
        if not cr.get("ok"):
            raise SystemExit(f"clone failed: {cr}")
        voice_json = os.path.join(job, "voice.json")
        voice = json.load(open(voice_json, encoding="utf-8"))
        report["clone"] = {"seconds": clone_s, "references": len(voice["references"]),
                           "frames": [x["frames"] for x in voice["references"]]}
        rows = []
        for i, text in enumerate(texts[:5]):
            n[0] += 1
            st, out = speak(w, root, n[0], text, stream=True, interval=0.32, voice_refs=voice_json)
            st["line"] = i
            rows.append(st)
            if i == 0 and a.save_wavs:
                os.makedirs(a.save_wavs, exist_ok=True)
                shutil.copyfile(out, os.path.join(a.save_wavs, "qwen3tts_base_clone_line0.wav"))
        firsts = [x["first_audio_s"] for x in rows[1:]]
        rtfs = [x["rtf"] for x in rows[1:] if x["rtf"] is not None]
        report["clone_speak"] = {"first_line": rows[0],
                                 "warm_first_audio_p50_s": round(statistics.median(firsts), 3) if firsts else None,
                                 "warm_rtf_p50": round(statistics.median(rtfs), 4) if rtfs else None,
                                 "warm_rtf_range": [min(rtfs), max(rtfs)] if rtfs else None}
        print("clone", json.dumps(report["clone"]), flush=True)
        print("clone_speak", json.dumps({k: report["clone_speak"][k] for k in ("first_line", "warm_first_audio_p50_s", "warm_rtf_p50")}), flush=True)
        n[0] += 1
        try:
            report["noref"], _ = speak(w, root, n[0], texts[0], stream=True, interval=0.32)
            print("noref", json.dumps(report["noref"]), flush=True)
        except Exception as e:
            report["noref"] = {"error": str(e)}
            print("noref error", report["noref"], flush=True)
    after, peak = footprint(w.p.pid)
    sampler.stop = True
    report["after"] = {"footprint": after, "footprint_peak": max(peak, sampler.peak)}
    report["exit"] = w.exit()
    report["commands"] = ["python3 -I tools/speech/qwen3-tts/baseline.py --weights $WEIGHTS --out $OUT --variant " + a.variant]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1, ensure_ascii=False)
    shutil.rmtree(root, ignore_errors=True)
    print(f"after footprint {after / 2**30:.2f} GiB peak {report['after']['footprint_peak'] / 2**30:.2f} GiB; {a.out}", flush=True)


if __name__ == "__main__":
    main()
