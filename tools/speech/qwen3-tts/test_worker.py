"""Tests for tools/speech/qwen3-tts/worker.py against a fake model (no weights, no GPU).

    venv/bin/python -I tools/speech/qwen3-tts/test_worker.py

The fake model records every generate call and yields deterministic 24 kHz audio. The subprocess test runs the real
worker protocol with a fake mlx_audio package on PYTHONPATH, so load/generate/exit and the JSON lines are exercised
without a checkpoint.
"""
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import worker as qw  # noqa: E402


class FakeResult:
    def __init__(self, audio):
        self.audio = audio


class FakeModel:
    sample_rate = 24000

    def __init__(self, variant="customvoice", chunks=3):
        self.variant = variant
        self.chunks = chunks
        self.calls = []

    def get_supported_speakers(self):
        return ["ryan", "aiden", "vivian", "serena", "uncle_fu", "eric", "dylan", "ono_anna", "sohee"]

    def generate(self, **kw):
        self.calls.append(kw)
        if kw.get("stream"):
            for i in range(self.chunks):
                yield FakeResult(np.full(1200, 0.25 * (i + 1), dtype=np.float32))
        else:
            yield FakeResult(np.full(2400, 0.5, dtype=np.float32))


def wav_bytes(samples, rate=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return buf.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.weights = os.path.join(self.tmp.name, "weights")
        os.makedirs(self.weights)
        self.job = os.path.join(self.tmp.name, "job")
        os.makedirs(self.job)
        self.fake = FakeModel()
        self._orig_load = qw.load_model
        qw.load_model = lambda weights: self.fake
        self._orig_fp = qw.footprint
        qw.footprint = lambda: (123456, 234567, 1000)

    def tearDown(self):
        qw.load_model = self._orig_load
        qw.footprint = self._orig_fp
        self.tmp.cleanup()

    def worker(self, **options):
        tool = {"id": "qwen3-tts-1.7b", "kind": "speech", "weights": self.weights,
                "options": {"verify": "none", "voices": ["Ryan", "Aiden"], "default_voice": "Ryan",
                            "instructions": "⟦{s}⟧ ", **options}}
        return qw.Worker(tool)

    def speech(self, w, **req):
        return w.generate({"op": "generate", "id": "s1", "dir": self.job, "request": {"speech": req}})


class TestLoad(Base):
    def test_load_and_resident(self):
        w = self.worker()
        r = w.load()
        self.assertTrue(r["ok"])
        self.assertEqual(r["resident"], 123456)
        self.assertEqual(r["cancel"], "signal")
        self.assertTrue(w.ready())
        self.assertEqual(len(self.fake.calls), 1)  # warm-up
        self.assertEqual(self.fake.calls[0]["text"], "Hello.")
        self.assertEqual(self.fake.calls[0]["voice"], "ryan")
        self.assertTrue(self.fake.calls[0]["stream"])

    def test_load_failure_releases(self):
        w = self.worker()
        qw.load_model = lambda weights: (_ for _ in ()).throw(RuntimeError("bad weights"))
        with self.assertRaises(RuntimeError):
            w.load()
        self.assertFalse(w.ready())

    def test_verify_size_missing_file(self):
        w = self.worker(verify="size")
        # pins.json has files; the empty weights dir fails the size check
        with self.assertRaises(RuntimeError):
            w.load()
        self.assertFalse(w.ready())


class TestCustomVoice(Base):
    def test_whole(self):
        w = self.worker(); w.load(); self.fake.calls.clear()
        r = self.speech(w, input="Good morning.", voice="Ryan", seed=7)
        self.assertTrue(r["ok"])
        self.assertEqual(r["files"], ["speech.wav"])
        self.assertEqual(r["finish_reason"], "stop")
        call = self.fake.calls[-1]
        self.assertEqual(call["text"], "Good morning.")
        self.assertEqual(call["voice"], "ryan")
        self.assertFalse(call["stream"])
        with wave.open(os.path.join(self.job, "speech.wav"), "rb") as f:
            self.assertEqual((f.getnchannels(), f.getsampwidth(), f.getframerate()), (1, 2, 24000))
            self.assertEqual(f.getnframes(), 2400)
            pcm = np.frombuffer(f.readframes(2400), dtype="<i2")
            self.assertTrue(np.all(pcm == int(0.5 * 32767)))

    def test_stream(self):
        w = self.worker(); w.load(); self.fake.calls.clear()
        r = self.speech(w, input="Stream me.", voice="Aiden", stream=True)
        self.assertTrue(r["ok"])
        with wave.open(os.path.join(self.job, "speech.wav"), "rb") as f:
            self.assertEqual(f.getnframes(), 3 * 1200)
            self.assertEqual(f.getframerate(), 24000)
            pcm = np.frombuffer(f.readframes(3 * 1200), dtype="<i2")
            self.assertTrue(np.all(pcm[:1200] == int(0.25 * 32767)))
            self.assertTrue(np.all(pcm[1200:2400] == int(0.5 * 32767)))
            self.assertTrue(np.all(pcm[2400:] == int(0.75 * 32767)))

    def test_instructions_are_split_out(self):
        w = self.worker(); w.load(); self.fake.calls.clear()
        r = self.speech(w, input="⟦whispering, nervous⟧ I am fine.", voice="Ryan")
        self.assertTrue(r["ok"])
        call = self.fake.calls[-1]
        self.assertEqual(call["text"], "I am fine.")
        self.assertEqual(call["instruct"], "whispering, nervous")

    def test_voice_case_and_default(self):
        w = self.worker(); w.load(); self.fake.calls.clear()
        self.assertTrue(self.speech(w, input="Hi.", voice="aiden")["ok"])
        self.assertEqual(self.fake.calls[-1]["voice"], "aiden")
        self.assertTrue(self.speech(w, input="Hi.")["ok"])
        self.assertEqual(self.fake.calls[-1]["voice"], "ryan")

    def test_refusals(self):
        w = self.worker(); w.load()
        self.assertEqual(self.speech(w, input="Hi.", voice="Nobody")["type"], "invalid_request_error")
        self.assertEqual(self.speech(w, input="Hi.", speed=1.5)["type"], "invalid_request_error")
        self.assertEqual(self.speech(w, input="Hi.", preset="cheerful")["type"], "invalid_request_error")
        self.assertEqual(self.speech(w, input="Hi.", references="references.json")["type"], "invalid_request_error")
        self.assertEqual(self.speech(w, input="")["type"], "invalid_request_error")
        r = w.generate({"op": "generate", "id": "c", "dir": self.job,
                        "request": {"speech": {"input": "", "clone": "clone.json"}}})
        self.assertEqual(r["type"], "invalid_request_error")

    def test_cancel(self):
        class CancelModel(FakeModel):
            def generate(self, **kw):
                if kw.get("text") == "Hello.":
                    yield FakeResult(np.full(1200, 0.1, dtype=np.float32))
                    return
                yield FakeResult(np.full(1200, 0.1, dtype=np.float32))
                raise qw.Cancelled()
        self.fake = CancelModel()
        w = self.worker(); w.load()
        r = self.speech(w, input="Cancel me.", stream=True)
        self.assertEqual(r["type"], "cancelled")
        self.assertTrue(w.ready())

    def test_stats(self):
        w = self.worker(); w.load()
        s = w.stats()
        self.assertTrue(s["ok"])
        self.assertEqual(s["stats"]["footprint"], 123456)
        self.assertEqual(s["stats"]["footprint_peak"], 234567)


class TestBaseClone(Base):
    def base_worker(self):
        tool = {"id": "qwen3-tts-0.6b-base", "kind": "speech", "weights": self.weights,
                "options": {"variant": "base", "verify": "none", "clone_rate": 24000,
                            "clone_working_bytes": 268435456, "stream": True}}
        return qw.Worker(tool)

    def test_clone_then_speak(self):
        w = self.base_worker(); w.load(); self.fake.calls.clear()
        samples = np.arange(-1000, 1000, dtype="<i2")
        with open(os.path.join(self.job, "ref0.wav"), "wb") as f:
            f.write(wav_bytes(samples))
        with open(os.path.join(self.job, "clone.json"), "w", encoding="utf-8") as f:
            json.dump({"name": "Sam", "references": [{"audio": "ref0.wav", "text": "This is my voice."}]}, f)
        r = w.generate({"op": "generate", "id": "c", "dir": self.job,
                        "request": {"speech": {"input": "", "clone": "clone.json"}}})
        self.assertTrue(r["ok"])
        self.assertEqual(r["files"], ["voice.json"])
        with open(os.path.join(self.job, "voice.json"), encoding="utf-8") as f:
            voice = json.load(f)
        ref = voice["references"][0]
        self.assertEqual(ref["text"], "This is my voice.")
        self.assertEqual(ref["frames"], len(samples))
        self.assertEqual(ref["vq_codes"], [[int(x) for x in samples.tolist()]])
        r = self.speech(w, input="Hello from the clone.", voice_references="voice.json")
        self.assertTrue(r["ok"])
        call = self.fake.calls[-1]
        self.assertEqual(call["text"], "Hello from the clone.")
        self.assertEqual(call["ref_text"], "This is my voice.")
        self.assertEqual(len(np.asarray(call["ref_audio"]).reshape(-1)), len(samples))
        self.assertAlmostEqual(float(np.asarray(call["ref_audio"]).reshape(-1)[0]), -1000 / 32768.0, places=5)

    def test_clone_refuses_bad_rate(self):
        w = self.base_worker(); w.load()
        with open(os.path.join(self.job, "ref0.wav"), "wb") as f:
            f.write(wav_bytes(np.zeros(100, dtype="<i2"), rate=44100))
        with open(os.path.join(self.job, "clone.json"), "w", encoding="utf-8") as f:
            json.dump({"name": "Sam", "references": [{"audio": "ref0.wav", "text": "hi"}]}, f)
        r = w.generate({"op": "generate", "id": "c", "dir": self.job,
                        "request": {"speech": {"input": "", "clone": "clone.json"}}})
        self.assertEqual(r["type"], "invalid_request_error")
        self.assertIn("24000", r["error"])

    def test_base_no_ref(self):
        w = self.base_worker(); w.load(); self.fake.calls.clear()
        r = self.speech(w, input="Hello.")
        self.assertTrue(r["ok"])
        self.assertEqual(self.fake.calls[-1]["text"], "Hello.")
        self.assertNotIn("ref_audio", self.fake.calls[-1])


class TestProtocol(unittest.TestCase):
    """The real worker process over stdin/stdout, with a fake mlx_audio package on PYTHONPATH."""

    def test_protocol(self):
        with tempfile.TemporaryDirectory() as t:
            pkg = os.path.join(t, "mlx_audio", "tts")
            os.makedirs(pkg)
            open(os.path.join(t, "mlx_audio", "__init__.py"), "w").close()
            open(os.path.join(pkg, "__init__.py"), "w").close()
            with open(os.path.join(pkg, "utils.py"), "w") as f:
                f.write("import numpy as np\n"
                        "class R:\n    def __init__(self, a): self.audio = a\n"
                        "class M:\n    sample_rate = 24000\n"
                        "    def get_supported_speakers(self): return ['ryan']\n"
                        "    def generate(self, **kw):\n"
                        "        yield R(np.full(1200, 0.25, dtype=np.float32))\n"
                        "def load_model(weights): return M()\n")
            weights = os.path.join(t, "weights"); os.makedirs(weights)
            job = os.path.join(t, "job"); os.makedirs(job)
            tool = {"id": "qwen3-tts-1.7b", "kind": "speech", "weights": weights,
                    "options": {"verify": "none", "voices": ["Ryan"], "default_voice": "Ryan",
                                "instructions": "⟦{s}⟧ ", "streaming_interval": 0.32}}
            env = dict(os.environ, PYTHONPATH=t, LOCALROUTER_TOOL=json.dumps(tool))
            p = subprocess.Popen([sys.executable, os.path.join(HERE, "worker.py")], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
            def call(obj):
                p.stdin.write(json.dumps(obj) + "\n"); p.stdin.flush()
                return json.loads(p.stdout.readline())
            self.assertTrue(call({"op": "load"})["ok"])
            r = call({"op": "generate", "id": "g", "dir": job,
                      "request": {"speech": {"input": "⟦calm⟧ Hi.", "voice": "Ryan", "stream": True}}})
            self.assertTrue(r["ok"])
            self.assertEqual(r["files"], ["speech.wav"])
            with wave.open(os.path.join(job, "speech.wav"), "rb") as f:
                self.assertEqual(f.getnframes(), 1200)
            p.stdin.write(json.dumps({"op": "exit"}) + "\n"); p.stdin.flush()
            self.assertEqual(p.wait(timeout=30), 0)
            err = p.stderr.read()
            self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
