#!/usr/bin/env python3
"""bench_macos.py's record and doc steps without a GPU: the booking rule, the results file from a recorded run, and
the CHAT.md block it renders (only between the markers, idempotent). The run is a fixture written here.
    python3 -I tools/chat/qwen4-35b/test_bench_macos.py"""

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_macos as bm  # noqa: E402

GIB = 1 << 30


def run_fixture(**over):
    run = {
        "error": None, "left_running": [], "started_at": "2026-12-05T01:30:00+0800", "idle_ttl_s": 30,
        "host": {"chip": "Apple M5 Ultra", "memory_gib": 96, "macos": "27.2"},
        "engine": {"description": "a TensorFold build with Qwen4 EXL3 Metal support", "version": "tensorfold-native 1.0.0",
                   "commit": "96277aaa44" + "0" * 30, "dirty": False, "binary_sha256": "ab" * 32},
        "configured": {"resident_bytes": 24 * GIB, "server": ["serve", "{weights}", "--context", "32768"]},
        "load_s": 13.2, "footprint_loaded": 20 * GIB, "wired_delta_loaded": 20 * GIB, "rss_loaded": 35 * GIB,
        "peak": {"footprint": int(21.3 * GIB), "wired_delta": int(21.9 * GIB), "rss": 37 * GIB},
        "features": {"checks": 188, "failed": [], "baseline": True},
        "speed": {"code_512": {"decode_tok_s": 14.1},
                  "doc_2.5k": {"prompt_tokens": 2600, "ttft_s": 2.1, "prefill_tok_s": 1238.1, "decode_tok_s": 13.5},
                  "next_turn_2.5k": {"prompt_tokens": 2900, "cached_tokens": 2870, "ttft_s": 0.2},
                  "doc_8k": {"prompt_tokens": 8400, "ttft_s": 7.0, "prefill_tok_s": 1200.0, "decode_tok_s": 13.0}},
        "idle_unload": {"state": "unloaded", "after_s": 31.0, "server_left": None, "resident_bytes": 0},
        "stop": {"exit": 0, "stop_s": 0.4, "killed": False},
    }
    run.update(over)
    return run


class Bench(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.saved = (bm.RESULTS, bm.DOC)
        bm.RESULTS, bm.DOC = os.path.join(d, "results.json"), os.path.join(d, "CHAT.md")
        with open(bm.DOC, "w") as f:
            f.write(f"# Chat\n\nbefore\n\n{bm.BEGIN}\nold\n{bm.END}\n\nafter\n")
        self.run_dir = os.path.join(d, "run")
        os.makedirs(self.run_dir)

    def tearDown(self):
        bm.RESULTS, bm.DOC = self.saved
        self.tmp.cleanup()

    def record(self, run):
        with open(os.path.join(self.run_dir, "bench.json"), "w") as f:
            json.dump(run, f)
        bm.record_run(self.run_dir)
        with open(bm.RESULTS) as f:
            return json.load(f)

    def test_booking_rounds_up_peak_plus_margin(self):
        self.assertEqual(bm.booking(20 * GIB), int(21.5 * GIB))
        self.assertEqual(bm.booking(20 * GIB + 1), int(21.75 * GIB))

    def test_record_books_the_larger_peak(self):
        r = self.record(run_fixture())
        self.assertEqual(r["booking"]["measured_peak_bytes"], int(21.9 * GIB))
        self.assertEqual(r["booking"]["suggested_resident_bytes"], bm.booking(int(21.9 * GIB)))
        self.assertEqual(r["engine"]["commit"][:10], "96277aaa44")
        self.assertEqual(r["features"], "188 of 188")

    def test_doc_block_only_between_markers_and_idempotent(self):
        self.record(run_fixture())
        with open(bm.DOC) as f:
            text = f.read()
        self.assertTrue(text.startswith("# Chat\n\nbefore\n\n" + bm.BEGIN + "\n"))
        self.assertTrue(text.endswith(bm.END + "\n\nafter\n"))
        self.assertNotIn("\nold\n", text)
        for want in ("`96277aaa44`", "13.5 tok/s", "2,870 of 2,900", "188 of 188", "`unloaded` 31.0 s"):
            self.assertIn(want, text)
        bm.update_doc()
        with open(bm.DOC) as f:
            self.assertEqual(f.read(), text)

    def test_record_writes_no_host_paths(self):
        r = self.record(run_fixture(configured={"resident_bytes": 24 * GIB, "server": [
            "serve", "{weights}", "--context", "32768", "--drafter", "/Users/USER/models/Drafter-DFlash2"]}))
        self.assertIn("DIR/Drafter-DFlash2", r["server_flags"])
        with open(bm.RESULTS) as f, open(bm.DOC) as g:
            self.assertNotIn("/Users/", f.read() + g.read())

    def test_record_keeps_parallel_and_renders_it(self):
        self.record(run_fixture())
        with open(bm.RESULTS) as f:
            r = json.load(f)
        r["parallel"] = {"4": {"engine_commit": "232f6161b6" + "0" * 30, "footprint_loaded_gib": 17.76,
                               "footprint_peak_gib": 25.56, "wired_delta_peak_gib": 25.23, "single_decode_tok_s": 96.5,
                               "aggregate_tok_s": 225.3, "per_stream_decode_tok_s": 57.8}}
        with open(bm.RESULTS, "w") as f:
            json.dump(r, f)
        r = self.record(run_fixture())
        self.assertIn("4", r["parallel"])
        with open(bm.DOC) as f:
            self.assertIn("4 at once 225.3 tok/s in all", f.read())

    def test_failed_run_is_not_recorded(self):
        for bad in ({"error": "Fail: x"}, {"left_running": ["server pid 1"]},
                    {"features": {"checks": 188, "failed": ["P1 whole1 = whole2 content"], "baseline": True}}):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.record(run_fixture(**bad))
        self.assertFalse(os.path.exists(bm.RESULTS))

    def test_doc_without_markers_is_refused(self):
        self.record(run_fixture())
        with open(bm.DOC, "w") as f:
            f.write("# Chat\n")
        with self.assertRaises(SystemExit):
            bm.update_doc()


if __name__ == "__main__":
    unittest.main()
