#!/usr/bin/env python3
"""Measures Drama 3 on macOS: miss/hit per voice (PCM parity), round-robin switches between cached voices, and an
optional sequential soak.

    python3 -I tools/speech/drama3/switch_macos.py CONFIG OUT [--tool fishaudio/drama-3] [--rounds 2] [--soak 0]

CONFIG is a LocalRouter config holding the tool (tools/speech/drama3/config.example-macos.json's shape), whose
`weights` is the ROOT setup-macos.sh filled. The worker starts the server as the daemon does; every request is
streamed straight from the server. For each configured voice the first request fills the voice's prefix cache and the
second repeats the same text: the two PCM bodies must be identical. The round-robin then switches between the cached
voices (a different text each round); with the prefix cache every switch is a hit. --soak N sends N sequential
requests cycling voices and texts and records errors and the server's footprint drift.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import drama3_worker_macos as mac  # noqa: E402
import qualify_macos as q  # noqa: E402


def p50(xs):
    return round(statistics.median(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--tool", default="fishaudio/drama-3")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--soak", type=int, default=0)
    a = ap.parse_args()
    tool = q.load_tool(a.config, a.tool)
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    runtime = os.path.join(os.path.dirname(out), "runtime-switch-" + str(os.getpid()))
    options = {**tool.get("options", {}), "verify": "size", "runtime_dir": runtime}
    w = mac.MacWorker({**tool, "options": options}, require_qualification=False)
    o = w.opts
    texts = [ln.strip() for ln in open(os.path.join(HERE, "compare-texts.txt"), encoding="utf-8")
             if ln.strip() and not ln.startswith("#")]
    voices = [v for v in dict.fromkeys(o.voices) if v != "default"]
    res = {"voices": {}, "switch": [], "parity": {}, "soak": None}
    try:
        w.load()
        port = o.port
        for v in voices:
            t = texts[0]
            first, total, pcm, finish, rate = q.stream(port, v, t)
            row = {"miss_first_audio_s": round(first or total, 3), "miss_total_s": round(total, 3),
                   "miss_audio_s": round(len(pcm) / 2 / 44100, 3), "finish": finish}
            first2, total2, pcm2, finish2, rate2 = q.stream(port, v, t)
            row.update({"hit_first_audio_s": round(first2 or total2, 3), "hit_total_s": round(total2, 3),
                        "hit_audio_s": round(len(pcm2) / 2 / 44100, 3), "finish": finish2})
            res["voices"][v] = row
            res["parity"][v] = {"same_pcm": pcm == pcm2, "sha256": hashlib.sha256(pcm).hexdigest()}
        for rnd in range(a.rounds):
            for v in voices:
                t = texts[1 + (rnd % (len(texts) - 1))]
                first, total, pcm, finish, rate = q.stream(port, v, t)
                res["switch"].append({"round": rnd + 1, "voice": v, "first_audio_s": round(first or total, 3),
                                      "total_s": round(total, 3), "audio_s": round(len(pcm) / 2 / 44100, 3),
                                      "finish": finish})
        if a.soak:
            fp0, _ = q.footprint(w.unit)
            rows, errors = [], []
            for i in range(a.soak):
                v = voices[i % len(voices)]
                t = texts[(i // len(voices)) % len(texts)]
                try:
                    first, total, pcm, finish, rate = q.stream(port, v, t)
                    rows.append({"i": i, "voice": v, "first_audio_s": round(first or total, 3),
                                 "total_s": round(total, 3), "finish": finish})
                except Exception as e:  # noqa: BLE001 - the soak records every failure
                    errors.append({"i": i, "voice": v, "error": str(e)})
            fp1, peak = q.footprint(w.unit)
            res["soak"] = {"n": a.soak, "ok": len(rows), "errors": errors,
                           "first_audio_p50_s": p50([r["first_audio_s"] for r in rows]),
                           "first_audio_max_s": max((r["first_audio_s"] for r in rows), default=None),
                           "footprint_before": fp0, "footprint_after": fp1, "footprint_peak": peak}
    finally:
        w.exit()
    sw = [x["first_audio_s"] for x in res["switch"]]
    res["summary"] = {
        "miss_first_audio_p50_s": p50([r["miss_first_audio_s"] for r in res["voices"].values()]),
        "hit_first_audio_p50_s": p50([r["hit_first_audio_s"] for r in res["voices"].values()]),
        "switch_first_audio_p50_s": p50(sw),
        "switch_first_audio_max_s": max(sw) if sw else None,
        "parity_all_same": all(x["same_pcm"] for x in res["parity"].values()),
        "soak_errors": len(res["soak"]["errors"]) if res["soak"] else None,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
