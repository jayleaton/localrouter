"""Runs corpus.json through the SubFrame KnowLine /v1/systemone server and records answers/latency/memory.
Writes the same record shape as ../bench.py so ../bench.py compare REF.json OUT.json works.
"""
import argparse
import json
import os
import platform
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)
import memory  # noqa: E402


def post(url, body, timeout=300):
    req = urllib.request.Request(f"{url}/v1/systemone", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def start(front_end, core, port, max_seq_len):
    cmd = [sys.executable, "-I", os.path.join(HERE, "serve_systemone.py"), front_end,
           "--core", core, "--port", str(port), "--served-model-name", "knowline-4b",
           "--max-seq-len", str(max_seq_len)]
    t = time.monotonic()
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=sys.stderr)
    while True:
        if p.poll() is not None:
            sys.exit(f"the server exited ({p.returncode}) before it was healthy")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                return p, time.monotonic() - t
        except OSError:
            time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--front-end", required=True)
    ap.add_argument("--core", default=os.path.join(HERE, "zig-out", "lib", "libknowline_core.dylib"))
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    a = ap.parse_args()
    cases = json.load(open(os.path.join(PARENT, "corpus.json")))["cases"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc, load_s = start(a.front_end, a.core, port, a.max_seq_len)
    url, model = f"http://127.0.0.1:{port}", "knowline-4b"
    loaded = memory.footprint(proc.pid)
    try:
        passes = []
        for _ in range(a.passes):
            out = {}
            for c in cases:
                t = time.monotonic()
                code, r = post(url, dict(c["request"], model=model))
                ms = (time.monotonic() - t) * 1000
                if code != 200:
                    sys.exit(f"{c['id']}: {code} {r}")
                out[c["id"]] = {"ms": ms, "answers": r["answers"], "input_tokens": r["usage"]["input_tokens"]}
            passes.append(out)
        mem = {"loaded_footprint": loaded, "serving_footprint": memory.footprint(proc.pid),
               "peak_footprint": memory.peak(proc.pid)}
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(10)
    last = passes[-1]
    stable = all(p[k]["answers"] == last[k]["answers"] for p in passes for k in last)
    rec = {"weights": a.front_end, "host": platform.machine() + " " + platform.mac_ver()[0],
           "load_s": load_s, **mem, "deterministic": stable,
           "ms_by_pass": [{k: v["ms"] for k, v in p.items()} for p in passes],
           "cases": {k: {"answers": v["answers"], "input_tokens": v["input_tokens"]} for k, v in last.items()}}
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    warm = sorted(rec["ms_by_pass"][-1].values())
    first = rec["ms_by_pass"][0][cases[0]["id"]]
    print(f"{a.out}: {len(cases)} cases, load {load_s and round(load_s, 1)} s, first request {first:.0f} ms, deterministic {stable}, warm request "
          f"median {statistics.median(warm):.0f} ms p90 {warm[int(0.9 * (len(warm) - 1))]:.0f} ms max {warm[-1]:.0f} ms, "
          f"loaded {mem['loaded_footprint'] / 2**30:.2f} GiB peak {mem['peak_footprint'] / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
