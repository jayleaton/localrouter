#!/usr/bin/env python3
"""Qwen4-35B-A3B (EXL3, SubFrame Metal Zig core) on macOS: measures the qwen4-35b-a3b chat tool through LocalRouter, records
the numbers with the engine and core commits/sha256s and renders them into docs/dev/CHAT.md. Standard library only.

    python3 -I bench_macos.py daemon --bin LOCALROUTER --config CONFIG --out OUT [--port 8191] [--idle-ttl-s 30]
                                     [--long] [--write-baseline] [--record]
    python3 -I bench_macos.py record --run OUT
    python3 -I bench_macos.py doc

daemon  starts `LOCALROUTER serve` with this tool alone (its own config and data under OUT, pairing required, PORT on
        127.0.0.1) and makes a device token with that binary's `pair token`. Then, with the token: a request without
        it must be refused (401); /v1/models lists the tool as chat, unloaded; MCP `load_model` loads it (timed) and
        MCP `chat` answers; prompts.json whole twice and streamed once, checked against each prompt's expectations,
        whole = whole, stream = whole and whole = baseline-macos.json; speed, streamed, reasoning off, every prompt
        cold (a unique first line): code at 512 tokens, document summaries at ~2.5k and ~8k prompt tokens (--long: also
        ~28k), a cached next turn of the ~2.5k conversation, a 2560x1440 picture and the voice loop's request; idle
        unload: the tool's idle_ttl_s is set to IDLE_TTL_S in this daemon's config, and after the last request the
        tool must go to `unloaded` with its server gone. Last, SIGTERM to the daemon: no server may be left.
        Memory, every 0.5 s while the model is loaded: the server's phys_footprint (and rusage lifetime
        maximum), its RSS, which counts the n-gram table's memory-mapped file pages it touched, and the host's
        wired memory over its value before the load. Wrap the run in the host's GPU lock; it touches nothing
        outside OUT and the server it starts.
        --write-baseline saves this run's whole replies as baseline-macos.json (the engine commit in it) before the
        baseline check. --record also runs `record --run OUT` when every check passed.
record  results-macos.json from a finished daemon run (the engine binary's sha256 and git commit, the host, memory,
        speed, the booking that peak suggests against config.macos.example.json's resident_bytes), then `doc`.
doc     renders results-macos.json into docs/dev/CHAT.md between its qwen4-35b-a3b bench markers.
parallel --config CONFIG --out OUT --n N
        the cost of the server's --parallel N, which LocalRouter itself does not use (a lane runs one job at a time):
        the tool's server argv started directly with --parallel N on a free loopback port, then N cold code prompts
        (512 tokens) at once and one alone. Records the footprint and wired peaks and the single and aggregate decode
        in results-macos.json under "parallel", then `doc`. Wrap it in the host's GPU lock.

Speed: decode tok/s is (completion tokens - 1) / (wall - TTFT) of a stream; prompt sizes are the server's prompt_tokens
(the documents are sized at 4 characters a token, the real count is 10 to 25% more or less).
"""

import argparse
import base64
import ctypes
import glob
import hashlib
import http.client
import json
import math
import os
import platform
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # tools/chat, for qualify_lib (-I leaves the script's directory off sys.path)
import qualify_lib as ql  # noqa: E402
from qualify_lib import FIELDS, Fail, chat, expectation, read_json, run_prompts, tail, write_json  # noqa: E402

REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
TOOL = "qwen4-35b-a3b"
PROMPTS = os.path.join(HERE, "prompts.json")
PINS = os.path.join(HERE, "pins-macos.json")
BASELINE = os.path.join(HERE, "baseline-macos.json")
RESULTS = os.path.join(HERE, "results-macos.json")
EXAMPLE = os.path.join(HERE, "config.macos.example.json")  # its resident_bytes is the booking the results are held to
DOC = os.path.join(REPO, "docs", "dev", "CHAT.md")
BEGIN, END = "<!-- qwen4-35b-a3b bench: begin (bench_macos.py doc writes this block) -->", "<!-- qwen4-35b-a3b bench: end -->"
GIB = 1 << 30
CHARS_PER_TOKEN = 4
MARGIN = int(1.5 * GIB)  # booked above the measured peak
STEP = GIB // 4          # the booking is rounded up to this

# ── memory (macOS) ───────────────────────────────────────────────────────────────────────────────────────────────────

RUSAGE_INFO_V4, RI_PHYS_FOOTPRINT, RI_LIFETIME_MAX_PHYS_FOOTPRINT = 4, 7, 28


def footprint(pid):
    """(phys_footprint, lifetime max phys_footprint) in bytes: Metal buffers count, clean file-backed pages do not."""
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    raw = (ctypes.c_uint8 * (16 + 8 * 64))()
    if lib.proc_pid_rusage(int(pid), RUSAGE_INFO_V4, ctypes.byref(raw)) != 0:
        return None, None
    vals = (ctypes.c_uint64 * 64).from_buffer(raw, 16)
    return int(vals[RI_PHYS_FOOTPRINT]), int(vals[RI_LIFETIME_MAX_PHYS_FOOTPRINT])


def rss(pid):
    r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(r.stdout.strip()) * 1024 if r.stdout.strip().isdigit() else None


def wired():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    for line in out.splitlines():
        if line.startswith("Pages wired down:"):
            return int(line.split(":")[1].strip().rstrip(".")) * page
    return None


class Sampler(threading.Thread):
    """Every 0.5 s: the server's footprint and RSS, and the host's wired memory over `wired0`."""

    def __init__(self, pid, path, wired0):
        super().__init__(daemon=True)
        self.pid, self.path, self.wired0, self.stop = pid, path, wired0, threading.Event()
        self.peak = {"footprint": 0, "rss": 0, "wired_delta": 0}

    def run(self):
        with open(self.path, "a") as f:
            while not self.stop.is_set():
                cur, _ = footprint(self.pid)
                r, w = rss(self.pid), wired()
                wd = w - self.wired0 if w is not None and self.wired0 is not None else None
                for k, v in (("footprint", cur), ("rss", r), ("wired_delta", wd)):
                    if v is not None:
                        self.peak[k] = max(self.peak[k], v)
                f.write(f"{time.time():.3f} {cur} {r} {wd}\n")
                f.flush()
                self.stop.wait(0.5)


def descendants(pid):
    """Every process below pid (ps, one pass)."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    kids = {}
    cmd = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            kids.setdefault(int(parts[1]), []).append(int(parts[0]))
            cmd[int(parts[0])] = parts[2] if len(parts) > 2 else ""
    found, todo = [], [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            found.append((k, cmd[k]))
            todo.append(k)
    return found


def server_pid(daemon_pid, binary):
    return next((p for p, c in descendants(daemon_pid) if c.startswith(binary + " serve")), None)


# ── HTTP with the device token ──────────────────────────────────────────────────────────────────────────────────────

def request(port, method, path, body=None, timeout=60, auth=True):
    headers = dict(ql.HEADERS) if auth else {}
    if body is not None:
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json, text/event-stream"
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=headers)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def mcp_call(port, name, arguments, timeout):
    """One MCP tools/call over POST /mcp: its status, text and how long it took."""
    t0 = time.monotonic()
    status, data = request(port, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                                  "params": {"name": name, "arguments": arguments}}, timeout)
    rec = {"status": status, "wall_s": round(time.monotonic() - t0, 3)}
    try:
        text = data.decode()
        if text.lstrip().startswith(("event:", "data:")):
            text = next(ln[5:].strip() for ln in text.splitlines() if ln.startswith("data:"))
        result = json.loads(text).get("result") or {}
    except (ValueError, StopIteration) as e:
        rec["error"] = f"{type(e).__name__}: {data[:512]!r}"
        return rec
    rec["is_error"] = bool(result.get("isError"))
    rec["text"] = "".join(c.get("text", "") for c in result.get("content") or [])[:2000]
    return rec


def tool_entry(port):
    status, data = request(port, "GET", "/v1/tools")
    if status != 200:
        raise Fail(f"GET /v1/tools: {status} {data[:300]!r}")
    return next((e for e in json.loads(data).get("data") or [] if e.get("id") == TOOL), {})


# ── the suite ────────────────────────────────────────────────────────────────────────────────────────────────────────

def document(n_tokens, salt):
    """Real prose (this repository's docs) of about n_tokens, after a unique first line so no prompt cache applies."""
    files = [os.path.join(REPO, "README.md")] + sorted(glob.glob(os.path.join(REPO, "docs", "**", "*.md"), recursive=True))
    parts, want = [f"Document {salt}.\n"], n_tokens * CHARS_PER_TOKEN
    size = len(parts[0])
    while size < want:
        for path in files:
            with open(path, errors="replace") as f:
                parts.append(f.read()[: want - size])
            size += len(parts[-1])
            if size >= want:
                break
    return "".join(parts)


NO_THINK = {"temperature": 0, "seed": 7, "chat_template_kwargs": {"enable_thinking": False},
            "stream_options": {"include_usage": True}}
CODE = ("Write a complete, well commented Python module implementing a thread-safe LRU cache with a TTL per entry, "
        "a decorator that memoizes a function with it, and unittest tests covering eviction, expiry and concurrency.")
SUMMARY = "Summarize the document above as a detailed bulleted list, one bullet per section, in plain English."
def png(w, h):
    """A w x h RGB PNG (gradients, standard library only): the bench's picture, the same bytes every run."""
    raw = b"".join(b"\0" + bytes(v for x in range(w) for v in (x * 255 // w, y * 255 // h, 128))
                   for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


SPEED_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens", "finish_reason", "ttft_s", "wall_s",
              "decode_tok_s", "prefill_tok_s")


def speed_case(port, label, messages, max_tokens, out_dir, timeout, extra=None):
    body = dict(extra if extra is not None else NO_THINK, model=TOOL, messages=messages, max_tokens=max_tokens,
                stream=True)
    rec = chat(port, body, timeout, os.path.join(out_dir, f"{label}.sse"))
    ttft, n = rec.get("ttft_s"), rec.get("completion_tokens")
    if ttft and n and rec["wall_s"] > ttft:
        rec["decode_tok_s"] = round((n - 1) / (rec["wall_s"] - ttft), 1)
    if ttft and rec.get("prompt_tokens"):
        rec["prefill_tok_s"] = round((rec["prompt_tokens"] - (rec.get("cached_tokens") or 0)) / ttft, 1)
    short = {k: rec.get(k) for k in ("status", "error") + SPEED_KEYS}
    short["content"], short["reasoning_content"] = rec.get("content"), rec.get("reasoning_content")
    print(f"{label}: {json.dumps(short)}", flush=True)
    if rec.get("error"):
        raise Fail(f"{label}: {rec['error']}")
    return short


def speed(port, out_dir, timeout, salt, long, image_optional=False, subframe=False):
    os.makedirs(out_dir, exist_ok=True)
    res = {"code_512": speed_case(port, "code_512", [{"role": "user", "content": f"[{salt}] {CODE}"}], 512, out_dir,
                                  timeout)}
    for k in (2.5, 8) + ((28,) if long else ()):
        tag = f"{k:g}k"
        msgs = [{"role": "user", "content": f"{document(int(k * 1000), f'{salt}-{tag}')}\n\n{SUMMARY}"}]
        res[f"doc_{tag}"] = speed_case(port, f"doc_{tag}", msgs, 256, out_dir, timeout)
        if k == 2.5:  # the same conversation's next turn: all but the new question from the prompt cache
            with open(os.path.join(out_dir, f"doc_{tag}.sse"), "rb") as f:
                reply = "".join((json.loads(line[6:])["choices"] or [{}])[0].get("delta", {}).get("content") or ""
                                for line in f if line.startswith(b"data: {"))
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Which section of the document is the longest? Answer in one sentence."}]
            res[f"next_turn_{tag}"] = speed_case(port, f"next_turn_{tag}", msgs, 64, out_dir, timeout)
            # The same turn again under a new cache_salt (the server keys its prompt cache by it): nothing is cached,
            # and the greedy reply must be the cached turn's, token for token. The SubFrame shell's prefix cache is not
            # keyed by cache_salt, so this uncached cross-check is skipped for it.
            if not subframe:
                res[f"next_turn_uncached_{tag}"] = u = speed_case(port, f"next_turn_uncached_{tag}", msgs, 64, out_dir,
                                                                  timeout, dict(NO_THINK, cache_salt=f"{salt}-uncached"))
                c = res[f"next_turn_{tag}"]
                if (c["content"], c["completion_tokens"]) != (u["content"], u["completion_tokens"]):
                    raise Fail(f"the cached next turn differs from the uncached one: {c['content']!r} vs {u['content']!r}")
                if u.get("cached_tokens"):
                    raise Fail(f"the salted turn still had {u['cached_tokens']} cached tokens")
    # A 2560x1440 picture (--vision): the tower's time is in the TTFT and its memory in the peak the booking takes.
    # The SubFrame shell's HTTP image ingress is not wired in v1.0-candidate: the core's vision hooks exist, but the
    # request fails closed with 400, which is recorded rather than treated as a bench failure when image_optional.
    img = "data:image/png;base64," + base64.b64encode(png(2560, 1440)).decode()
    try:
        res["image_2560"] = speed_case(port, "image_2560", [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img}},
            {"type": "text", "text": f"[{salt}] Describe this picture in one sentence."}]}], 64, out_dir, timeout)
    except Fail as e:
        if not image_optional:
            raise
        res["image_2560"] = {"status": 400, "error": str(e), "refused": True}
        print(f"image_2560: refused ({e})", flush=True)
    # The Mac voice loop's request to the default chat model (deploy/mac/config.json.in voice.chat_extra and
    # temperature): thinking off; no reasoning may come back, and the first token must come promptly.
    v = speed_case(port, "voice", [{"role": "user", "content": f"[{salt}] Hi! What's a good name for a grey cat?"}],
                   200, out_dir, timeout, {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none",
                                           "top_p": 0.8, "temperature": 0.7, "stream_options": {"include_usage": True}})
    v["think_leak"] = bool(v.get("reasoning_content")) or "<think>" in (v.get("content") or "") or \
        "</think>" in (v.get("content") or "")
    res["voice"] = v
    if v["think_leak"] or not v.get("content"):
        raise Fail(f"voice request: reasoning came back or no content: {v}")
    return res


def features(port, out_dir, timeout, write_baseline, engine, subframe=False):
    runs = {}
    run_prompts(port, TOOL, PROMPTS, ("whole1", "whole2", "stream"), timeout, out_dir, runs)
    prompts = read_json(PROMPTS)["prompts"]
    skipped = []
    if subframe:
        skipped = [
            "P6 response_format json_schema (the SubFrame shell returns 400)",
            "P4 tool_choice required / tool_calls (the SubFrame shell returns text, no tool_calls)",
            "streamed completion_tokens (the SubFrame shell does not emit usage on stream)",
        ]
    if write_baseline:
        base_prompts = {p["id"]: {f: runs[p["id"]]["whole1"].get(f) for f in FIELDS}
                        for p in prompts if not (subframe and p["id"] == "P6")}
        write_json(BASELINE, {
            "notes": ["The Mac reference baseline (CONTRIBUTING.md, engine correctness): this Mac's greedy replies to "
                      "prompts.json (temperature 0, seed 7) on the engine below, through LocalRouter. Written by "
                      "bench_macos.py daemon --write-baseline; every later run is compared against it. A new engine "
                      "commit that changes a reply needs a deliberate new baseline."],
            "engine": {k: engine.get(k) for k in ("description", "commit", "binary_sha256", "core", "core_sha256")
                       if engine.get(k) is not None},
            "checkpoint": {k: read_json(PINS)["checkpoint"][k] for k in ("repo", "revision")},
            "device": engine.get("chip"), "backend": "metal",
            "prompts": base_prompts})
        print(f"features: wrote {BASELINE}", flush=True)
    baseline = read_json(BASELINE).get("prompts") if os.path.exists(BASELINE) else None
    checks = []
    for p in prompts:
        if subframe and p["id"] == "P6":
            continue
        r = runs[p["id"]]
        for label, rec in r.items():
            checks.append({"check": f"{p['id']} {label} ok", "pass": not rec.get("error"), "detail": rec.get("error")})
            for kind, want in (p.get("expect") or {}).items():
                if subframe and kind in ("tool_call", "json_arguments"):
                    continue
                if subframe and kind == "max_completion_tokens" and rec.get("completion_tokens") is None:
                    continue
                checks.append({"check": f"{p['id']} {label} {kind}", "pass": expectation(kind, want, rec)})
        for f in FIELDS:
            checks.append({"check": f"{p['id']} whole1 = whole2 {f}", "pass": r["whole1"].get(f) == r["whole2"].get(f)})
            if subframe and f == "completion_tokens" and r["stream"].get("completion_tokens") is None:
                continue
            checks.append({"check": f"{p['id']} stream = whole {f}", "pass": r["stream"].get(f) == r["whole1"].get(f)})
        checks.append({"check": f"{p['id']} stream [DONE]", "pass": bool(r["stream"].get("done"))})
        want = (baseline or {}).get(p["id"])
        if want is not None:
            for f in FIELDS:
                checks.append({"check": f"{p['id']} whole1 = Mac baseline {f}", "pass": r["whole1"].get(f) == want[f]})
    failed = [c for c in checks if not c["pass"]]
    print(f"features: {len(checks) - len(failed)}/{len(checks)} checks pass"
          f"{'' if baseline else ' (no baseline-macos.json yet)'}", flush=True)
    for c in failed:
        print(f"  FAIL {c['check']} {c.get('detail') or ''}", flush=True)
    return {"runs": runs, "checks": len(checks), "baseline": bool(baseline), "failed": [c["check"] for c in failed],
            "skipped": skipped}


def engine_info(binary, server=None):
    """What the server binary is: its sha256, --version and, when it sits in a git checkout, the commit.
    When the server argv names a --core shared library, record that core's basename and sha256 too."""
    info = {"description": read_json(PINS)["engine"]["description"], "binary_sha256": ql.sha256_file(binary)}
    r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60)
    info["version"] = (r.stdout or r.stderr).strip()
    top = subprocess.run(["git", "-C", os.path.dirname(binary), "rev-parse", "HEAD"], capture_output=True, text=True)
    if top.returncode == 0:
        info["commit"] = top.stdout.strip()
        dirty = subprocess.run(["git", "-C", os.path.dirname(binary), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        info["dirty"] = bool(dirty)
    caps = subprocess.run([binary, "capabilities", "--json"], capture_output=True, text=True, timeout=60)
    try:
        info["chip"] = json.loads(caps.stdout).get("chip")
    except ValueError:
        pass
    if server:
        for i, a in enumerate(server):
            if a == "--core" and i + 1 < len(server) and os.path.isfile(server[i + 1]):
                info["core"] = os.path.basename(server[i + 1])
                info["core_sha256"] = ql.sha256_file(server[i + 1])
    return info


def host_info():
    mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return {"chip": chip, "memory_gib": round(mem / GIB), "macos": platform.mac_ver()[0]}


def daemon(args):
    cfg = read_json(args.config)
    tool = next((t for t in cfg.get("tools") or [] if t.get("id") == TOOL), None)
    if tool is None:
        raise SystemExit(f"bench_macos.py: {args.config} has no tool {TOOL}")
    binary = tool["options"]["server"][0]
    subframe = "--core" in tool["options"]["server"]
    data = os.path.join(args.out, "data")
    os.makedirs(data)
    t = dict(tool, idle_ttl_s=args.idle_ttl_s, keep_loaded=False)
    t.pop("residency", None)
    t.pop("qualification", None)
    dcfg = {"host": "127.0.0.1", "port": args.port, "data_dir": data, "reserve_bytes": 3 * GIB,
            "pairing": {"required": True}, "defaults": {"chat_completion": TOOL}, "tools": [t]}
    cpath = os.path.join(args.out, "daemon-config.json")
    write_json(cpath, dcfg)
    res = {"mode": "daemon", "tool": TOOL, "error": None, "idle_ttl_s": args.idle_ttl_s, "configured": {
        "resident_bytes": tool.get("resident_bytes"), "server": tool["options"]["server"][1:]},
        "engine": engine_info(binary, tool["options"]["server"][1:]), "host": host_info(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    tok = subprocess.run([args.bin, "pair", "token", "bench", "--scopes", "inference,read,manage", "--config", cpath,
                          "--data", data], capture_output=True, text=True)
    if tok.returncode != 0 or not tok.stdout.strip():
        raise SystemExit(f"bench_macos.py: pair token failed: {tok.stderr.strip()}")
    ql.HEADERS["Authorization"] = "Bearer " + tok.stdout.strip().splitlines()[0]
    argv = [args.bin, "serve", "--config", cpath, "--host", "127.0.0.1", "--port", str(args.port), "--data", data]
    res["argv"] = argv
    timeout = int(t.get("load_timeout_s") or 900) + int(t.get("generate_timeout_s") or 600)
    p = sampler = pid = None
    try:
        with open(os.path.join(args.out, "daemon.log"), "wb") as errf:
            p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errf)
        line = p.stdout.readline().decode(errors="replace").strip()
        if not line.startswith("localrouter listening on http://"):
            raise Fail(f"unexpected first stdout line {line!r}; daemon.log:\n{tail(os.path.join(args.out, 'daemon.log'))}")
        port = args.port
        status, _ = request(port, "GET", "/v1/models", auth=False)
        res["unpaired_status"] = status
        if status != 401:
            raise Fail(f"/v1/models without the token answered {status}, not 401: pairing is not enforced")
        status, body = request(port, "GET", "/v1/models")
        entry = next((m for m in json.loads(body).get("data") or [] if m.get("id") == TOOL), None)
        res["models_entry"] = entry
        if not (entry and entry.get("kind") == "chat" and "chat_completion" in (entry.get("capabilities") or [])):
            raise Fail(f"/v1/models does not list {TOOL} as chat: {body[:500]!r}")
        res["state_before"] = tool_entry(port).get("state")
        if res["state_before"] != "unloaded":
            raise Fail(f"{TOOL} is {res['state_before']} before any request, not unloaded")
        w0 = wired()
        res["wired_before"] = w0
        t0 = time.monotonic()
        res["mcp_load_model"] = mcp_call(port, "load_model", {"model": TOOL}, timeout)
        if res["mcp_load_model"].get("error") or res["mcp_load_model"].get("is_error"):
            raise Fail(f"load_model failed: {res['mcp_load_model']}")
        # load_model may answer while the model loads: the load ends when the tool is ready (its server's /health)
        while (state := tool_entry(port).get("state")) not in ql.LOADED:
            if state in ("error", "failed", "unloaded") or time.monotonic() - t0 > int(t.get("load_timeout_s") or 900):
                raise Fail(f"{TOOL} is {state} after load_model: {res['mcp_load_model']}")
            time.sleep(0.25)
        res["load_s"] = round(time.monotonic() - t0, 2)
        pid = server_pid(p.pid, binary)
        if pid is None:
            raise Fail(f"no server after load_model: {res['mcp_load_model']}")
        res["server_pid"] = pid
        res["footprint_loaded"], _ = footprint(pid)
        res["rss_loaded"], res["wired_delta_loaded"] = rss(pid), wired() - w0
        sampler = Sampler(pid, os.path.join(args.out, "memory.log"), w0)
        sampler.start()
        print(f"loaded in {res['load_s']} s: footprint {res['footprint_loaded'] / GIB:.2f} GiB", flush=True)
        res["mcp_chat"] = mcp_call(port, "chat", {"prompt": "Three facts about Canberra.", "reasoning": False,
                                                  "max_tokens": 200}, timeout)
        if res["mcp_chat"].get("error") or res["mcp_chat"].get("is_error") or "Canberra" not in res["mcp_chat"]["text"]:
            raise Fail(f"MCP chat failed: {res['mcp_chat']}")
        res["features"] = features(port, os.path.join(args.out, "features"), timeout, args.write_baseline, res["engine"],
                                   subframe=subframe)
        res["speed"] = speed(port, os.path.join(args.out, "speed"), timeout, str(time.time_ns()), args.long,
                             image_optional=subframe, subframe=subframe)
        _, res["footprint_lifetime_max"] = footprint(pid)
        sampler.stop.set()
        sampler.join()
        res["peak"] = dict(sampler.peak, footprint=max(sampler.peak["footprint"], res["footprint_lifetime_max"] or 0))
        sampler = None
        # Idle unload: nothing more is sent; the daemon must unload the tool idle_ttl_s after the last job.
        t_last = time.monotonic()
        deadline = t_last + args.idle_ttl_s + 90
        state = None
        while time.monotonic() < deadline:
            state = tool_entry(port).get("state")
            if state == "unloaded":
                break
            time.sleep(1)
        gone_s = round(time.monotonic() - t_last, 1)
        time.sleep(1)
        alive = server_pid(p.pid, binary)
        res["idle_unload"] = {"state": state, "after_s": gone_s, "server_left": alive,
                              "resident_bytes": tool_entry(port).get("resident_bytes")}
        print(f"idle unload: {json.dumps(res['idle_unload'])}", flush=True)
        if state != "unloaded" or alive:
            raise Fail(f"the tool did not unload when idle: {res['idle_unload']}")
    except SystemExit:
        res["error"] = "terminated (SIGTERM)"
        raise
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        if sampler is not None:
            sampler.stop.set()
            sampler.join()
            res["peak"] = sampler.peak
        if p is not None:
            res["stop"] = ql.stop_process(p, ql.STOP_GRACE_S)
        time.sleep(2)
        res["left_running"] = [c for _, c in descendants(p.pid)] if p is not None and p.poll() is None else []
        if pid is not None and footprint(pid)[0] is not None:
            res["left_running"].append(f"server pid {pid}")
        write_json(os.path.join(args.out, "bench.json"), res)
    ok = not res["error"] and not res.get("features", {}).get("failed") and not res["left_running"]
    print(json.dumps({"error": res["error"], "features_failed": res.get("features", {}).get("failed"),
                      "left_running": res["left_running"]}), flush=True)
    if ok and args.record:
        record_run(args.out)
    return 0 if ok else 1


# ── results and the doc ──────────────────────────────────────────────────────────────────────────────────────────────

def booking(peak_bytes):
    return int(math.ceil((peak_bytes + MARGIN) / STEP) * STEP)


def record_run(out):
    run = read_json(os.path.join(out, "bench.json"))
    if run.get("error") or run.get("features", {}).get("failed") or run.get("left_running"):
        raise SystemExit(f"bench_macos.py: {out} did not pass: nothing recorded")
    peak = run["peak"]
    peak_bytes = max(peak["footprint"], peak["wired_delta"])
    g = lambda b: round(b / GIB, 2) if b is not None else None  # noqa: E731
    res = {
        "notes": ["Written by tools/chat/qwen4-35b/bench_macos.py record from a daemon run (bench.json); "
                  "`bench_macos.py doc` renders it into docs/dev/CHAT.md."],
        "measured_at": run["started_at"], "host": run["host"],
        "engine": {k: run["engine"].get(k) for k in ("description", "version", "commit", "dirty", "binary_sha256",
                                                     "core", "core_sha256") if run["engine"].get(k) is not None},
        "checkpoint": {k: read_json(PINS)["checkpoint"][k] for k in ("repo", "revision")},
        # an absolute path (the drafter's) as DIR/<its name>: no host paths in the committed results
        "server_flags": [f"DIR/{os.path.basename(a)}" if a.startswith("/") else a for a in run["configured"]["server"][2:]],
        "through": "LocalRouter (localrouter serve, pairing required, this tool alone)",
        "load_s": run["load_s"],
        "memory_gib": {"footprint_loaded": g(run["footprint_loaded"]), "footprint_peak": g(peak["footprint"]),
                       "wired_delta_loaded": g(run["wired_delta_loaded"]), "wired_delta_peak": g(peak["wired_delta"]),
                       "rss_loaded": g(run["rss_loaded"]), "rss_peak": g(peak["rss"])},
        "booking": {"measured_peak_bytes": peak_bytes, "margin_bytes": MARGIN, "suggested_resident_bytes":
                    booking(peak_bytes), "configured_resident_bytes": read_json(EXAMPLE)["tools"][0]["resident_bytes"]},
        "features": f"{run['features']['checks']} of {run['features']['checks']}",
        "baseline": run["features"]["baseline"],
        "skipped": run["features"].get("skipped") or [],
        "speed": run["speed"],
        "idle_unload": dict(run["idle_unload"], idle_ttl_s=run["idle_ttl_s"]),
        "stop": run.get("stop"),
    }
    if os.path.exists(RESULTS) and read_json(RESULTS).get("parallel"):
        res["parallel"] = read_json(RESULTS)["parallel"]  # measured separately (`parallel`); kept until re-measured
    write_json(RESULTS, res)
    print(f"record: wrote {RESULTS}", flush=True)
    b = res["booking"]
    if (b["configured_resident_bytes"] or 0) < b["measured_peak_bytes"]:
        print(f"record: WARNING: the configured resident_bytes {b['configured_resident_bytes']} is under the measured "
              f"peak {peak_bytes}: book {b['suggested_resident_bytes']}", flush=True)
    update_doc()


def render(r):
    s, m, b = r["speed"], r["memory_gib"], r["booking"]
    commit = (r["engine"].get("commit") or "unknown")[:10] + (" (dirty)" if r["engine"].get("dirty") else "")
    core = (f", core `{r['engine'].get('core')}` sha256 `{r['engine']['core_sha256'][:12]}…`"
            if r["engine"].get("core_sha256") else "")
    row = lambda k: s.get(k) or {}  # noqa: E731
    lines = [
        f"Measured {r['measured_at'][:10]} on {r['host']['chip']} ({r['host']['memory_gib']} GiB, macOS "
        f"{r['host']['macos']}), engine commit `{commit}` (`{r['engine']['version']}`, binary sha256 "
        f"`{r['engine']['binary_sha256'][:12]}…`{core}), {r['checkpoint']['repo']} @ `{r['checkpoint']['revision'][:12]}`, "
        f"through {r['through']}; flags `{' '.join(r['server_flags'])}`. Greedy, reasoning off, every speed prompt cold.",
        "",
        "| | |",
        "| --- | --- |",
        f"| Load (MCP `load_model`, warm page cache) | {r['load_s']:.1f} s |",
        f"| `phys_footprint` loaded / peak | {m['footprint_loaded']} / **{m['footprint_peak']} GiB** |",
        f"| Host wired memory over its value before the load, loaded / peak | {m['wired_delta_loaded']} / "
        f"{m['wired_delta_peak']} GiB |",
        f"| RSS loaded / peak (counts the n-gram table's touched, file-backed pages) | {m['rss_loaded']} / {m['rss_peak']} GiB |",
        f"| Decode, code, 512 tokens | **{row('code_512').get('decode_tok_s')} tok/s** |",
    ]
    for k in ("2.5k", "8k", "28k"):
        d = row(f"doc_{k}")
        if d:
            lines.append(f"| Document summary at {d.get('prompt_tokens'):,} prompt tokens | TTFT {d.get('ttft_s')} s "
                         f"(prefill {d.get('prefill_tok_s'):,} tok/s), decode {d.get('decode_tok_s')} tok/s |")
    n = row("next_turn_2.5k")
    if n:
        u = row("next_turn_uncached_2.5k")
        lines.append(f"| Next turn of that ~2.5k conversation | TTFT {n.get('ttft_s')} s, `cached_tokens` "
                     f"{n.get('cached_tokens'):,} of {n.get('prompt_tokens'):,}" + (
                         f"; uncached (a new `cache_salt`) {u.get('ttft_s')} s, the same {u.get('completion_tokens')} "
                         f"tokens" if u else "") + " |")
    im = row("image_2560")
    if im and im.get("refused"):
        lines.append("| A 2560x1440 PNG and a question | refused (400; the SubFrame shell's HTTP image ingress is not "
                     "wired in v1.0-candidate; the core's vision hooks are implemented) |")
    elif im:
        lines.append(f"| A 2560x1440 PNG and a question (`--vision`) | TTFT {im.get('ttft_s')} s at "
                     f"{im.get('prompt_tokens'):,} prompt tokens, decode {im.get('decode_tok_s')} tok/s |")
    v = row("voice")
    if v:
        lines.append(f"| The voice loop's request (thinking off, `reasoning_effort` none, `top_p` 0.8, temperature 0.7) "
                     f"| TTFT {v.get('ttft_s')} s, {v.get('completion_tokens')} tokens, no reasoning returned |")
    i = r["idle_unload"]
    lines += [
        f"| prompts.json (whole twice, streamed once; = baseline-macos.json) | {r['features']} checks pass |",
    ]
    if r.get("skipped"):
        lines.append(f"| Skipped for the SubFrame shell | {'; '.join(r['skipped'])} |")
    lines.append(f"| Idle unload (`idle_ttl_s` {i['idle_ttl_s']} for the run) | `{i['state']}` {i['after_s']} s after the last "
                 f"reply, server gone |")
    for n, pr in sorted((r.get("parallel") or {}).items(), key=lambda kv: int(kv[0])):
        lines.append(f"| `--parallel {n}` (direct, engine `{(pr.get('engine_commit') or 'unknown')[:10]}`) | "
                     f"footprint {pr['footprint_loaded_gib']} GiB loaded, {pr['footprint_peak_gib']} GiB peak (wired "
                     f"+{pr['wired_delta_peak_gib']} GiB); one stream {pr['single_decode_tok_s']} tok/s, {n} at once "
                     f"{pr['aggregate_tok_s']} tok/s in all ({pr['per_stream_decode_tok_s']} each) |")
    lines += [
        f"| `resident_bytes` | {b['configured_resident_bytes']:,} ({b['configured_resident_bytes'] / GIB:.2f} GiB): "
        f"the measured peak {b['measured_peak_bytes'] / GIB:.2f} GiB plus {b['margin_bytes'] / GIB:g} GiB, rounded up "
        f"to 0.25 GiB |",
    ]
    return "\n".join(lines)


def update_doc():
    r = read_json(RESULTS)
    with open(DOC) as f:
        text = f.read()
    if BEGIN not in text or END not in text:
        raise SystemExit(f"bench_macos.py: {DOC} has no qwen4-35b-a3b bench markers")
    head, rest = text.split(BEGIN, 1)
    _, tail_ = rest.split(END, 1)
    new = f"{head}{BEGIN}\n{render(r)}\n{END}{tail_}"
    if new != text:
        with open(DOC + ".tmp", "w") as f:
            f.write(new)
        os.replace(DOC + ".tmp", DOC)
    print(f"doc: {DOC} {'updated' if new != text else 'unchanged'}", flush=True)


def parallel(args):
    cfg = read_json(args.config)
    tool = next(t for t in cfg["tools"] if t.get("id") == TOOL)
    port = ql.free_port()
    argv = ql.server_argv(tool, port)
    argv[argv.index("--parallel") + 1] = str(args.n)
    binary = argv[0]
    res = {"n": args.n, "argv": argv, "engine": engine_info(binary, argv[1:]), "error": None}
    log = os.path.join(args.out, "server.log")
    w0 = wired()
    p = sampler = None
    try:
        with open(log, "wb") as logf:
            p = subprocess.Popen(argv, env=ql.server_env(tool), stdin=subprocess.DEVNULL, stdout=logf,
                                 stderr=subprocess.STDOUT)
        ql.wait_health(p, port, "/health", int(tool.get("load_timeout_s") or 900), log)
        res["footprint_loaded"], _ = footprint(p.pid)
        sampler = Sampler(p.pid, os.path.join(args.out, "memory.log"), w0)
        sampler.start()
        out_dir = os.path.join(args.out, "speed")
        os.makedirs(out_dir)
        salt = str(time.time_ns())
        msgs = lambda i: [{"role": "user", "content": f"[{salt}-{i}] {CODE}"}]  # noqa: E731
        res["single"] = speed_case(port, "single", msgs("single"), 512, out_dir, 900)
        recs = [None] * args.n

        def one(i):
            recs[i] = speed_case(port, f"stream{i}", msgs(i), 512, out_dir, 900)
        t0 = time.monotonic()
        threads = [threading.Thread(target=one, args=(i,)) for i in range(args.n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.monotonic() - t0
        if any(r is None for r in recs):
            raise Fail("a concurrent stream failed (above)")
        res["streams"], res["wall_s"] = recs, round(wall, 3)
        res["aggregate_tok_s"] = round(sum(r["completion_tokens"] for r in recs) / wall, 1)
        _, res["footprint_lifetime_max"] = footprint(p.pid)
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        if sampler is not None:
            sampler.stop.set()
            sampler.join()
            res["peak"] = dict(sampler.peak, footprint=max(sampler.peak["footprint"], res.get("footprint_lifetime_max") or 0))
        if p is not None:
            res["stop"] = ql.stop_process(p, ql.STOP_GRACE_S)
        write_json(os.path.join(args.out, "parallel.json"), res)
    if res["error"]:
        print(f"parallel: {res['error']}", flush=True)
        return 1
    g = lambda b: round(b / GIB, 2)  # noqa: E731
    summary = {"engine_commit": res["engine"].get("commit"), "footprint_loaded_gib": g(res["footprint_loaded"]),
               "footprint_peak_gib": g(res["peak"]["footprint"]), "wired_delta_peak_gib": g(res["peak"]["wired_delta"]),
               "single_decode_tok_s": res["single"]["decode_tok_s"], "aggregate_tok_s": res["aggregate_tok_s"],
               "per_stream_decode_tok_s": round(sum(r["decode_tok_s"] for r in res["streams"]) / args.n, 1)}
    print(f"parallel {args.n}: {json.dumps(summary)}", flush=True)
    r = read_json(RESULTS)
    r.setdefault("parallel", {})[str(args.n)] = summary
    write_json(RESULTS, r)
    update_doc()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("daemon")
    d.add_argument("--bin", required=True)
    d.add_argument("--config", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--port", type=int, default=8191)
    d.add_argument("--idle-ttl-s", type=int, default=30)
    d.add_argument("--long", action="store_true")
    d.add_argument("--write-baseline", action="store_true")
    d.add_argument("--record", action="store_true")
    r = sub.add_parser("record")
    r.add_argument("--run", required=True)
    sub.add_parser("doc")
    q = sub.add_parser("parallel")
    q.add_argument("--config", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "record":
        record_run(args.run)
        return 0
    if args.mode == "doc":
        update_doc()
        return 0
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    if os.listdir(args.out):
        sys.exit(f"bench_macos.py: {args.out} is not empty: give each run a new OUT")
    signal.signal(signal.SIGTERM, ql.on_term)
    return parallel(args) if args.mode == "parallel" else daemon(args)


if __name__ == "__main__":
    sys.exit(main())
