#!/usr/bin/env python3
"""A fake SubFrame `serve` for the integration tests: the OpenAI chat server the `subframe` engine starts.

CLI: serve --manifest PATH --host HOST --port N --model-name ID [recipe flags...] [--load-log PATH]
            [--term-log PATH] [--busy-loads N]
It answers /health, /v1/models, /v1/load and /v1/chat/completions (whole and streamed) deterministically, rejects
image_url content parts like SubFrame's text-only HTTP ingress, and exits 0 on SIGTERM. `--busy-loads N` makes the
first N GET /v1/load calls report running=1, so a test can see the daemon's drain poll until idle. `worker` is a
headless rank: it stays up until SIGTERM and serves no HTTP.
"""

import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer as _ThreadingHTTPServer
import socketserver


class ThreadingHTTPServer(_ThreadingHTTPServer):
    """Without HTTPServer's reverse lookup of its own address (socket.getfqdn), which can take 30 s on a Mac."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


NAME = ""
LOAD_LOG = ""
TERM_LOG = ""
BUSY_LOADS = 0
LOADS = 0


def log(msg):
    print(f"subframe_server: {msg}", file=sys.stderr, flush=True)


def dumps(obj):
    return json.dumps(obj, separators=(",", ":"))


def error(message, kind, param=None):
    return {"error": {"message": message, "type": kind, "param": param}}


def append(path, line):
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def parse_args(argv):
    if not argv or argv[0] not in ("serve", "worker"):
        log("usage: subframe_server.py serve|worker ...")
        sys.exit(2)
    cmd = argv[0]
    out = {"cmd": cmd, "manifest": None, "host": "127.0.0.1", "port": None, "name": None,
           "load_log": "", "term_log": "", "busy_loads": 0}
    value_flags = {"--manifest", "--host", "--port", "--model-name", "--profile", "--core", "--model",
                   "--tokenizer", "--think-tags", "--aux-dir", "--spill-dir", "--core-options-json",
                   "--drafter", "--spec-mode", "--max-batch-size", "--max-context-tokens", "--device",
                   "--tp", "--pp", "--ep", "--devices", "--comm-transport", "--rendezvous",
                   "--load-log", "--term-log", "--busy-loads"}
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg in value_flags and i + 1 < len(argv):
            key = arg[2:].replace("-", "_")
            val = argv[i + 1]
            if key in ("port", "busy_loads"):
                val = int(val)
            out[key] = val
            i += 2
        elif arg in ("--deterministic", "--allow-reload", "--allow-teacher-force", "--no-prefix-cache", "--external-workers"):
            i += 1
        else:
            log(f"unknown argument {arg}")
            sys.exit(2)
    if out["manifest"] is None:
        log("--manifest is required")
        sys.exit(2)
    if not os.path.isfile(out["manifest"]):
        log(f"manifest not found: {out['manifest']}")
        sys.exit(2)
    if out.get("model_name") is not None:
        out["name"] = out["model_name"]
    if cmd == "serve" and (out["port"] is None or out["name"] is None):
        log("--port and --model-name are required for serve")
        sys.exit(2)
    return out


def last_text(messages):
    for m in reversed(messages if isinstance(messages, list) else []):
        if isinstance(m, dict) and m.get("role") in ("user", "tool"):
            content = m.get("content")
            if isinstance(content, list):
                return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            return content if isinstance(content, str) else ""
    return ""


def has_non_text(messages):
    for m in messages if isinstance(messages, list) else []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") != "text":
                    return part.get("type", "unknown")
    return None


def reply(body):
    text = last_text(body.get("messages"))
    content = "subframe echo: " + text
    limit = body.get("max_tokens")
    finish = "stop"
    if isinstance(limit, int) and limit >= 0:
        words = content.split(" ")
        if len(words) > limit:
            content = " ".join(words[:limit])
            finish = "length"
    return {"id": "chatcmpl-subframe", "object": "chat.completion", "created": 0, "model": NAME,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": len(body.get("messages") or []), "completion_tokens": len(content.split()),
                      "total_tokens": len(body.get("messages") or []) + len(content.split())},
            "received": body}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-subframe"

    def log_message(self, fmt, *args):
        log(fmt % args)

    def send_json(self, status, obj):
        data = dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def read_body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_GET(self):
        global LOADS
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "ready": True, "model": NAME, "backend": "metal"})
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "subframe",
                                                             "capabilities": {"vision": False}}]})
        elif self.path == "/v1/load":
            LOADS += 1
            append(LOAD_LOG, "load")
            running = 1 if LOADS <= BUSY_LOADS else 0
            self.send_json(200, {"running": running, "waiting": 0, "chat_completions_active": 0,
                                 "completions_active": 0,
                                 "http_active": {"chat_completions": 0, "completions": 0}})
        else:
            self.send_json(404, error("no such route", "invalid_request_error"))

    def do_POST(self):
        try:
            raw = self.read_body()
            if self.path != "/v1/chat/completions":
                return self.send_json(404, error("no such route", "invalid_request_error"))
            try:
                body = json.loads(raw)
            except ValueError:
                return self.send_json(400, error("the body is not JSON", "invalid_request_error"))
            if not isinstance(body, dict):
                return self.send_json(400, error("the body is not an object", "invalid_request_error"))
            if body.get("model") != NAME:
                return self.send_json(404, error("unknown model", "invalid_request_error"))
            bad = has_non_text(body.get("messages"))
            if bad is not None:
                return self.send_json(400, error(f"unsupported content part type `{bad}`; only `text` content parts are supported",
                                                 "invalid_request_error", "messages"))
            out = reply(body)
            if body.get("stream") is True:
                self.stream(out)
            else:
                self.send_json(200, out)
        except (BrokenPipeError, ConnectionResetError):
            log("the client went away")

    def chunk(self, data):
        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
        self.wfile.flush()

    def event(self, obj):
        self.chunk(b"data: " + dumps(obj).encode() + b"\n\n")

    def stream(self, out):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        content = out["choices"][0]["message"]["content"]
        self.event({"id": out["id"], "object": "chat.completion.chunk", "created": 0, "model": NAME,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
        for piece in content.split(" "):
            self.event({"id": out["id"], "object": "chat.completion.chunk", "created": 0, "model": NAME,
                        "choices": [{"index": 0, "delta": {"content": piece + " "}, "finish_reason": None}]})
        self.event({"id": out["id"], "object": "chat.completion.chunk", "created": 0, "model": NAME,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": out["choices"][0]["finish_reason"]}]})
        self.chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def main():
    global NAME, LOAD_LOG, TERM_LOG, BUSY_LOADS
    args = parse_args(sys.argv[1:])
    NAME = args["name"] or ""
    LOAD_LOG = args["load_log"]
    TERM_LOG = args["term_log"]
    BUSY_LOADS = args["busy_loads"]

    def on_term(*_):
        append(TERM_LOG, "term")
        os._exit(0)

    signal.signal(signal.SIGTERM, on_term)
    if args["cmd"] == "worker":
        log(f"worker rank for {args['manifest']} up")
        while True:
            time.sleep(1)
    server = ThreadingHTTPServer((args["host"], args["port"]), Handler)
    server.daemon_threads = True
    log(f"serving {NAME} on {args['host']}:{args['port']} manifest {args['manifest']}")
    server.serve_forever()


if __name__ == "__main__":
    main()
