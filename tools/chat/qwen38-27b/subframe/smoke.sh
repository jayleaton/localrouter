#!/bin/sh
# Lightweight smoke test: write a manifest, boot subframe serve, and request one short completion.
# usage: smoke.sh --core PATH --model DIR --drafter DIR [--port PORT]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SUBFRAME=${SUBFRAME:-subframe}
command -v "$SUBFRAME" >/dev/null 2>&1 || { echo "subframe CLI not found: $SUBFRAME (set SUBFRAME=/path/to/subframe)" >&2; exit 1; }
CORE=""; MODEL=""; DRAFTER=""; PORT=${PORT:-19130}
while [ $# -gt 0 ]; do
  case "$1" in
    --core) CORE=$2; shift 2;;
    --model) MODEL=$2; shift 2;;
    --drafter) DRAFTER=$2; shift 2;;
    --port) PORT=$2; shift 2;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[ -n "$CORE" ] && [ -n "$MODEL" ] && [ -n "$DRAFTER" ] || { echo "usage: $0 --core PATH --model DIR --drafter DIR [--port PORT]" >&2; exit 2; }
TMP=$(mktemp -d)
SPID=""
cleanup() {
  if [ -n "$SPID" ]; then kill -TERM "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; fi
  rm -rf "$TMP"
}
trap cleanup EXIT INT TERM
"$HERE/setup-macos.sh" --core "$CORE" --model "$MODEL" --drafter "$DRAFTER" --model-dir "$TMP/model" --out "$TMP/subframe.toml" >/dev/null
HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} \
  "$SUBFRAME" serve --manifest "$TMP/subframe.toml" --host 127.0.0.1 --port "$PORT" >"$TMP/server.log" 2>&1 &
SPID=$!
i=0
while [ $i -lt 600 ]; do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SPID" 2>/dev/null; then echo "smoke: server exited before health" >&2; tail -20 "$TMP/server.log" >&2; exit 1; fi
  i=$((i + 1)); sleep 0.5
done
[ $i -lt 600 ] || { echo "smoke: health timeout" >&2; tail -20 "$TMP/server.log" >&2; exit 1; }
python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = int(sys.argv[1])
body = {"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
        "temperature": 0, "max_tokens": 8, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    data = json.load(r)
choice = (data.get("choices") or [{}])[0]
content = (choice.get("message") or {}).get("content") or ""
usage = data.get("usage") or {}
if not content.strip():
    raise SystemExit("smoke: empty completion")
print("smoke: PASS", json.dumps({"finish_reason": choice.get("finish_reason"), "usage": usage, "content": content[:64]}))
PY
