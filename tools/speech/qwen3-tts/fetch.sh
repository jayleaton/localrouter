#!/usr/bin/env bash
# Downloads what the macOS Qwen3-TTS worker runs (tools/speech/qwen3-tts/pins.json) into ROOT and checks it.
#   tools/speech/qwen3-tts/fetch.sh ROOT [--variant customvoice|base]
# ROOT/venv/                 Python 3.12 with mlx 0.33.0 and mlx-audio 0.6.13 from uv.lock (every wheel by its hash)
# ROOT/models/<dir>/         the pinned MLX pack (customvoice: 1.7B CustomVoice 8-bit, 3.08 GB; base: 0.6B Base bf16,
#                            2.52 GB), every file by sha256 (fetch_model.py)
# Files already present with the pinned digest are kept. Apple Silicon macOS only. Both models are Apache-2.0.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?usage: fetch.sh ROOT [--variant customvoice|base]}
variant=customvoice
[ "${2:-}" = --variant ] && variant=${3:?--variant customvoice or base}
case $variant in customvoice|base) ;; *) echo "fetch.sh: --variant customvoice or base, not $variant" >&2; exit 2 ;; esac
[ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || { echo "fetch.sh: macOS on Apple Silicon only" >&2; exit 1; }
mkdir -p "$root"
root=$(cd "$root" && pwd)
if [ ! -x "$root/venv/bin/python" ]; then
  UV_PROJECT_ENVIRONMENT="$root/venv" uv sync --locked --python 3.12 --project "$here"
fi
python3 -I "$here/fetch_model.py" --variant "$variant" --root "$root/models"
dir=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["dir"])' "$here/pins.json" "$variant")
echo "fetch.sh: done. The tool: \"cmd\": [\"$root/venv/bin/python\", \"-I\", \"$here/worker.py\"], \"weights\": \"$root/models/$dir\", \"options\": {\"variant\": \"$variant\"}"
