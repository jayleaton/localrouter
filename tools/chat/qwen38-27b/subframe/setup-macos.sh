#!/bin/sh
# Write subframe.toml for this Mac from subframe.toml.in, with a model view whose
# chat template defaults thinking off (the gate's tool_calling turn2 expects stop).
# usage: setup-macos.sh --core PATH --model DIR --drafter DIR [--model-dir DIR] [--out PATH]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
CORE=""; MODEL=""; DRAFTER=""; MODEL_DIR=${MODEL_DIR:-$HOME/.local/share/localrouter/chat/qwen38-27b-model}; OUT="$HERE/subframe.toml"
while [ $# -gt 0 ]; do
  case "$1" in
    --core) CORE=$2; shift 2;;
    --model) MODEL=$2; shift 2;;
    --drafter) DRAFTER=$2; shift 2;;
    --model-dir) MODEL_DIR=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[ -n "$CORE" ] && [ -n "$MODEL" ] && [ -n "$DRAFTER" ] || { echo "usage: $0 --core PATH --model DIR --drafter DIR [--model-dir DIR] [--out PATH]" >&2; exit 2; }
[ -f "$CORE" ] || { echo "core not found: $CORE" >&2; exit 1; }
[ -f "$MODEL/config.json" ] || { echo "model config.json not found: $MODEL" >&2; exit 1; }
[ -f "$DRAFTER/config.json" ] || { echo "drafter config.json not found: $DRAFTER" >&2; exit 1; }
[ -f "$HERE/chat_template.jinja" ] || { echo "recipe chat_template.jinja not found" >&2; exit 1; }
mkdir -p "$MODEL_DIR"
for f in "$MODEL"/*; do
  base=$(basename "$f")
  [ "$base" = "chat_template.jinja" ] && continue
  ln -sfn "$f" "$MODEL_DIR/$base"
done
cp "$HERE/chat_template.jinja" "$MODEL_DIR/chat_template.jinja"
python3 - "$HERE/subframe.toml.in" "$OUT" "$CORE" "$MODEL_DIR" "$DRAFTER" <<'PY'
import pathlib, sys
src, out, core, model, drafter = sys.argv[1:6]
t = pathlib.Path(src).read_text()
t = t.replace("@CORE@", core).replace("@MODEL@", model).replace("@DRAFTER@", drafter)
pathlib.Path(out).write_text(t)
print(out)
PY
