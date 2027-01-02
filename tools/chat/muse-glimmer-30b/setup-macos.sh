#!/usr/bin/env bash
# Checks the fetched checkpoint and assistant, builds the SubFrame Metal core, and writes ROOT/config.json:
#   tools/chat/muse-glimmer-30b/setup-macos.sh ROOT --core-dir DIR [--models DIR] [--subframe BIN]
# ROOT and DIR as for fetch-macos.sh (DIR default ROOT/models). DIR is the lane-r8a-muse-glimmer checkout with
# build.zig, kernels/muse.metal and src/. BIN is the SubFrame CLI (default: subframe on PATH). No GPU model load here.
# Also writes ROOT/tokenizer-low: a tokenizer copy whose chat_template.jinja defaults reasoning_effort to low so
# tool-call probes emit calls inside the gate token budget.
# Needs jq, python3, shasum, zig, xcrun metal.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins-macos.json
usage="usage: setup-macos.sh ROOT --core-dir DIR [--models DIR] [--subframe BIN]"
root=${1:?$usage}
shift
core_dir='' models='' subframe_bin=''
while [ $# -gt 0 ]; do
  case $1 in
    --core-dir) core_dir=${2:?$usage}; shift 2 ;;
    --models) models=${2:?$usage}; shift 2 ;;
    --subframe) subframe_bin=${2:?$usage}; shift 2 ;;
    *) echo "setup-macos.sh: unknown argument $1" >&2; echo "$usage" >&2; exit 2 ;;
  esac
done
die() { echo "setup-macos.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Darwin arm64" ] || die "this is $(uname -s) $(uname -m), not an Apple Silicon Mac"
for t in jq python3 shasum zig xcrun; do command -v $t > /dev/null || die "needs $t"; done
[ -n "$core_dir" ] || die "--core-dir DIR is required (the lane-r8a-muse-glimmer SubFrame Metal core checkout)"
[ -d "$core_dir" ] || die "no $core_dir"
[ -d "$root" ] || die "no $root: run fetch-macos.sh $root first"
root=$(cd "$root" && pwd -P)
core_dir=$(cd "$core_dir" && pwd -P)
[ -n "$models" ] || models=$root/models
models=$(cd "$models" && pwd -P)
ck=$models/Muse-Glimmer-1.5-30B-NVFP4 drafter=$models/Muse-Glimmer-1.5-30B-NVFP4-assistant
sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
hfp=(python3 -I "$here/../../install/hf_pinned.py")
verify() {
  local manifest=$root/$1.manifest.json
  [ -f "$manifest" ] || die "no $manifest: run fetch-macos.sh $root first"
  [ "$(jq -S ".$1" "$pins")" = "$(jq -S . "$manifest")" ] || die "$manifest is not this tree's pins: run fetch-macos.sh again"
  if [ "$(cat "$root/$1.verified" 2> /dev/null)" = "$(sha256 "$manifest") $2" ]; then
    "${hfp[@]}" verify "$manifest" "$2" --sizes || die "the $1 in $2 changed since fetch-macos.sh verified it: run it again"
  else
    "${hfp[@]}" verify "$manifest" "$2" || die "the $1 in $2 differs from the pins: run fetch-macos.sh"
  fi
  echo "setup-macos.sh: $(jq -r ".$1.repo" "$pins")@$(jq -r ".$1.revision" "$pins" | cut -c1-12) in $2: verified"
}
verify checkpoint "$ck"
verify drafter "$drafter"

# Build the SubFrame Metal core.
(cd "$core_dir" && zig build -Doptimize=ReleaseFast && cp zig-out/lib/libmuse_glimmer_30b_metal.dylib .)
core=$core_dir/libmuse_glimmer_30b_metal.dylib
[ -f "$core" ] || die "build did not produce $core"
manifest=$here/subframe.toml
[ -f "$manifest" ] || die "missing $manifest"

# Tokenizer copy with reasoning_effort default low (keeps the checkpoint pins untouched).
tokdir=$root/tokenizer-low
mkdir -p "$tokdir"
ln -sf "$ck/tokenizer.json" "$tokdir/tokenizer.json"
ln -sf "$ck/tokenizer_config.json" "$tokdir/tokenizer_config.json"
ln -sf "$ck/generation_config.json" "$tokdir/generation_config.json"
ln -sf "$ck/config.json" "$tokdir/config.json"
sed "s/default('xhigh', true)/default('low', true)/" "$ck/chat_template.jinja" > "$tokdir/chat_template.jinja"
grep -q "default('low', true)" "$tokdir/chat_template.jinja" || die "failed to patch reasoning_effort default in $tokdir/chat_template.jinja"

if [ -z "$subframe_bin" ]; then subframe_bin=$(command -v subframe || true); fi
[ -n "$subframe_bin" ] && [ -x "$subframe_bin" ] || die "subframe CLI not found: pass --subframe BIN"
subframe_bin=$(cd "$(dirname "$subframe_bin")" && pwd -P)/$(basename "$subframe_bin")
version=$(timeout 60 "$subframe_bin" --version 2>&1) || die "$subframe_bin --version failed: $version"
core_sha=$(sha256 "$core")
jq -n --arg core "$core" --arg core_sha "$core_sha" --arg subframe "$subframe_bin" \
  --arg version "$version" --arg manifest "$manifest" \
  '{core: $core, core_sha256: $core_sha, subframe: $subframe, subframe_version: $version, manifest: $manifest}' > "$root/engine.json"
echo "setup-macos.sh: core $core (sha256 ${core_sha:0:12}), $subframe_bin ($version)"

jq --arg ck "$ck" --arg core "$core" --arg subframe "$subframe_bin" --arg manifest "$manifest" --arg tokdir "$tokdir" \
  '.tools[0].weights = $ck
   | .tools[0].options.server[0] = $subframe
   | .tools[0].options.server[3] = $manifest
   | .tools[0].options.server[5] = $core
   | .tools[0].options.server[19] = $tokdir' \
  "$here/config.macos.example.json" > "$root/config.json.tmp"
mv "$root/config.json.tmp" "$root/config.json"
echo "setup-macos.sh: wrote $root/config.json"
cat "$root/config.json"
