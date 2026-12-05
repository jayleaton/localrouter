#!/usr/bin/env bash
# Checks the checkpoint and the drafter fetch-macos.sh fetched and the locally built engine, then writes and prints the daemon config
# for the qwen4-35b-a3b tool:
#   tools/chat/qwen4-35b/setup-macos.sh ROOT --engine BIN [--models DIR]
# ROOT and DIR as for fetch-macos.sh (DIR default ROOT/models). BIN: the tensorfold-native of a TensorFold build with
# Qwen4 EXL3 Metal support (not public, so not fetched or pinned here; built locally, e.g. `zig build native` then
# `zig build grammar -Dxgrammar=DIR` in its checkout). It must run here (--version), report the Metal backend with
# the qwen4 family in EXL3 (capabilities --json), take every flag of the config's server argv (serve --help lists it,
# or, for the native server's own flags such as --vision that the help leaves out, the binary names it), and
# have lib/libtfgrammar.dylib beside its bin/ (tool_choice required/named and response_format json_schema need it).
# Writes ROOT/engine.json (the binary's path, sha256, version and, when it sits in a git checkout, its commit) and
# ROOT/config.json (config.macos.example.json with these paths: the engine, the checkpoint and the drafter). No GPU: the model loads only in bench_macos.py.
# Needs jq, python3, shasum.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins-macos.json
usage="usage: setup-macos.sh ROOT --engine BIN [--models DIR]"
root=${1:?$usage}
shift
bin='' models=''
while [ $# -gt 0 ]; do
  case $1 in
    --engine) bin=${2:?$usage}; shift 2 ;;
    --models) models=${2:?$usage}; shift 2 ;;
    *) echo "setup-macos.sh: unknown argument $1" >&2; echo "$usage" >&2; exit 2 ;;
  esac
done
die() { echo "setup-macos.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Darwin arm64" ] || die "this is $(uname -s) $(uname -m), not an Apple Silicon Mac"
for t in jq python3 shasum; do command -v $t > /dev/null || die "needs $t"; done
[ -n "$bin" ] || die "--engine BIN is required: the tensorfold-native of a TensorFold build with Qwen4 EXL3 Metal support"
[ -d "$root" ] || die "no $root: run fetch-macos.sh $root first"
root=$(cd "$root" && pwd -P)
[ -n "$models" ] || models=$root/models
models=$(cd "$models" && pwd -P)
ck=$models/Qwen4-35B-A3B-EXL3 drafter=$models/Qwen4-35B-A3B-Dflash2
sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }

# The checkpoint and the drafter: fetch-macos.sh's full check stands while the manifest and the sizes do.
hfp=(python3 -I "$here/../../install/hf_pinned.py")
verify() { # PART DIR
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

# The engine.
[ -x "$bin" ] || die "$bin is missing or not executable"
bin=$(cd "$(dirname "$bin")" && pwd -P)/$(basename "$bin")
grammar=$(dirname "$(dirname "$bin")")/lib/libtfgrammar.dylib
[ -f "$grammar" ] || die "$grammar is missing: build it in the engine's checkout (zig build grammar -Dxgrammar=DIR)"
version=$(timeout 60 "$bin" --version 2>&1) || die "$bin --version failed on this host: $version"
caps=$(timeout 60 "$bin" capabilities --json 2> /dev/null) || die "$bin capabilities --json failed"
jq -e '.backends == ["metal"]' <<< "$caps" > /dev/null ||
  die "capabilities lists backends $(jq -c .backends <<< "$caps"), expected [\"metal\"]"
jq -e '.families.qwen4 // [] | index("exl3")' <<< "$caps" > /dev/null ||
  die "$bin has no qwen4 EXL3 support (capabilities --json families.qwen4: $(jq -c '.families.qwen4' <<< "$caps"))"
help=$(timeout 60 "$bin" serve --help 2>&1 || true)
missing=
for flag in $(jq -r '.tools[0].options.server[] | select(startswith("--"))' "$here/config.macos.example.json"); do
  grep -qF -- "[$flag" <<< "$help" || LC_ALL=C grep -aqF -- "$flag" "$bin" || missing="$missing $flag"
done
[ -z "$missing" ] || die "$bin does not take:$missing"
commit=$(git -C "$(dirname "$bin")" rev-parse HEAD 2> /dev/null || true)
jq -n --arg path "$bin" --arg sha "$(sha256 "$bin")" --arg version "$version" --arg commit "$commit" \
  --arg chip "$(jq -r .chip <<< "$caps")" --arg desc "$(jq -r .engine.description "$pins")" \
  '{description: $desc, path: $path, binary_sha256: $sha, version: $version, chip: $chip}
   + (if $commit == "" then {} else {commit: $commit} end)' > "$root/engine.json"
echo "setup-macos.sh: $bin: $version, Metal ($(jq -r .chip <<< "$caps")), qwen4 EXL3${commit:+, commit ${commit:0:10}}"

jq --arg ck "$ck" --arg bin "$bin" --arg drafter "$drafter" '.tools[0].weights = $ck | .tools[0].options.server[0] = $bin
  | .tools[0].options.server |= (index("--drafter") as $i | .[$i + 1] = $drafter)' \
  "$here/config.macos.example.json" > "$root/config.json.tmp"
mv "$root/config.json.tmp" "$root/config.json"
cat <<EOF
setup-macos.sh: wrote $root/config.json. Merge its "tools" entry into the daemon's config:
$(cat "$root/config.json")
setup-macos.sh: measure it on this Mac (one model at a time on the GPU):
  python3 -I tools/chat/qwen4-35b/bench_macos.py daemon --bin zig-out/bin/localrouter --config $root/config.json --out OUT
EOF
