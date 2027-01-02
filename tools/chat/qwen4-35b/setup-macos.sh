#!/usr/bin/env bash
# Checks the checkpoint and the drafter fetch-macos.sh fetched and the locally built SubFrame Metal Zig core, then writes and prints the daemon config
# for the qwen4-35b-a3b tool:
#   tools/chat/qwen4-35b/setup-macos.sh ROOT --engine SUBFRAME_BIN --core CORE_DYLIB [--models DIR]
# ROOT and DIR as for fetch-macos.sh (DIR default ROOT/models). SUBFRAME_BIN: the SubFrame CLI (subframe serve ...).
# CORE_DYLIB: the standalone SubFrame Metal Zig core (libqwen4_35b_a3b_metal.dylib) built from the recipe
# (TensorFold RC13 engine + patches/subframe-core.patch + zig build core; see the recipe README). It must export
# sf_core_export_v1 and sf_core_query_extension_v1. Writes ROOT/engine.json (the SubFrame binary and core paths,
# sha256s, version and, when they sit in git checkouts, commits) and ROOT/config.json (config.macos.example.json
# with these paths: the SubFrame binary, core, checkpoint and drafter). No GPU: the model loads only in bench_macos.py.
# Needs jq, python3, shasum, nm.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins-macos.json
usage="usage: setup-macos.sh ROOT --engine SUBFRAME_BIN --core CORE_DYLIB [--models DIR]"
root=${1:?$usage}
shift
bin='' core='' models=''
while [ $# -gt 0 ]; do
  case $1 in
    --engine) bin=${2:?$usage}; shift 2 ;;
    --core) core=${2:?$usage}; shift 2 ;;
    --models) models=${2:?$usage}; shift 2 ;;
    *) echo "setup-macos.sh: unknown argument $1" >&2; echo "$usage" >&2; exit 2 ;;
  esac
done
die() { echo "setup-macos.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Darwin arm64" ] || die "this is $(uname -s) $(uname -m), not an Apple Silicon Mac"
for t in jq python3 shasum nm; do command -v $t > /dev/null || die "needs $t"; done
[ -n "$bin" ] || die "--engine SUBFRAME_BIN is required: the SubFrame CLI (subframe serve ...)"
[ -n "$core" ] || die "--core CORE_DYLIB is required: the built libqwen4_35b_a3b_metal.dylib"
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

# The SubFrame CLI.
[ -x "$bin" ] || die "$bin is missing or not executable"
bin=$(cd "$(dirname "$bin")" && pwd -P)/$(basename "$bin")
version=$(timeout 60 "$bin" --version 2>&1) || die "$bin --version failed on this host: $version"
help=$(timeout 60 "$bin" serve --help 2>&1 || true)
grep -qF -- "serve" <<< "$help" || die "$bin has no serve subcommand"
missing=
for flag in $(jq -r '.tools[0].options.server[] | select(startswith("--"))' "$here/config.macos.example.json"); do
  grep -qF -- "$flag" <<< "$help" || missing="$missing $flag"
done
[ -z "$missing" ] || die "$bin serve does not take:$missing"
commit=$(git -C "$(dirname "$bin")" rev-parse HEAD 2> /dev/null || true)

# The SubFrame Metal Zig core.
[ -f "$core" ] || die "$core is missing: build it with the recipe (zig build core)"
core=$(cd "$(dirname "$core")" && pwd -P)/$(basename "$core")
nm -gU "$core" 2> /dev/null | grep -q '_sf_core_export_v1' || die "$core does not export sf_core_export_v1"
nm -gU "$core" 2> /dev/null | grep -q '_sf_core_query_extension_v1' || die "$core does not export sf_core_query_extension_v1"
[ -f "$here/subframe.toml" ] || die "$here/subframe.toml is missing"
chip=$(sysctl -n machdep.cpu.brand_string 2> /dev/null || echo "Apple Silicon")
jq -n --arg path "$bin" --arg sha "$(sha256 "$bin")" --arg version "$version" --arg commit "$commit" \
  --arg core "$core" --arg core_sha "$(sha256 "$core")" --arg chip "$chip" \
  --arg desc "$(jq -r .engine.description "$pins")" \
  '{description: $desc, path: $path, binary_sha256: $sha, version: $version, chip: $chip,
    core: $core, core_sha256: $core_sha}
   + (if $commit == "" then {} else {commit: $commit} end)' > "$root/engine.json"
echo "setup-macos.sh: $bin: $version, SubFrame Metal core $(basename "$core") ($(sha256 "$core" | cut -c1-12))"

jq --arg ck "$ck" --arg bin "$bin" --arg core "$core" --arg drafter "$drafter" \
  '.tools[0].weights = $ck
   | .tools[0].options.server[0] = $bin
   | .tools[0].options.server |= (index("--core") as $i | .[$i + 1] = $core)
   | .tools[0].options.server |= (index("--model") as $i | .[$i + 1] = $ck)
   | .tools[0].options.server |= (index("--drafter") as $i | .[$i + 1] = $drafter)' \
  "$here/config.macos.example.json" > "$root/config.json.tmp"
mv "$root/config.json.tmp" "$root/config.json"
cat <<EOF
setup-macos.sh: wrote $root/config.json. Merge its "tools" entry into the daemon's config:
$(cat "$root/config.json")
setup-macos.sh: measure it on this Mac (one model at a time on the GPU):
  python3 -I tools/chat/qwen4-35b/bench_macos.py daemon --bin zig-out/bin/localrouter --config $root/config.json --out OUT
EOF
