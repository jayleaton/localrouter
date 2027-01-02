#!/usr/bin/env bash
# Fetches what the qwen4-35b-a3b tool serves and checks it against pins-macos.json:
#   tools/chat/qwen4-35b/fetch-macos.sh ROOT [--models DIR]
# DIR (default ROOT/models) gets Qwen4-35B-A3B-EXL3/, the checkpoint with its vision tower (about 62 GB, of which the
# n-gram table is 41 GB), and Qwen4-35B-A3B-Dflash2/, the DFlash2 drafter (0.79 GB): every pinned file at the pinned
# revision, each by size, then all by sha256 (tools/install/hf_pinned.py verify). A DIR that already holds one is only
# verified. ROOT/checkpoint.manifest.json and ROOT/drafter.manifest.json are the manifests they passed;
# ROOT/checkpoint.verified and ROOT/drafter.verified record that, so a rerun checks sizes only. Partial downloads
# (.part) resume. HF_TOKEN, if set, is sent to huggingface.co only (curl reads it from stdin, never argv). The engine is
# not fetched: it is a TensorFold build with Qwen4 EXL3 Metal support, built locally (setup-macos.sh --engine names
# it). Needs curl, jq, python3.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pins=$here/pins-macos.json
usage="usage: fetch-macos.sh ROOT [--models DIR]"
root=${1:?$usage}
shift
models=''
while [ $# -gt 0 ]; do
  case $1 in
    --models) models=${2:?$usage}; shift 2 ;;
    *) echo "fetch-macos.sh: unknown argument $1" >&2; echo "$usage" >&2; exit 2 ;;
  esac
done
die() { echo "fetch-macos.sh: $*" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = "Darwin arm64" ] || die "this is $(uname -s) $(uname -m), not an Apple Silicon Mac"
for t in curl jq python3; do command -v $t > /dev/null || die "needs $t"; done
mkdir -p "$root"
root=$(cd "$root" && pwd -P)
[ -n "$models" ] || models=$root/models
mkdir -p "$models"
models=$(cd "$models" && pwd -P)
size_of() { stat -f %z "$1"; }
sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
hfp=(python3 -I "$here/../../install/hf_pinned.py")
download() { # URL OUT: resumes OUT with curl; HF_TOKEN goes in a config on stdin
  local args=(-fsSL --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$2" "$1")
  if [ -n "${HF_TOKEN:-}" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -K - "${args[@]}"
  else
    curl "${args[@]}"
  fi
}

# fetch PART DIR: the pins' PART (checkpoint or drafter) into DIR, verified
fetch() {
  local part=$1 dir=$2 repo rev manifest stamp have path size dest
  repo=$(jq -er ".$part.repo" "$pins") rev=$(jq -er ".$part.revision" "$pins")
  manifest=$root/$part.manifest.json stamp=$root/$part.verified
  jq ".$part" "$pins" > "$manifest.tmp" && mv "$manifest.tmp" "$manifest"
  have="$(sha256 "$manifest") $dir"
  if [ "$(cat "$stamp" 2> /dev/null)" = "$have" ] && "${hfp[@]}" verify "$manifest" "$dir" --sizes 2> /dev/null; then
    echo "fetch-macos.sh: $repo @ ${rev:0:12} in $dir: verified before, sizes unchanged"
    return
  fi
  rm -f "$stamp"
  mkdir -p "$dir"
  while read -r path size; do
    dest=$dir/$path
    if [ -f "$dest" ]; then
      [ "$(size_of "$dest")" = "$size" ] || die "$dest exists with $(size_of "$dest") bytes, pinned $size: move it away first"
      continue
    fi
    mkdir -p "$(dirname "$dest")"
    # A .part longer than the file cannot be resumed.
    if [ -f "$dest.part" ] && [ "$(size_of "$dest.part")" -gt "$size" ]; then rm -f "$dest.part"; fi
    if [ ! -f "$dest.part" ] || [ "$(size_of "$dest.part")" -lt "$size" ]; then
      echo "fetch-macos.sh: downloading $repo/$path ($size bytes)"
      download "https://huggingface.co/$repo/resolve/$rev/$path" "$dest.part" ||
        die "download of $repo/$path failed (rerun to resume; HF_TOKEN if huggingface.co asks for one)"
    fi
    [ "$(size_of "$dest.part")" = "$size" ] || die "$dest.part has $(size_of "$dest.part") bytes, pinned $size: delete it and run again"
    mv "$dest.part" "$dest"
  done < <(jq -r ".$part.files | to_entries[] | \"\\(.key) \\(.value[0])\"" "$pins")
  echo "fetch-macos.sh: checking every file's sha256 in $dir"
  "${hfp[@]}" verify "$manifest" "$dir" || die "$dir differs from the pins (the lines above): delete the named files and run again"
  printf '%s\n' "$have" > "$stamp"
  echo "fetch-macos.sh: $repo @ ${rev:0:12}: $(jq '.files | length' "$manifest") files verified in $dir"
}

fetch checkpoint "$models/Qwen4-35B-A3B-EXL3"
fetch drafter "$models/Qwen4-35B-A3B-Dflash2"
echo "fetch-macos.sh: next: tools/chat/qwen4-35b/setup-macos.sh $root --engine /path/to/subframe --core /path/to/libqwen4_35b_a3b_metal.dylib"
