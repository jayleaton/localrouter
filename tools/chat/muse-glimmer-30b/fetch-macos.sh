#!/usr/bin/env bash
# Fetches the Muse-Glimmer-1.5-30B-NVFP4 checkpoint and its DFlash-2 assistant and checks them against pins-macos.json:
#   tools/chat/muse-glimmer-30b/fetch-macos.sh ROOT [--models DIR]
# DIR (default ROOT/models) gets Muse-Glimmer-1.5-30B-NVFP4/ (about 17.4 GB) and
# Muse-Glimmer-1.5-30B-NVFP4-assistant/ (about 1.87 GB): every pinned file at the pinned revision, each by size,
# then all by sha256 (tools/install/hf_pinned.py verify). A DIR that already holds one is only verified.
# ROOT/checkpoint.manifest.json and ROOT/drafter.manifest.json are the manifests they passed;
# ROOT/checkpoint.verified and ROOT/drafter.verified record that, so a rerun checks sizes only. Partial downloads
# (.part) resume. HF_TOKEN, if set, is sent to huggingface.co only (curl reads it from stdin, never argv).
# Needs curl, jq, python3.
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
download() {
  local args=(-fsSL --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$2" "$1")
  if [ -n "${HF_TOKEN:-}" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -K - "${args[@]}"
  else
    curl "${args[@]}"
  fi
}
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
    if [ -f "$dest.part" ] && [ "$(size_of "$dest.part")" -gt "$size" ]; then rm -f "$dest.part"; fi
    if [ ! -f "$dest.part" ] || [ "$(size_of "$dest.part")" -lt "$size" ]; then
      echo "fetch-macos.sh: downloading $repo/$path ($size bytes)"
      download "https://huggingface.co/$repo/resolve/$rev/$path" "$dest.part" ||
        die "download of $repo/$path failed (rerun to resume; HF_TOKEN if huggingface.co asks for one)"
    fi
    [ "$(size_of "$dest.part")" = "$size" ] || die "$dest.part has $(size_of "$dest.part") bytes, pinned $size: delete it and run again"
    mv "$dest.part" "$dest"
  done < <(jq -r ".$part.files | to_entries[] | \"\(.key) \(.value[0])\"" "$pins")
  echo "fetch-macos.sh: checking every file's sha256 in $dir"
  "${hfp[@]}" verify "$manifest" "$dir" || die "$dir differs from the pins (the lines above): delete the named files and run again"
  printf '%s\n' "$have" > "$stamp"
  echo "fetch-macos.sh: $repo @ ${rev:0:12}: $(jq '.files | length' "$manifest") files verified in $dir"
}
fetch checkpoint "$models/Muse-Glimmer-1.5-30B-NVFP4"
fetch drafter "$models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
echo "fetch-macos.sh: next: tools/chat/muse-glimmer-30b/setup-macos.sh $root --core-dir /path/to/lane-r8a-muse-glimmer"
