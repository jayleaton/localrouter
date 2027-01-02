#!/usr/bin/env bash
# Builds the Inkling-2-Mini SubFrame Metal Zig core from TensorFold at its pinned commit plus patches/metal.
#   build.sh ROOT [--engine DIR]
# Without --engine, clones TensorFold at the pinned commit into ROOT/tensorfold and applies patches/metal.
# With --engine DIR, uses an existing TensorFold checkout (already at the pinned commit and patched).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
usage="usage: build.sh ROOT [--engine DIR]"
root=${1:?$usage}
shift
engine=''
while [ $# -gt 0 ]; do
  case $1 in
    --engine) engine=${2:?$usage}; shift 2 ;;
    *) echo "build.sh: unknown argument $1" >&2; echo "$usage" >&2; exit 2 ;;
  esac
done
pin_repo=https://github.com/ashhart/TensorFold.git
pin_commit=eff4e5b7545477750df78916a0fc07eb4a69bf1e
mkdir -p "$root"
root=$(cd "$root" && pwd -P)
if [ -z "$engine" ]; then
  engine="$root/tensorfold"
  if [ ! -d "$engine/.git" ]; then
    git clone -q "$pin_repo" "$engine"
  fi
  git -C "$engine" -c advice.detachedHead=false checkout -q --detach "$pin_commit"
  for p in "$here"/patches/metal/*.patch; do
    if git -C "$engine" apply --reverse --check "$p" 2>/dev/null; then
      continue
    fi
    git -C "$engine" apply "$p"
  done
else
  engine=$(cd "$engine" && pwd -P)
fi
mkdir -p "$engine/subframe/include" "$engine/zig/src"
cp "$here"/include/*.h "$engine/subframe/include/"
cp "$here/src/core.zig" "$engine/zig/src/subframe_core.zig"
cp "$here/build_subframe.zig" "$engine/build_subframe.zig"
cd "$engine"
zig build --build-file build_subframe.zig -Doptimize=ReleaseFast
echo "$engine/zig-out/lib/libinkling2_core.dylib"
