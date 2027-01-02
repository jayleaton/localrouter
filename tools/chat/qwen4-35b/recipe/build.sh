#!/usr/bin/env bash
# Reconstruct the pinned TensorFold RC13 tree, apply the SubFrame core patch, and build the Metal Zig core.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
TF=${TF:-$here/.tensorfold-rc13}
BASE=df7412d48269ce802e0e5a02d4b86c54d790d4c0
if [ ! -e "$TF/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/ashhart/TensorFold.git "$TF"
fi
git -C "$TF" cat-file -e "$BASE^{commit}" 2>/dev/null || git -C "$TF" fetch --filter=blob:none origin "$BASE"
git -C "$TF" checkout -q --detach "$BASE"
git -C "$TF" am --abort >/dev/null 2>&1 || true
for p in "$here"/patches/metal/*.patch; do
  git -C "$TF" -c user.name=recipe -c user.email=recipe@localhost am -q --committer-date-is-author-date "$p"
done
git -C "$TF" apply "$here/patches/subframe-core.patch"
mkdir -p "$TF/include" "$TF/hardware"
cp "$here/src/qwen4_subframe_core.zig" "$TF/zig/src/qwen4_subframe_core.zig"
cp "$here/zig/build/qwen4_subframe_core.zig" "$TF/zig/build/qwen4_subframe_core.zig"
cp "$here/include/subframe_core.h" "$here/include/subframe_ext.h" "$TF/include/"
cp "$here/subframe.toml" "$TF/subframe.toml"
cp "$here/hardware/apple_m5.toml" "$TF/hardware/apple_m5.toml"
(cd "$TF" && zig build core)
mkdir -p "$here/zig-out/lib"
cp "$TF/zig-out/lib/libqwen4_35b_a3b_metal.dylib" "$here/zig-out/lib/"
echo "built $here/zig-out/lib/libqwen4_35b_a3b_metal.dylib"
