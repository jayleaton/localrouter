#!/bin/sh
# Build the SubFrame Metal Zig core for Qwen3.8-27B against a TensorFold checkout.
# usage: build.sh TENSORFOLD_DIR [OUT_DIR]
set -eu
if [ $# -lt 1 ]; then echo "usage: $0 TENSORFOLD_DIR [OUT_DIR]" >&2; exit 2; fi
TF=$1
OUT=${2:-$PWD/zig-out/lib}
HERE=$(cd "$(dirname "$0")" && pwd)

python3 - "$TF" <<'PY'
import pathlib, sys
tf = pathlib.Path(sys.argv[1])
p = tf / "zig/src/families/qwen27/model.zig"
if not p.is_file():
    sys.exit(f"not a TensorFold checkout: {tf}")
t = p.read_text()
t = t.replace('const columns = try ane_policy.columns(if (platform.c.getenv("TF_ANE_COLUMNS")) |v| std.mem.span(v) else null);',
              'const columns = try ane_policy.columns(null);')
t = t.replace('    const value = if (std.c.getenv("TF_PROMPT_ROWS")) |v| std.mem.span(v) else null;\n    return @import("prompt_rows.zig").requested(generation, value);',
              '    return @import("prompt_rows.zig").requested(generation, null);')
p.write_text(t)

r = tf / "zig/src/families/qwen27/dflash/root.zig"
if r.is_file():
    rt = r.read_text()
    if 'round_gpu' not in rt:
        rt = rt.replace('pub const selector = @import("selector.zig");',
                        'pub const selector = @import("selector.zig");\npub const round_gpu = @import("round_gpu.zig");')
        r.write_text(rt)
PY

mkdir -p "$TF/subframe_core/include"
cp "$HERE/include/subframe_core.h" "$HERE/include/subframe_ext.h" "$TF/subframe_core/include/"
cp "$HERE/src/core.zig" "$TF/subframe_core/core.zig"
cp "$HERE/build_subframe.zig" "$TF/build_subframe.zig"
(cd "$TF" && zig build --build-file "$TF/build_subframe.zig" -Doptimize=fast)
mkdir -p "$OUT"
cp "$TF/zig-out/lib/libqwen38_27b_subframe.dylib" "$OUT/"
echo "$OUT/libqwen38_27b_subframe.dylib"
