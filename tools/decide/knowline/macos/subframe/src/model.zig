//! KnowLine-4B (Qwen3.5-4B hybrid) geometry, validated weights and padded small projections.
const std = @import("std");
const metal = @import("metal.zig");
const sf = @import("safetensors.zig");

pub const hidden: usize = 2560;
pub const intermediate: usize = 9216;
pub const layers: usize = 32;
pub const vocab: usize = 248320;
pub const linear_heads_k: usize = 16;
pub const linear_heads_v: usize = 32;
pub const linear_dim: usize = 128;
pub const conv_dim: usize = 8192;
pub const conv_taps: usize = 4;
pub const query_heads: usize = 16;
pub const kv_heads: usize = 4;
pub const head_dim: usize = 256;
pub const rotary_dim: usize = 64;
pub const eps: f32 = 1e-6;
pub const theta: f32 = 1e7;
pub const full_layers: usize = 8;
pub const linear_layers: usize = 24;
pub const max_seq_limit: u32 = 262144;

pub const Tensor = sf.Tensor;

pub const DeltaWeights = struct {
    in_proj_qkv: Tensor,
    in_proj_z: Tensor,
    in_proj_a: Tensor,
    in_proj_b: Tensor,
    out_proj: Tensor,
    conv: Tensor,
    norm: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
};

pub const AttentionWeights = struct {
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    o_proj: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
};

pub const Mixer = union(enum) { delta: DeltaWeights, attention: AttentionWeights };

pub const LayerWeights = struct {
    input_norm: Tensor,
    post_norm: Tensor,
    gate_proj: Tensor,
    up_proj: Tensor,
    down_proj: Tensor,
    mixer: Mixer,
};

pub const Weights = struct {
    embed: Tensor,
    norm: Tensor,
    blocks: [layers]LayerWeights,
};

fn expect(ckpt: *const sf.Checkpoint, name: []const u8, dtype: sf.DType, shape: []const usize) !Tensor {
    const t = try ckpt.get(name);
    if (t.dtype != dtype or t.rank != shape.len) {
        std.log.err("{s}: unexpected dtype or rank", .{name});
        return error.UnexpectedTensor;
    }
    for (shape, 0..) |d, i| {
        if (t.shape[i] != d) {
            std.log.err("{s}: unexpected shape", .{name});
            return error.UnexpectedTensor;
        }
    }
    return t;
}

fn padded64(device: metal.Device, t: Tensor) !Tensor {
    const rows: usize = 64;
    const cols: usize = hidden;
    const bytes = rows * cols * 2;
    const buf = try device.buffer(bytes, metal.ResourceOptions.shared);
    const dst = buf.slice(u16, rows * cols);
    @memset(dst, 0);
    const src = t.hostU16();
    @memcpy(dst[0 .. 32 * cols], src[0 .. 32 * cols]);
    return .{ .buffer = buf, .offset = 0, .bytes = bytes, .dtype = .bf16, .shape = .{ rows, cols, 1, 1 }, .rank = 2 };
}

fn getNamed(allocator: std.mem.Allocator, ckpt: *const sf.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: sf.DType, shape: []const usize) !Tensor {
    const name = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(name);
    return expect(ckpt, name, dtype, shape);
}

pub fn load(allocator: std.mem.Allocator, device: metal.Device, ckpt: *const sf.Checkpoint) !Weights {
    var w = Weights{
        .embed = try expect(ckpt, "model.language_model.embed_tokens.weight", .bf16, &.{ vocab, hidden }),
        .norm = try expect(ckpt, "model.language_model.norm.weight", .bf16, &.{hidden}),
        .blocks = undefined,
    };
    for (&w.blocks, 0..) |*block, i| {
        const p = "model.language_model.layers.{d}.";
        block.* = .{
            .input_norm = try getNamed(allocator, ckpt, p ++ "input_layernorm.weight", .{i}, .bf16, &.{hidden}),
            .post_norm = try getNamed(allocator, ckpt, p ++ "post_attention_layernorm.weight", .{i}, .bf16, &.{hidden}),
            .gate_proj = try getNamed(allocator, ckpt, p ++ "mlp.gate_proj.weight", .{i}, .bf16, &.{ intermediate, hidden }),
            .up_proj = try getNamed(allocator, ckpt, p ++ "mlp.up_proj.weight", .{i}, .bf16, &.{ intermediate, hidden }),
            .down_proj = try getNamed(allocator, ckpt, p ++ "mlp.down_proj.weight", .{i}, .bf16, &.{ hidden, intermediate }),
            .mixer = undefined,
        };
        if (i % 4 != 3) {
            block.mixer = .{ .delta = .{
                .in_proj_qkv = try getNamed(allocator, ckpt, p ++ "linear_attn.in_proj_qkv.weight", .{i}, .bf16, &.{ conv_dim, hidden }),
                .in_proj_z = try getNamed(allocator, ckpt, p ++ "linear_attn.in_proj_z.weight", .{i}, .bf16, &.{ linear_heads_v * linear_dim, hidden }),
                .in_proj_a = try padded64(device, try getNamed(allocator, ckpt, p ++ "linear_attn.in_proj_a.weight", .{i}, .bf16, &.{ linear_heads_v, hidden })),
                .in_proj_b = try padded64(device, try getNamed(allocator, ckpt, p ++ "linear_attn.in_proj_b.weight", .{i}, .bf16, &.{ linear_heads_v, hidden })),
                .out_proj = try getNamed(allocator, ckpt, p ++ "linear_attn.out_proj.weight", .{i}, .bf16, &.{ hidden, linear_heads_v * linear_dim }),
                .conv = try getNamed(allocator, ckpt, p ++ "linear_attn.conv1d.weight", .{i}, .bf16, &.{ conv_dim, 1, conv_taps }),
                .norm = try getNamed(allocator, ckpt, p ++ "linear_attn.norm.weight", .{i}, .f32, &.{linear_dim}),
                .a_log = try getNamed(allocator, ckpt, p ++ "linear_attn.A_log", .{i}, .f32, &.{linear_heads_v}),
                .dt_bias = try getNamed(allocator, ckpt, p ++ "linear_attn.dt_bias", .{i}, .bf16, &.{linear_heads_v}),
            } };
        } else {
            block.mixer = .{ .attention = .{
                .q_proj = try getNamed(allocator, ckpt, p ++ "self_attn.q_proj.weight", .{i}, .bf16, &.{ 2 * query_heads * head_dim, hidden }),
                .k_proj = try getNamed(allocator, ckpt, p ++ "self_attn.k_proj.weight", .{i}, .bf16, &.{ kv_heads * head_dim, hidden }),
                .v_proj = try getNamed(allocator, ckpt, p ++ "self_attn.v_proj.weight", .{i}, .bf16, &.{ kv_heads * head_dim, hidden }),
                .o_proj = try getNamed(allocator, ckpt, p ++ "self_attn.o_proj.weight", .{i}, .bf16, &.{ hidden, query_heads * head_dim }),
                .q_norm = try getNamed(allocator, ckpt, p ++ "self_attn.q_norm.weight", .{i}, .bf16, &.{head_dim}),
                .k_norm = try getNamed(allocator, ckpt, p ++ "self_attn.k_norm.weight", .{i}, .bf16, &.{head_dim}),
            } };
        }
    }
    return w;
}
