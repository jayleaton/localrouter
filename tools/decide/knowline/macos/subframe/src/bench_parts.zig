const std = @import("std");
const metal = @import("metal.zig");
const kernels = @import("kernels.zig");

const Ctx = struct {
    kn: kernels.Kernels,
    qn: metal.Buffer,
    knb: metal.Buffer,
    v: metal.Buffer,
    g: metal.Buffer,
    beta: metal.Buffer,
    state: metal.Buffer,
    y: metal.Buffer,
    z: metal.Buffer,
    out: metal.Buffer,
    weight: metal.Buffer,
    qkv: metal.Buffer,
    conv: metal.Buffer,
    conv_state: metal.Buffer,
    conv_w: metal.Buffer,
    a: metal.Buffer,
    b: metal.Buffer,
    dt: metal.Buffer,
    alog: metal.Buffer,
    x: metal.Buffer,
    h: metal.Buffer,
    proj: metal.Buffer,
    nw: metal.Buffer,
    gate: metal.Buffer,
    up: metal.Buffer,
    act: metal.Buffer,
    attn_q: metal.Buffer,
    attn_gate: metal.Buffer,
    attn_A: metal.Buffer,
    attn_G: metal.Buffer,
    scores: metal.Buffer,
    P: metal.Buffer,
    attn_f32: metal.Buffer,
    attn_out: metal.Buffer,
    kv: metal.Buffer,
    positions: metal.Buffer,
    lm_in: metal.Buffer,
    lm_logits: metal.Buffer,
    embed: metal.Buffer,
    W_mlp: metal.Buffer,
    W_down: metal.Buffer,
};

fn timeGpu(queue: metal.Queue, comptime label: []const u8, ctx: *Ctx, comptime f: fn (*Ctx, metal.ComputeEncoder) void, runs: usize) !void {
    var best: f64 = 1e9;
    for (0..runs) |r| {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        f(ctx, e);
        e.endEncoding();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| std.debug.print("{s}: failure {s}\n", .{ label, msg });
        const gpu = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
        if (r >= 2 and gpu > 0) best = @min(best, gpu);
    }
    std.debug.print("{s: <28} {d:.3} ms\n", .{ label, best });
}

fn gdnChain2048(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gdnChain(e, c.kn.gdn_chain, c.qn, c.knb, c.v, c.g, c.beta, c.state, 0, c.y, 2048);
}
fn gdnChain576(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gdnChain(e, c.kn.gdn_chain, c.qn, c.knb, c.v, c.g, c.beta, c.state, 0, c.y, 576);
}
fn convSilu2048(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.convSilu(e, c.kn.conv_silu, c.qkv, c.conv_state, 0, c.conv_w, 0, c.conv, 2048);
}
fn splitNorm2048(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gdnSplitNorm(e, c.kn.gdn_split_norm, c.conv, c.qn, c.knb, 2048);
}
fn normGate2048(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gdnNormGate(e, c.kn.gdn_norm_gate, c.y, c.z, c.weight, 0, c.out, 2048);
}
fn softmax1024(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.attnSoftmax(e, c.kn.attn_softmax, c.scores, c.P, 1024, 256, 1024, 2048);
}
fn gather1024(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gatherQSub(e, c.kn.gather_q_sub, c.attn_q, c.attn_gate, c.attn_A, c.attn_G, 0, 256, 1024, 0);
}
fn gateOut1024(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.attnGateOut(e, c.kn.attn_gate_out, c.attn_f32, c.attn_G, c.attn_out, 0, 256, 1024, 0);
}
fn qkt(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gemmNT(e, c.kn.gemm_nt_f32, c.attn_A, 0, c.kv, 0, c.scores, 0, 1024, 2048, 256);
}
fn pv(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gemmNN(e, c.kn.gemm_nn_f32, c.P, 0, c.kv, 0, c.attn_f32, 0, 1024, 256, 2048);
}
fn rmsAdd2048(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.rmsnormAdd(e, c.kn.rmsnorm_add, c.h, 0, c.proj, 0, c.nw, 0, c.x, 0, 1e-6, 2560, 2048);
}
fn silu2048(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.siluMul(e, c.kn.silu_mul, c.gate, c.up, c.act, 2048 * 9216);
}
fn gemmGate(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gemmNT(e, c.kn.gemm_nt_bf16, c.x, 0, c.W_mlp, 0, c.gate, 0, 2048, 9216, 2560);
}
fn gemmDown(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gemmNT(e, c.kn.gemm_nt_bf16, c.act, 0, c.W_down, 0, c.proj, 0, 2048, 2560, 9216);
}
fn lmHead(c: *Ctx, e: metal.ComputeEncoder) void {
    kernels.gemmNT(e, c.kn.gemm_nt_bf16, c.lm_in, 0, c.embed, 0, c.lm_logits, 0, 64, 248320, 2560);
}

pub fn main() !void {
    const device = try metal.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const shared = metal.ResourceOptions.shared;
    const rows: usize = 2048;
    var c = Ctx{
        .kn = try kernels.Kernels.load(device),
        .qn = try device.buffer(rows * 2048 * 2, shared),
        .knb = try device.buffer(rows * 2048 * 2, shared),
        .v = try device.buffer(rows * 4096 * 2, shared),
        .g = try device.buffer(rows * 32 * 4, shared),
        .beta = try device.buffer(rows * 32 * 4, shared),
        .state = try device.buffer(32 * 128 * 128 * 4, shared),
        .y = try device.buffer(rows * 4096 * 2, shared),
        .z = try device.buffer(rows * 4096 * 2, shared),
        .out = try device.buffer(rows * 4096 * 2, shared),
        .weight = try device.buffer(128 * 4, shared),
        .qkv = try device.buffer(rows * 8192 * 2, shared),
        .conv = try device.buffer(rows * 8192 * 2, shared),
        .conv_state = try device.buffer(3 * 8192 * 2, shared),
        .conv_w = try device.buffer(8192 * 4 * 2, shared),
        .a = try device.buffer(rows * 64 * 2, shared),
        .b = try device.buffer(rows * 64 * 2, shared),
        .dt = try device.buffer(32 * 2, shared),
        .alog = try device.buffer(32 * 4, shared),
        .x = try device.buffer(rows * 2560 * 2, shared),
        .h = try device.buffer(rows * 2560 * 2, shared),
        .proj = try device.buffer(rows * 2560 * 2, shared),
        .nw = try device.buffer(2560 * 2, shared),
        .gate = try device.buffer(rows * 9216 * 2, shared),
        .up = try device.buffer(rows * 9216 * 2, shared),
        .act = try device.buffer(rows * 9216 * 2, shared),
        .attn_q = try device.buffer(rows * 4096 * 2, shared),
        .attn_gate = try device.buffer(rows * 4096 * 2, shared),
        .attn_A = try device.buffer(1024 * 256 * 2, shared),
        .attn_G = try device.buffer(1024 * 256 * 2, shared),
        .scores = try device.buffer(1024 * 2048 * 4, shared),
        .P = try device.buffer(1024 * 2048 * 4, shared),
        .attn_f32 = try device.buffer(1024 * 256 * 4, shared),
        .attn_out = try device.buffer(rows * 4096 * 2, shared),
        .kv = try device.buffer(8 * 2 * 4 * 2048 * 256 * 2, shared),
        .positions = try device.buffer(rows * 4, shared),
        .lm_in = try device.buffer(64 * 2560 * 2, shared),
        .lm_logits = try device.buffer(64 * 248320 * 2, shared),
        .embed = try device.buffer(248320 * 2560 * 2, shared),
        .W_mlp = try device.buffer(9216 * 2560 * 2, shared),
        .W_down = try device.buffer(2560 * 9216 * 2, shared),
    };
    defer {
        inline for (@typeInfo(Ctx).@"struct".field_names) |name| {
            if (comptime std.mem.eql(u8, name, "kn")) {
                c.kn.deinit();
            } else {
                @field(c, name).deinit();
            }
        }
    }
    try timeGpu(queue, "gdn_chain rows=2048", &c, gdnChain2048, 8);
    try timeGpu(queue, "gdn_chain rows=576", &c, gdnChain576, 8);
    try timeGpu(queue, "conv_silu rows=2048", &c, convSilu2048, 8);
    try timeGpu(queue, "gdn_split_norm rows=2048", &c, splitNorm2048, 8);
    try timeGpu(queue, "gdn_norm_gate rows=2048", &c, normGate2048, 8);
    try timeGpu(queue, "attn_softmax 1024x2048", &c, softmax1024, 8);
    try timeGpu(queue, "gather_q_sub 1024", &c, gather1024, 8);
    try timeGpu(queue, "attn_gate_out 1024", &c, gateOut1024, 8);
    try timeGpu(queue, "QK^T 1024x2048x256", &c, qkt, 8);
    try timeGpu(queue, "PV 1024x256x2048", &c, pv, 8);
    try timeGpu(queue, "rmsnorm_add rows=2048", &c, rmsAdd2048, 8);
    try timeGpu(queue, "silu_mul rows=2048", &c, silu2048, 8);
    try timeGpu(queue, "gemm gate 2048x9216x2560", &c, gemmGate, 8);
    try timeGpu(queue, "gemm down 2048x2560x9216", &c, gemmDown, 8);
    try timeGpu(queue, "lm_head 64x248320x2560", &c, lmHead, 8);
}
