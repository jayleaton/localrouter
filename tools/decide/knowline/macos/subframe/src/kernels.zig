//! Metal pipeline loading and dispatch helpers for the KnowLine core.
const std = @import("std");
const metal = @import("metal.zig");
const metallib = @import("knowline_metallib");

pub const Kernels = struct {
    gemm_nt_bf16: metal.Pipeline,
    gemm_nt_f32: metal.Pipeline,
    gemm_nn_f32: metal.Pipeline,
    embed: metal.Pipeline,
    rmsnorm: metal.Pipeline,
    rmsnorm_add: metal.Pipeline,
    conv_silu: metal.Pipeline,
    conv_update: metal.Pipeline,
    gdn_split_norm: metal.Pipeline,
    gdn_v_copy: metal.Pipeline,
    gdn_gate: metal.Pipeline,
    gdn_chain: metal.Pipeline,
    gdn_norm_gate: metal.Pipeline,
    attn_prep_q: metal.Pipeline,
    attn_prep_kv: metal.Pipeline,
    gather_q_sub: metal.Pipeline,
    attn_softmax: metal.Pipeline,
    attn_gate_out: metal.Pipeline,
    attn_decode: metal.Pipeline,
    silu_mul: metal.Pipeline,
    copy_rows: metal.Pipeline,

    pub fn load(device: metal.Device) !Kernels {
        const lib = try device.libraryFromBytes(metallib.bytes);
        defer lib.deinit();
        return .{
            .gemm_nt_bf16 = try metal.Pipeline.init(device, lib, "gemm_nt_bf16"),
            .gemm_nt_f32 = try metal.Pipeline.init(device, lib, "gemm_nt_f32"),
            .gemm_nn_f32 = try metal.Pipeline.init(device, lib, "gemm_nn_f32"),
            .embed = try metal.Pipeline.init(device, lib, "embed_bf16"),
            .rmsnorm = try metal.Pipeline.init(device, lib, "rmsnorm"),
            .rmsnorm_add = try metal.Pipeline.init(device, lib, "rmsnorm_add"),
            .conv_silu = try metal.Pipeline.init(device, lib, "conv_silu"),
            .conv_update = try metal.Pipeline.init(device, lib, "conv_update"),
            .gdn_split_norm = try metal.Pipeline.init(device, lib, "gdn_split_norm"),
            .gdn_v_copy = try metal.Pipeline.init(device, lib, "gdn_v_copy"),
            .gdn_gate = try metal.Pipeline.init(device, lib, "gdn_gate"),
            .gdn_chain = try metal.Pipeline.init(device, lib, "gdn_chain"),
            .gdn_norm_gate = try metal.Pipeline.init(device, lib, "gdn_norm_gate"),
            .attn_prep_q = try metal.Pipeline.init(device, lib, "attn_prep_q"),
            .attn_prep_kv = try metal.Pipeline.init(device, lib, "attn_prep_kv"),
            .gather_q_sub = try metal.Pipeline.init(device, lib, "gather_q_sub"),
            .attn_softmax = try metal.Pipeline.init(device, lib, "attn_softmax"),
            .attn_gate_out = try metal.Pipeline.init(device, lib, "attn_gate_out"),
            .attn_decode = try metal.Pipeline.init(device, lib, "attn_decode"),
            .silu_mul = try metal.Pipeline.init(device, lib, "silu_mul"),
            .copy_rows = try metal.Pipeline.init(device, lib, "copy_rows"),
        };
    }

    pub fn deinit(self: *Kernels) void {
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| @field(self, name).deinit();
    }
};

fn ceilDiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

fn largestDivisorLE(x: usize, limit: usize) usize {
    var d: usize = @min(x, limit);
    while (d > 1) : (d -= 1) {
        if (x % d == 0) return d;
    }
    return 1;
}

const Swizzle = struct { bm: usize, bn: usize, nb: usize, grid: usize };

fn swizzle(M: usize, N: usize) Swizzle {
    const m_tiles = M / 64;
    const n_tiles = N / 64;
    var bm: usize = undefined;
    if (m_tiles <= 8) {
        bm = m_tiles;
    } else {
        const d = largestDivisorLE(m_tiles, 8);
        bm = if (d == 1) 8 else d;
    }
    var bn: usize = undefined;
    if (n_tiles <= 8) {
        bn = n_tiles;
    } else {
        const d = largestDivisorLE(n_tiles, 8);
        bn = if (d == 1) 8 else d;
    }
    const mb = ceilDiv(m_tiles, bm);
    const nb = ceilDiv(n_tiles, bn);
    return .{ .bm = bm, .bn = bn, .nb = nb, .grid = (mb * bm) * (nb * bn) };
}

fn dispatchGemm(e: metal.ComputeEncoder, p: metal.Pipeline, a: metal.Buffer, a_off: usize, w: metal.Buffer, w_off: usize, c: metal.Buffer, c_off: usize, M: usize, N: usize, K: usize) void {
    std.debug.assert(M % 64 == 0 and N % 64 == 0 and K % 64 == 0);
    const m_tiles: u32 = @intCast(M / 64);
    const n_tiles: u32 = @intCast(N / 64);
    const sw = swizzle(M, N);
    const bmU: u32 = @intCast(sw.bm);
    const bnU: u32 = @intCast(sw.bn);
    const nbU: u32 = @intCast(sw.nb);
    const mU: u32 = @intCast(M);
    const nU: u32 = @intCast(N);
    const kU: u32 = @intCast(K);
    e.setPipeline(p);
    e.setBuffer(a, a_off, 0);
    e.setBuffer(w, w_off, 1);
    e.setBuffer(c, c_off, 2);
    e.setBytes(u32, &mU, 3);
    e.setBytes(u32, &nU, 4);
    e.setBytes(u32, &kU, 5);
    e.setBytes(u32, &m_tiles, 6);
    e.setBytes(u32, &n_tiles, 7);
    e.setBytes(u32, &bmU, 8);
    e.setBytes(u32, &bnU, 9);
    e.setBytes(u32, &nbU, 10);
    e.dispatchThreadgroups(metal.Size.of(sw.grid, 1, 1), metal.Size.of(128, 1, 1));
}

pub fn gemmNT(e: metal.ComputeEncoder, p: metal.Pipeline, a: metal.Buffer, a_off: usize, w: metal.Buffer, w_off: usize, c: metal.Buffer, c_off: usize, M: usize, N: usize, K: usize) void {
    dispatchGemm(e, p, a, a_off, w, w_off, c, c_off, M, N, K);
}

pub fn gemmNN(e: metal.ComputeEncoder, p: metal.Pipeline, a: metal.Buffer, a_off: usize, b: metal.Buffer, b_off: usize, c: metal.Buffer, c_off: usize, M: usize, N: usize, K: usize) void {
    dispatchGemm(e, p, a, a_off, b, b_off, c, c_off, M, N, K);
}

pub fn embed(e: metal.ComputeEncoder, p: metal.Pipeline, ids: metal.Buffer, table: metal.Buffer, table_off: usize, out: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    const total = rows * 2560;
    e.setPipeline(p);
    e.setBuffer(ids, 0, 0);
    e.setBuffer(table, table_off, 1);
    e.setBuffer(out, 0, 2);
    e.setBytes(u32, &rowsU, 3);
    e.dispatchThreadgroups(metal.Size.of(ceilDiv(total, 256), 1, 1), metal.Size.of(256, 1, 1));
}

pub fn rmsnorm(e: metal.ComputeEncoder, p: metal.Pipeline, x: metal.Buffer, x_off: usize, w: metal.Buffer, w_off: usize, out: metal.Buffer, out_off: usize, eps: f32, width: usize, rows: usize) void {
    const epsV = eps;
    const widthU: u32 = @intCast(width);
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(x, x_off, 0);
    e.setBuffer(w, w_off, 1);
    e.setBuffer(out, out_off, 2);
    e.setBytes(f32, &epsV, 3);
    e.setBytes(u32, &widthU, 4);
    e.setBytes(u32, &rowsU, 5);
    e.dispatchThreadgroups(metal.Size.of(rows, 1, 1), metal.Size.of(256, 1, 1));
}

pub fn rmsnormAdd(e: metal.ComputeEncoder, p: metal.Pipeline, h: metal.Buffer, h_off: usize, r: metal.Buffer, r_off: usize, w: metal.Buffer, w_off: usize, out: metal.Buffer, out_off: usize, eps: f32, width: usize, rows: usize) void {
    const epsV = eps;
    const widthU: u32 = @intCast(width);
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(h, h_off, 0);
    e.setBuffer(r, r_off, 1);
    e.setBuffer(w, w_off, 2);
    e.setBuffer(out, out_off, 3);
    e.setBytes(f32, &epsV, 4);
    e.setBytes(u32, &widthU, 5);
    e.setBytes(u32, &rowsU, 6);
    e.dispatchThreadgroups(metal.Size.of(rows, 1, 1), metal.Size.of(256, 1, 1));
}

pub fn convSilu(e: metal.ComputeEncoder, p: metal.Pipeline, qkv: metal.Buffer, state: metal.Buffer, state_off: usize, cw: metal.Buffer, cw_off: usize, out: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(qkv, 0, 0);
    e.setBuffer(state, state_off, 1);
    e.setBuffer(cw, cw_off, 2);
    e.setBuffer(out, 0, 3);
    e.setBytes(u32, &rowsU, 4);
    e.dispatchThreadgroups(metal.Size.of(32, rows, 1), metal.Size.of(256, 1, 1));
}

pub fn convUpdate(e: metal.ComputeEncoder, p: metal.Pipeline, qkv: metal.Buffer, state: metal.Buffer, state_off: usize, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(qkv, 0, 0);
    e.setBuffer(state, state_off, 1);
    e.setBytes(u32, &rowsU, 2);
    e.dispatchThreadgroups(metal.Size.of(32, 1, 1), metal.Size.of(256, 1, 1));
}

pub fn gdnSplitNorm(e: metal.ComputeEncoder, p: metal.Pipeline, conv: metal.Buffer, qn: metal.Buffer, kn: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(conv, 0, 0);
    e.setBuffer(qn, 0, 1);
    e.setBuffer(kn, 0, 2);
    e.setBytes(u32, &rowsU, 3);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 16), metal.Size.of(32, 1, 1));
}

pub fn gdnVCopy(e: metal.ComputeEncoder, p: metal.Pipeline, conv: metal.Buffer, v: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(conv, 0, 0);
    e.setBuffer(v, 0, 1);
    e.setBytes(u32, &rowsU, 2);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 32), metal.Size.of(32, 1, 1));
}

pub fn gdnGate(e: metal.ComputeEncoder, p: metal.Pipeline, a: metal.Buffer, b: metal.Buffer, dt_bias: metal.Buffer, dt_off: usize, a_log: metal.Buffer, alog_off: usize, g: metal.Buffer, beta: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    const total = rows * 32;
    e.setPipeline(p);
    e.setBuffer(a, 0, 0);
    e.setBuffer(b, 0, 1);
    e.setBuffer(dt_bias, dt_off, 2);
    e.setBuffer(a_log, alog_off, 3);
    e.setBuffer(g, 0, 4);
    e.setBuffer(beta, 0, 5);
    e.setBytes(u32, &rowsU, 6);
    e.dispatchThreadgroups(metal.Size.of(ceilDiv(total, 256), 1, 1), metal.Size.of(256, 1, 1));
}

pub fn gdnChain(e: metal.ComputeEncoder, p: metal.Pipeline, qn: metal.Buffer, kn: metal.Buffer, v: metal.Buffer, g: metal.Buffer, beta: metal.Buffer, state: metal.Buffer, state_off: usize, y: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(qn, 0, 0);
    e.setBuffer(kn, 0, 1);
    e.setBuffer(v, 0, 2);
    e.setBuffer(g, 0, 3);
    e.setBuffer(beta, 0, 4);
    e.setBuffer(state, state_off, 5);
    e.setBuffer(y, 0, 6);
    e.setBytes(u32, &rowsU, 7);
    e.dispatchThreadgroups(metal.Size.of(1, 128, 32), metal.Size.of(32, 1, 1));
}

pub fn gdnNormGate(e: metal.ComputeEncoder, p: metal.Pipeline, y: metal.Buffer, z: metal.Buffer, weight: metal.Buffer, weight_off: usize, out: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(y, 0, 0);
    e.setBuffer(z, 0, 1);
    e.setBuffer(weight, weight_off, 2);
    e.setBuffer(out, 0, 3);
    e.setBytes(u32, &rowsU, 4);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 32), metal.Size.of(32, 1, 1));
}

pub fn attnPrepQ(e: metal.ComputeEncoder, p: metal.Pipeline, qraw: metal.Buffer, qnorm: metal.Buffer, qnorm_off: usize, positions: metal.Buffer, qout: metal.Buffer, gateout: metal.Buffer, rows: usize) void {
    const rowsU: u32 = @intCast(rows);
    e.setPipeline(p);
    e.setBuffer(qraw, 0, 0);
    e.setBuffer(qnorm, qnorm_off, 1);
    e.setBuffer(positions, 0, 2);
    e.setBuffer(qout, 0, 3);
    e.setBuffer(gateout, 0, 4);
    e.setBytes(u32, &rowsU, 5);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 16), metal.Size.of(32, 1, 1));
}

pub fn attnPrepKv(e: metal.ComputeEncoder, p: metal.Pipeline, kraw: metal.Buffer, vraw: metal.Buffer, knorm: metal.Buffer, knorm_off: usize, positions: metal.Buffer, kv: metal.Buffer, rows: usize, max_seq: usize, k_base: usize, v_base: usize) void {
    const rowsU: u32 = @intCast(rows);
    const maxU: u32 = @intCast(max_seq);
    const kb: u32 = @intCast(k_base);
    const vb: u32 = @intCast(v_base);
    e.setPipeline(p);
    e.setBuffer(kraw, 0, 0);
    e.setBuffer(vraw, 0, 1);
    e.setBuffer(knorm, knorm_off, 2);
    e.setBuffer(positions, 0, 3);
    e.setBuffer(kv, 0, 4);
    e.setBytes(u32, &rowsU, 5);
    e.setBytes(u32, &maxU, 6);
    e.setBytes(u32, &kb, 7);
    e.setBytes(u32, &vb, 8);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 4), metal.Size.of(32, 1, 1));
}

pub fn gatherQSub(e: metal.ComputeEncoder, p: metal.Pipeline, q: metal.Buffer, gate: metal.Buffer, A: metal.Buffer, G: metal.Buffer, r0: usize, sub_rows: usize, rows: usize, kh: usize) void {
    const r0U: u32 = @intCast(r0);
    const srU: u32 = @intCast(sub_rows);
    const rowsU: u32 = @intCast(rows);
    const khU: u32 = @intCast(kh);
    e.setPipeline(p);
    e.setBuffer(q, 0, 0);
    e.setBuffer(gate, 0, 1);
    e.setBuffer(A, 0, 2);
    e.setBuffer(G, 0, 3);
    e.setBytes(u32, &r0U, 4);
    e.setBytes(u32, &srU, 5);
    e.setBytes(u32, &rowsU, 6);
    e.setBytes(u32, &khU, 7);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 1), metal.Size.of(256, 1, 1));
}

pub fn attnSoftmax(e: metal.ComputeEncoder, p: metal.Pipeline, scores: metal.Buffer, P: metal.Buffer, pos0: usize, sub_rows: usize, rows: usize, maxpos: usize) void {
    const posU: u32 = @intCast(pos0);
    const srU: u32 = @intCast(sub_rows);
    const rowsU: u32 = @intCast(rows);
    const mpU: u32 = @intCast(maxpos);
    e.setPipeline(p);
    e.setBuffer(scores, 0, 0);
    e.setBuffer(P, 0, 1);
    e.setBytes(u32, &posU, 2);
    e.setBytes(u32, &srU, 3);
    e.setBytes(u32, &rowsU, 4);
    e.setBytes(u32, &mpU, 5);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 1), metal.Size.of(256, 1, 1));
}

pub fn attnGateOut(e: metal.ComputeEncoder, p: metal.Pipeline, attn: metal.Buffer, gate: metal.Buffer, out: metal.Buffer, r0: usize, sub_rows: usize, rows: usize, kh: usize) void {
    const r0U: u32 = @intCast(r0);
    const srU: u32 = @intCast(sub_rows);
    const rowsU: u32 = @intCast(rows);
    const khU: u32 = @intCast(kh);
    e.setPipeline(p);
    e.setBuffer(attn, 0, 0);
    e.setBuffer(gate, 0, 1);
    e.setBuffer(out, 0, 2);
    e.setBytes(u32, &r0U, 3);
    e.setBytes(u32, &srU, 4);
    e.setBytes(u32, &rowsU, 5);
    e.setBytes(u32, &khU, 6);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 1), metal.Size.of(256, 1, 1));
}

pub fn attnDecode(e: metal.ComputeEncoder, p: metal.Pipeline, q: metal.Buffer, gate: metal.Buffer, kv: metal.Buffer, positions: metal.Buffer, out: metal.Buffer, rows: usize, max_seq: usize, k_base: usize, v_base: usize) void {
    const rowsU: u32 = @intCast(rows);
    const maxU: u32 = @intCast(max_seq);
    const kb: u32 = @intCast(k_base);
    const vb: u32 = @intCast(v_base);
    e.setPipeline(p);
    e.setBuffer(q, 0, 0);
    e.setBuffer(gate, 0, 1);
    e.setBuffer(kv, 0, 2);
    e.setBuffer(positions, 0, 3);
    e.setBuffer(out, 0, 4);
    e.setBytes(u32, &rowsU, 5);
    e.setBytes(u32, &maxU, 6);
    e.setBytes(u32, &kb, 7);
    e.setBytes(u32, &vb, 8);
    e.dispatchThreadgroups(metal.Size.of(1, rows, 16), metal.Size.of(32, 1, 1));
}

pub fn siluMul(e: metal.ComputeEncoder, p: metal.Pipeline, gate: metal.Buffer, up: metal.Buffer, out: metal.Buffer, total: usize) void {
    const totalU: u32 = @intCast(total);
    e.setPipeline(p);
    e.setBuffer(gate, 0, 0);
    e.setBuffer(up, 0, 1);
    e.setBuffer(out, 0, 2);
    e.setBytes(u32, &totalU, 3);
    e.dispatchThreadgroups(metal.Size.of(ceilDiv(total, 256), 1, 1), metal.Size.of(256, 1, 1));
}

pub fn copyRows(e: metal.ComputeEncoder, p: metal.Pipeline, src: metal.Buffer, dst: metal.Buffer, src_row0: usize, count: usize, width: usize) void {
    const r0U: u32 = @intCast(src_row0);
    const cU: u32 = @intCast(count);
    const wU: u32 = @intCast(width);
    e.setPipeline(p);
    e.setBuffer(src, 0, 0);
    e.setBuffer(dst, 0, 1);
    e.setBytes(u32, &r0U, 2);
    e.setBytes(u32, &cU, 3);
    e.setBytes(u32, &wU, 4);
    e.dispatchThreadgroups(metal.Size.of(ceilDiv(count * width, 256), 1, 1), metal.Size.of(256, 1, 1));
}
