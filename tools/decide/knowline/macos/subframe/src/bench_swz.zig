const std = @import("std");
const metal = @import("metal.zig");

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}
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
fn swizzle(M: usize, N: usize) struct { bm: usize, bn: usize, nb: usize, grid: usize } {
    const m_tiles = M / 64;
    const n_tiles = N / 64;
    var bm: usize = undefined;
    if (m_tiles <= 8) bm = m_tiles else {
        const d = largestDivisorLE(m_tiles, 8);
        bm = if (d == 1) 8 else d;
    }
    var bn: usize = undefined;
    if (n_tiles <= 8) bn = n_tiles else {
        const d = largestDivisorLE(n_tiles, 8);
        bn = if (d == 1) 8 else d;
    }
    const mb = ceilDiv(m_tiles, bm);
    const nb = ceilDiv(n_tiles, bn);
    return .{ .bm = bm, .bn = bn, .nb = nb, .grid = (mb * bm) * (nb * bn) };
}

pub fn main() !void {
    const device = try metal.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib_simple = try device.libraryFromFile("/tmp/mpp_bench.metallib");
    defer lib_simple.deinit();
    const lib_swz = try device.libraryFromFile("/tmp/knowline.metallib");
    defer lib_swz.deinit();
    const pipe_simple = try metal.Pipeline.init(device, lib_simple, "g_bf16_64x64_sg4");
    defer pipe_simple.deinit();
    const pipe_swz = try metal.Pipeline.init(device, lib_swz, "gemm_nt_bf16");
    defer pipe_swz.deinit();
    const shapes = [_][3]usize{ .{ 2048, 9216, 2560 }, .{ 576, 9216, 2560 }, .{ 2048, 2560, 9216 }, .{ 576, 2560, 9216 }, .{ 2048, 8192, 2560 }, .{ 576, 8192, 2560 } };
    for (shapes) |s| {
        const M = s[0];
        const N = s[1];
        const K = s[2];
        const A = try device.buffer(M * K * 2, metal.ResourceOptions.shared);
        defer A.deinit();
        const W = try device.buffer(N * K * 2, metal.ResourceOptions.shared);
        defer W.deinit();
        const C = try device.buffer(M * N * 2, metal.ResourceOptions.shared);
        defer C.deinit();
        @memset(A.slice(u8, M * K * 2), 0x3f);
        @memset(W.slice(u8, N * K * 2), 0x3f);
        const mU: u32 = @intCast(M);
        const nU: u32 = @intCast(N);
        const kU: u32 = @intCast(K);
        const mt: u32 = @intCast(M / 64);
        const nt: u32 = @intCast(N / 64);
        const sw = swizzle(M, N);
        const bmU: u32 = @intCast(sw.bm);
        const bnU: u32 = @intCast(sw.bn);
        const nbU: u32 = @intCast(sw.nb);
        var bestSimple: f64 = 1e9;
        var bestSwz: f64 = 1e9;
        for (0..6) |run| {
            {
                const pool = metal.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(pipe_simple);
                e.setBuffer(A, 0, 0);
                e.setBuffer(W, 0, 1);
                e.setBuffer(C, 0, 2);
                e.setBytes(u32, &mU, 3);
                e.setBytes(u32, &nU, 4);
                e.setBytes(u32, &kU, 5);
                e.setBytes(u32, &mt, 6);
                e.dispatchThreadgroups(metal.Size.of((N / 64) * (M / 64), 1, 1), metal.Size.of(128, 1, 1));
                e.endEncoding();
                cb.commit();
                cb.wait();
                const gpu = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                if (run >= 2 and gpu > 0) bestSimple = @min(bestSimple, gpu);
            }
            {
                const pool = metal.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(pipe_swz);
                e.setBuffer(A, 0, 0);
                e.setBuffer(W, 0, 1);
                e.setBuffer(C, 0, 2);
                e.setBytes(u32, &mU, 3);
                e.setBytes(u32, &nU, 4);
                e.setBytes(u32, &kU, 5);
                e.setBytes(u32, &mt, 6);
                e.setBytes(u32, &nt, 7);
                e.setBytes(u32, &bmU, 8);
                e.setBytes(u32, &bnU, 9);
                e.setBytes(u32, &nbU, 10);
                e.dispatchThreadgroups(metal.Size.of(sw.grid, 1, 1), metal.Size.of(128, 1, 1));
                e.endEncoding();
                cb.commit();
                cb.wait();
                const gpu = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
                if (run >= 2 and gpu > 0) bestSwz = @min(bestSwz, gpu);
            }
        }
        const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
        std.debug.print("M={d: <5} N={d: <5} K={d: <5} simple {d:.3}ms ({d:.1} TF)  swz {d:.3}ms ({d:.1} TF)\n", .{ M, N, K, bestSimple, flops / (bestSimple * 1e-3) / 1e12, bestSwz, flops / (bestSwz * 1e-3) / 1e12 });
    }
}
