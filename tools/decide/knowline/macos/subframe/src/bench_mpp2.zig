const std = @import("std");
const metal = @import("metal.zig");

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

fn runCase(device: metal.Device, queue: metal.Queue, lib: metal.Library, name: []const u8, tm: usize, tn: usize, tpt: usize, M: usize, N: usize, K: usize) !void {
    const pipe = try metal.Pipeline.init(device, lib, name);
    defer pipe.deinit();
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
    const mt: u32 = @intCast(M / tm);
    const tiles: usize = (N / tn) * (M / tm);
    var bestGpu: f64 = 1e9;
    var bestWall: f64 = 1e9;
    for (0..8) |run| {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const bl = cb.blit();
        bl.fill(C, 0, M * N * 2, 0);
        bl.endEncoding();
        const e = cb.compute(.serial);
        e.setPipeline(pipe);
        e.setBuffer(A, 0, 0);
        e.setBuffer(W, 0, 1);
        e.setBuffer(C, 0, 2);
        e.setBytes(u32, &mU, 3);
        e.setBytes(u32, &nU, 4);
        e.setBytes(u32, &kU, 5);
        e.setBytes(u32, &mt, 6);
        e.dispatchThreadgroups(metal.Size.of(tiles, 1, 1), metal.Size.of(tpt, 1, 1));
        e.endEncoding();
        const t0 = nowMs();
        cb.commit();
        cb.wait();
        const wall = nowMs() - t0;
        const gpu = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
        if (cb.failure()) |msg| std.debug.print("{s} M={d} N={d} K={d}: failure {s}\n", .{ name, M, N, K, msg });
        if (run >= 3) {
            bestWall = @min(bestWall, wall);
            if (gpu > 0) bestGpu = @min(bestGpu, gpu);
        }
    }
    const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
    std.debug.print("{s: <24} M={d: <5} N={d: <5} K={d: <5} wall {d:.3} ms ({d:.1} TF)  gpu {d:.3} ms ({d:.1} TF)\n", .{ name, M, N, K, bestWall, flops / (bestWall * 1e-3) / 1e12, bestGpu, flops / (bestGpu * 1e-3) / 1e12 });
}

pub fn main() !void {
    const device = try metal.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try device.libraryFromFile("/tmp/mpp_bench.metallib");
    defer lib.deinit();
    try runCase(device, queue, lib, "g_bf16_64x64_sg4", 64, 64, 128, 4096, 4096, 4096);
    try runCase(device, queue, lib, "g_bf16_32x32_sg1", 32, 32, 32, 4096, 4096, 4096);
    try runCase(device, queue, lib, "g_bf16_64x64_sg4", 64, 64, 128, 1024, 9216, 2560);
    try runCase(device, queue, lib, "g_bf16_32x32_sg1", 32, 32, 32, 1024, 9216, 2560);
    try runCase(device, queue, lib, "g_bf16_64x64_sg4", 64, 64, 128, 512, 9216, 2560);
    try runCase(device, queue, lib, "g_bf16_32x32_sg1", 32, 32, 32, 512, 9216, 2560);
    try runCase(device, queue, lib, "g_bf16_64x64_sg4", 64, 64, 128, 128, 9216, 2560);
    try runCase(device, queue, lib, "g_bf16_64x64_sg4", 64, 64, 128, 64, 9216, 2560);
}
