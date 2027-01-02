const std = @import("std");
const metal = @import("metal.zig");

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

const Case = struct { name: []const u8, tm: usize, tn: usize, tpt: usize, elem: usize };

pub fn main() !void {
    const device = try metal.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try device.libraryFromFile("/tmp/mpp_bench.metallib");
    defer lib.deinit();
    const M: usize = 512;
    const N: usize = 9216;
    const K: usize = 2560;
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
    const cases = [_]Case{
        .{ .name = "g_bf16_64x64_sg4", .tm = 64, .tn = 64, .tpt = 128, .elem = 2 },
        .{ .name = "g_bf16_64x64_sg4_relaxed", .tm = 64, .tn = 64, .tpt = 128, .elem = 2 },
        .{ .name = "g_bf16_32x32_sg1", .tm = 32, .tn = 32, .tpt = 32, .elem = 2 },
        .{ .name = "g_bf16_64x32_sg4", .tm = 64, .tn = 32, .tpt = 128, .elem = 2 },
        .{ .name = "g_bf16_64x64_sg8", .tm = 64, .tn = 64, .tpt = 256, .elem = 2 },
        .{ .name = "g_bf16_128x64_sg4", .tm = 128, .tn = 64, .tpt = 128, .elem = 2 },
        .{ .name = "g_bf16_128x128_sg4", .tm = 128, .tn = 128, .tpt = 128, .elem = 2 },
        .{ .name = "g_fp16_64x64_sg4", .tm = 64, .tn = 64, .tpt = 128, .elem = 2 },
        .{ .name = "g_fp32_64x64_sg4", .tm = 64, .tn = 64, .tpt = 128, .elem = 4 },
    };
    for (cases) |c| {
        const pipe = metal.Pipeline.init(device, lib, c.name) catch |e| {
            std.debug.print("{s}: init failed {s}\n", .{ c.name, @errorName(e) });
            continue;
        };
        defer pipe.deinit();
        const mt: u32 = @intCast(M / c.tm);
        const tiles: usize = (N / c.tn) * (M / c.tm);
        var best: f64 = 1e9;
        var bestGpu: f64 = 1e9;
        for (0..8) |run| {
            const pool = metal.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const bl = cb.blit();
            bl.fill(C, 0, M * N * c.elem, 0);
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
            e.dispatchThreadgroups(metal.Size.of(tiles, 1, 1), metal.Size.of(c.tpt, 1, 1));
            e.endEncoding();
            const t0 = nowMs();
            cb.commit();
            cb.wait();
            const ms = nowMs() - t0;
            const gpuMs = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
            if (cb.failure()) |msg| std.debug.print("{s}: failure {s}\n", .{ c.name, msg });
            if (run >= 3) {
                best = @min(best, ms);
                if (gpuMs > 0) bestGpu = @min(bestGpu, gpuMs);
            }
        }
        const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
        std.debug.print("{s: <28} wall {d:.3} ms ({d:.1} TF)  gpu {d:.3} ms ({d:.1} TF)\n", .{ c.name, best, flops / (best * 1e-3) / 1e12, bestGpu, flops / (bestGpu * 1e-3) / 1e12 });
    }
}
