const std = @import("std");
const metal = @import("metal.zig");

fn timeGpu(queue: metal.Queue, label: []const u8, pipe: metal.Pipeline, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, beta: metal.Buffer, state: metal.Buffer, y: metal.Buffer, rows: u32, grid: metal.Size, tpt: metal.Size) !void {
    var best: f64 = 1e9;
    for (0..8) |r| {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipe);
        e.setBuffer(q, 0, 0);
        e.setBuffer(k, 0, 1);
        e.setBuffer(v, 0, 2);
        e.setBuffer(g, 0, 3);
        e.setBuffer(beta, 0, 4);
        e.setBuffer(state, 0, 5);
        e.setBuffer(y, 0, 6);
        e.setBytes(u32, &rows, 7);
        e.dispatchThreadgroups(grid, tpt);
        e.endEncoding();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| std.debug.print("{s}: failure {s}\n", .{ label, msg });
        const gpu = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
        if (r >= 2 and gpu > 0) best = @min(best, gpu);
    }
    std.debug.print("{s: <24} rows={d: <5} {d:.3} ms\n", .{ label, rows, best });
}

pub fn main() !void {
    const device = try metal.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try device.libraryFromFile("/tmp/gdn_test.metallib");
    defer lib.deinit();
    const shared = metal.ResourceOptions.shared;
    const rows: usize = 2048;
    const q = try device.buffer(rows * 2048 * 2, shared);
    defer q.deinit();
    const k = try device.buffer(rows * 2048 * 2, shared);
    defer k.deinit();
    const v = try device.buffer(rows * 4096 * 2, shared);
    defer v.deinit();
    const g = try device.buffer(rows * 32 * 4, shared);
    defer g.deinit();
    const beta = try device.buffer(rows * 32 * 4, shared);
    defer beta.deinit();
    const state = try device.buffer(32 * 128 * 128 * 4, shared);
    defer state.deinit();
    const y = try device.buffer(rows * 4096 * 2, shared);
    defer y.deinit();
    const cases = [_]struct { name: []const u8, grid: metal.Size, tpt: metal.Size }{
        .{ .name = "gdn_chain_simd", .grid = metal.Size.of(1, 128, 32), .tpt = metal.Size.of(32, 1, 1) },
        .{ .name = "gdn_chain_sg4", .grid = metal.Size.of(1, 32, 32), .tpt = metal.Size.of(128, 1, 1) },
        .{ .name = "gdn_chain_sg8", .grid = metal.Size.of(1, 16, 32), .tpt = metal.Size.of(256, 1, 1) },
        .{ .name = "gdn_chain_xtree", .grid = metal.Size.of(1, 128, 32), .tpt = metal.Size.of(32, 1, 1) },
    };
    for (cases) |c| {
        const pipe = try metal.Pipeline.init(device, lib, c.name);
        defer pipe.deinit();
        try timeGpu(queue, c.name, pipe, q, k, v, g, beta, state, y, 2048, c.grid, c.tpt);
        try timeGpu(queue, c.name, pipe, q, k, v, g, beta, state, y, 576, c.grid, c.tpt);
    }
}
