const std = @import("std");
const metal = @import("metal.zig");

const gemm_src =
    \\#include <metal_stdlib>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\kernel void gemm_nt_f32(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    device float* C [[buffer(2)]],
    \\    constant uint& M [[buffer(3)]],
    \\    constant uint& N [[buffer(4)]],
    \\    constant uint& K [[buffer(5)]],
    \\    constant uint& m_tiles [[buffer(6)]],
    \\    uint tid [[threadgroup_position_in_grid]]) {
    \\    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    \\    matmul2d<desc, execution_simdgroups<4>> op;
    \\    const uint n_tile = tid / m_tiles;
    \\    const uint m_tile = tid % m_tiles;
    \\    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)});
    \\    auto mW = tensor(W, dextents<int,2>{int(K), int(N)}, array<int,2>{1, int(K)});
    \\    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)});
    \\    auto tA = mA.slice(0, m_tile * 64);
    \\    auto mWt = mW.slice(0, n_tile * 64);
    \\    auto tC = mC.slice(n_tile * 64, m_tile * 64);
    \\    op.run(tA, mWt, tC);
    \\}
    \\kernel void gemm_nt_bf16(
    \\    const device bfloat* A [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    device bfloat* C [[buffer(2)]],
    \\    constant uint& M [[buffer(3)]],
    \\    constant uint& N [[buffer(4)]],
    \\    constant uint& K [[buffer(5)]],
    \\    constant uint& m_tiles [[buffer(6)]],
    \\    uint tid [[threadgroup_position_in_grid]]) {
    \\    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    \\    matmul2d<desc, execution_simdgroups<4>> op;
    \\    const uint n_tile = tid / m_tiles;
    \\    const uint m_tile = tid % m_tiles;
    \\    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)});
    \\    auto mW = tensor(W, dextents<int,2>{int(K), int(N)}, array<int,2>{1, int(K)});
    \\    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)});
    \\    auto tA = mA.slice(0, m_tile * 64);
    \\    auto mWt = mW.slice(0, n_tile * 64);
    \\    auto tC = mC.slice(n_tile * 64, m_tile * 64);
    \\    op.run(tA, mWt, tC);
    \\}
;

fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate(u >> 16);
}
fn bf16ToF32(bits: u16) f32 {
    const u: u32 = @as(u32, bits) << 16;
    return @bitCast(u);
}

pub fn main() !void {
    const device = try metal.Device.init();
    defer device.deinit();
    std.debug.print("device: {s} gen={d} maxWS={d} maxBuf={d}\n", .{ device.name(), device.generation(), device.maxWorkingSet(), device.maxBufferLength() });
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try device.libraryFromFile("/tmp/gemm_test.metallib");
    defer lib.deinit();
    const pipe_f32 = try metal.Pipeline.init(device, lib, "gemm_nt_f32");
    defer pipe_f32.deinit();
    const pipe_bf16 = try metal.Pipeline.init(device, lib, "gemm_nt_bf16");
    defer pipe_bf16.deinit();
    std.debug.print("pipeline maxThreads={d} simd={d}\n", .{ pipe_f32.maxThreads(), pipe_f32.simdWidth() });

    const M: usize = 64;
    const N: usize = 256;
    const K: usize = 128;
    const A = try device.buffer(M * K * 2, metal.ResourceOptions.shared);
    defer A.deinit();
    const W = try device.buffer(N * K * 2, metal.ResourceOptions.shared);
    defer W.deinit();
    const C = try device.buffer(M * N * 4, metal.ResourceOptions.shared);
    defer C.deinit();
    const Cb = try device.buffer(M * N * 2, metal.ResourceOptions.shared);
    defer Cb.deinit();
    // fill A[m,k] = (m%5)+1, W[n,k] = (n%3)+1
    const a = A.slice(u16, M * K);
    const w = W.slice(u16, N * K);
    for (0..M) |m| {
        for (0..K) |k| a[m * K + k] = bf16Bits(@floatFromInt((m % 5) + 1));
    }
    for (0..N) |n| {
        for (0..K) |k| w[n * K + k] = bf16Bits(@floatFromInt((n % 3) + 1));
    }
    // zero C
    {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const bl = cb.blit();
        bl.fill(C, 0, M * N * 4, 0);
        bl.fill(Cb, 0, M * N * 2, 0);
        bl.endEncoding();
        cb.commit();
        cb.wait();
    }
    const mU: u32 = @intCast(M);
    const nU: u32 = @intCast(N);
    const kU: u32 = @intCast(K);
    const mt: u32 = @intCast(M / 64);
    const tiles: usize = (N / 64) * (M / 64);
    {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipe_f32);
        e.setBuffer(A, 0, 0);
        e.setBuffer(W, 0, 1);
        e.setBuffer(C, 0, 2);
        e.setBytes(u32, &mU, 3);
        e.setBytes(u32, &nU, 4);
        e.setBytes(u32, &kU, 5);
        e.setBytes(u32, &mt, 6);
        e.dispatchThreadgroups(metal.Size.of(tiles, 1, 1), metal.Size.of(128, 1, 1));
        e.endEncoding();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| std.debug.print("f32 failure: {s}\n", .{msg});
    }
    {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipe_bf16);
        e.setBuffer(A, 0, 0);
        e.setBuffer(W, 0, 1);
        e.setBuffer(Cb, 0, 2);
        e.setBytes(u32, &mU, 3);
        e.setBytes(u32, &nU, 4);
        e.setBytes(u32, &kU, 5);
        e.setBytes(u32, &mt, 6);
        e.dispatchThreadgroups(metal.Size.of(tiles, 1, 1), metal.Size.of(128, 1, 1));
        e.endEncoding();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| std.debug.print("bf16 failure: {s}\n", .{msg});
    }
    const cf = C.slice(f32, M * N);
    const cbuf = Cb.slice(u16, M * N);
    var maxErr: f32 = 0;
    var maxErrB: f32 = 0;
    for (0..M) |m| {
        for (0..N) |n| {
            const expect: f32 = @as(f32, @floatFromInt((m % 5) + 1)) * @as(f32, @floatFromInt((n % 3) + 1)) * @as(f32, @floatFromInt(K));
            const got = cf[m * N + n];
            const gotb = bf16ToF32(cbuf[m * N + n]);
            maxErr = @max(maxErr, @abs(got - expect));
            maxErrB = @max(maxErrB, @abs(gotb - expect));
        }
    }
    std.debug.print("M={d} N={d} K={d} C[0]={d} expect={d} maxErrF32={d} maxErrBF16={d}\n", .{ M, N, K, cf[0], @as(f32, @floatFromInt((0 % 5 + 1) * (0 % 3 + 1) * K)), maxErr, maxErrB });

    // performance test: M=512, N=9216, K=2560
    const PM: usize = 512;
    const PN: usize = 9216;
    const PK: usize = 2560;
    const PA = try device.buffer(PM * PK * 2, metal.ResourceOptions.shared);
    defer PA.deinit();
    const PW = try device.buffer(PN * PK * 2, metal.ResourceOptions.shared);
    defer PW.deinit();
    const PC = try device.buffer(PM * PN * 2, metal.ResourceOptions.shared);
    defer PC.deinit();
    @memset(PA.slice(u8, PM * PK * 2), 0x3f);
    @memset(PW.slice(u8, PN * PK * 2), 0x3f);
    const pmU: u32 = @intCast(PM);
    const pnU: u32 = @intCast(PN);
    const pkU: u32 = @intCast(PK);
    const pmt: u32 = @intCast(PM / 64);
    const ptiles: usize = (PN / 64) * (PM / 64);
    var best: f64 = 1e9;
    for (0..6) |run| {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const bl = cb.blit();
        bl.fill(PC, 0, PM * PN * 2, 0);
        bl.endEncoding();
        const e = cb.compute(.serial);
        e.setPipeline(pipe_bf16);
        e.setBuffer(PA, 0, 0);
        e.setBuffer(PW, 0, 1);
        e.setBuffer(PC, 0, 2);
        e.setBytes(u32, &pmU, 3);
        e.setBytes(u32, &pnU, 4);
        e.setBytes(u32, &pkU, 5);
        e.setBytes(u32, &pmt, 6);
        e.dispatchThreadgroups(metal.Size.of(ptiles, 1, 1), metal.Size.of(128, 1, 1));
        e.endEncoding();
        var ts0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts0);
        cb.commit();
        cb.wait();
        var ts1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts1);
        const ms = @as(f64, @floatFromInt(ts1.sec - ts0.sec)) * 1000.0 + @as(f64, @floatFromInt(ts1.nsec - ts0.nsec)) * 1e-6;
        if (run >= 2) best = @min(best, ms);
        if (cb.failure()) |msg| std.debug.print("perf failure: {s}\n", .{msg});
    }
    const flops = 2.0 * @as(f64, @floatFromInt(PM)) * @as(f64, @floatFromInt(PN)) * @as(f64, @floatFromInt(PK));
    std.debug.print("perf M={d} N={d} K={d}: {d:.3} ms, {d:.1} TFLOPS, {d:.1} GB/s (weights once)\n", .{ PM, PN, PK, best, flops / (best * 1e-3) / 1e12, @as(f64, @floatFromInt(PN * PK * 2)) / (best * 1e-3) / 1e9 });
}
