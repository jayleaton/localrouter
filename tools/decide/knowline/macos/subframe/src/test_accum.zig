const std = @import("std");
const metal = @import("metal.zig");
pub fn main() !void {
    const device = try metal.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try device.libraryFromFile("/tmp/mpp_bench.metallib");
    defer lib.deinit();
    const pipe = try metal.Pipeline.init(device, lib, "g_bf16_64x64_sg4");
    defer pipe.deinit();
    const M: usize = 64;
    const N: usize = 64;
    const K: usize = 64;
    const A = try device.buffer(M * K * 2, metal.ResourceOptions.shared);
    defer A.deinit();
    const W = try device.buffer(N * K * 2, metal.ResourceOptions.shared);
    defer W.deinit();
    const C = try device.buffer(M * N * 2, metal.ResourceOptions.shared);
    defer C.deinit();
    @memset(A.slice(u8, M * K * 2), 0x3f); // 1.0 bf16? 0x3f80 is 1.0, bytes 0x3f 0x80; memset 0x3f gives 0x3f3f ~0.746
    @memset(W.slice(u8, N * K * 2), 0x3f);
    @memset(C.slice(u8, M * N * 2), 0x3f); // prefilled non-zero
    const mU: u32 = @intCast(M);
    const nU: u32 = @intCast(N);
    const kU: u32 = @intCast(K);
    const mt: u32 = 1;
    const pool = metal.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(A, 0, 0);
    e.setBuffer(W, 0, 1);
    e.setBuffer(C, 0, 2);
    e.setBytes(u32, &mU, 3);
    e.setBytes(u32, &nU, 4);
    e.setBytes(u32, &kU, 5);
    e.setBytes(u32, &mt, 6);
    e.dispatchThreadgroups(metal.Size.of(1, 1, 1), metal.Size.of(128, 1, 1));
    e.endEncoding();
    cb.commit();
    cb.wait();
    const c = C.slice(u16, M * N);
    std.debug.print("C[0] bits=0x{x:0>4} val={d}\n", .{ c[0], @as(f32, @bitCast(@as(u32, c[0]) << 16)) });
}
