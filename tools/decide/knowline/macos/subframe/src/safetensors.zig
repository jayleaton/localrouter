//! Safetensors loader: packs selected language-model tensors into Metal shared buffers.
const std = @import("std");
const metal = @import("metal.zig");

pub const DType = enum { bf16, f32, f16, u8, other };

pub const Tensor = struct {
    buffer: metal.Buffer,
    offset: usize,
    bytes: usize,
    dtype: DType,
    shape: [4]usize = @splat(1),
    rank: usize = 0,

    pub fn count(self: Tensor) usize {
        return self.bytes / self.dtype.size();
    }
    pub fn hostF32(self: Tensor) []const f32 {
        const base: [*]const u8 = self.buffer.contents() + self.offset;
        return @as([*]const f32, @ptrCast(@alignCast(base)))[0 .. self.bytes / 4];
    }
    pub fn hostU16(self: Tensor) []const u16 {
        const base: [*]const u8 = self.buffer.contents() + self.offset;
        return @as([*]const u16, @ptrCast(@alignCast(base)))[0 .. self.bytes / 2];
    }
};

fn dtypeOf(s: []const u8) DType {
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "U8")) return .u8;
    return .other;
}

fn dtypeSize(d: DType) usize {
    return switch (d) {
        .bf16, .f16 => 2,
        .f32 => 4,
        .u8 => 1,
        .other => 1,
    };
}

const max_pread: usize = 1 << 30;

fn readAll(fd: std.c.fd_t, dest: []u8, at: usize) !void {
    var done: usize = 0;
    while (done < dest.len) {
        const n = std.c.pread(fd, dest.ptr + done, @min(dest.len - done, max_pread), @intCast(at + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

const Part = struct { fd: std.c.fd_t, dest: []u8, at: usize, failed: bool = false };
fn readPart(part: *Part) void {
    readAll(part.fd, part.dest, part.at) catch {
        part.failed = true;
    };
}

fn readParallel(fd: std.c.fd_t, dest: []u8, at: usize) !void {
    const n_threads = 8;
    var parts: [n_threads]Part = undefined;
    var threads: [n_threads]?std.Thread = @splat(null);
    const chunk = (dest.len + n_threads - 1) / n_threads;
    for (0..n_threads) |i| {
        const lo = @min(i * chunk, dest.len);
        const hi = @min(lo + chunk, dest.len);
        parts[i] = .{ .fd = fd, .dest = dest[lo..hi], .at = at + lo };
        threads[i] = std.Thread.spawn(.{}, readPart, .{&parts[i]}) catch null;
        if (threads[i] == null) readPart(&parts[i]);
    }
    for (threads) |t| if (t) |th| th.join();
    for (parts) |p| if (p.failed) return error.ShortRead;
}

fn readInto(fd: std.c.fd_t, dest: []u8, at: usize) !void {
    if (dest.len >= (4 << 20)) return readParallel(fd, dest, at);
    return readAll(fd, dest, at);
}

fn readFileAlloc(allocator: std.mem.Allocator, path: [:0]const u8) ![]u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 0) return error.SeekFailed;
    const size: usize = @intCast(end);
    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    try readAll(fd, buf, 0);
    return buf;
}

pub const Checkpoint = struct {
    allocator: std.mem.Allocator,
    buffers: std.ArrayList(metal.Buffer) = .empty,
    tensors: std.StringHashMapUnmanaged(Tensor) = .empty,

    pub fn init(allocator: std.mem.Allocator) Checkpoint {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Checkpoint) void {
        var it = self.tensors.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.tensors.deinit(self.allocator);
        for (self.buffers.items) |b| b.deinit();
        self.buffers.deinit(self.allocator);
    }

    pub fn get(self: *const Checkpoint, name: []const u8) !Tensor {
        return self.tensors.get(name) orelse {
            std.log.err("checkpoint has no tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    /// Load every tensor whose name starts with "model.language_model." from the shards named in the index.
    pub fn load(allocator: std.mem.Allocator, device: metal.Device, dir: []const u8) !Checkpoint {
        var out = Checkpoint.init(allocator);
        errdefer out.deinit();
        const index_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors.index.json", .{dir}, 0);
        defer allocator.free(index_path);
        const index_bytes = try readFileAlloc(allocator, index_path);
        defer allocator.free(index_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, index_bytes, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const weight_map = root.get("weight_map").?.object;

        var shards: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = shards.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            shards.deinit(allocator);
        }
        var it = weight_map.iterator();
        while (it.next()) |e| {
            if (!std.mem.startsWith(u8, e.key_ptr.*, "model.language_model.")) continue;
            const shard = e.value_ptr.string;
            if (!shards.contains(shard)) {
                const key = try allocator.dupe(u8, shard);
                try shards.put(allocator, key, {});
            }
        }

        var sit = shards.keyIterator();
        while (sit.next()) |shard_ptr| {
            const shard = shard_ptr.*;
            const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, shard }, 0);
            defer allocator.free(path);
            const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.OpenFailed;
            defer _ = std.c.close(fd);
            const end = std.c.lseek(fd, 0, std.c.SEEK.END);
            if (end < 8) return error.BadSafetensors;
            const file_size: usize = @intCast(end);
            var head: [8]u8 = undefined;
            try readAll(fd, &head, 0);
            const header_len: usize = @intCast(std.mem.readInt(u64, &head, .little));
            if (header_len > file_size - 8) return error.BadSafetensors;
            const header = try allocator.alloc(u8, header_len);
            defer allocator.free(header);
            try readAll(fd, header, 8);
            const data_start = 8 + header_len;
            const hparsed = try std.json.parseFromSlice(std.json.Value, allocator, header, .{});
            defer hparsed.deinit();
            const entries = hparsed.value.object;

            // First pass: compute packed size for selected tensors.
            var total: usize = 0;
            var eit = entries.iterator();
            while (eit.next()) |e| {
                if (e.key_ptr.*.len == 0 or std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
                const full = e.key_ptr.*;
                if (!std.mem.startsWith(u8, full, "model.language_model.")) continue;
                // Only load tensors the index assigns to this shard.
                const meta = e.value_ptr.object;
                const offs = meta.get("data_offsets").?.array.items;
                const begin: usize = @intCast(offs[0].integer);
                const stop: usize = @intCast(offs[1].integer);
                total = std.mem.alignForward(usize, total, 256) + (stop - begin);
            }
            if (total == 0) continue;
            std.debug.print("safetensors: shard {s} bytes={d}\n", .{ shard, total });
            const buffer = try device.buffer(@max(total, 16), metal.ResourceOptions.shared | metal.ResourceOptions.untracked);
            errdefer buffer.deinit();
            try out.buffers.append(allocator, buffer);

            var at: usize = 0;
            eit = entries.iterator();
            while (eit.next()) |e| {
                if (e.key_ptr.*.len == 0 or std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
                const full = e.key_ptr.*;
                if (!std.mem.startsWith(u8, full, "model.language_model.")) continue;
                const meta = e.value_ptr.object;
                const offs = meta.get("data_offsets").?.array.items;
                const begin: usize = @intCast(offs[0].integer);
                const stop: usize = @intCast(offs[1].integer);
                const n = stop - begin;
                at = std.mem.alignForward(usize, at, 256);
                try readInto(fd, buffer.contents()[at..][0..n], data_start + begin);
                const dt = dtypeOf(meta.get("dtype").?.string);
                const shape_arr = meta.get("shape").?.array.items;
                var t = Tensor{ .buffer = buffer, .offset = at, .bytes = n, .dtype = dt, .rank = shape_arr.len };
                for (shape_arr, 0..) |sv, i| {
                    if (i < 4) t.shape[i] = @intCast(sv.integer);
                }
                const key = try allocator.dupe(u8, full);
                errdefer allocator.free(key);
                try out.tensors.put(allocator, key, t);
                at += n;
            }
            std.debug.print("safetensors: shard {s} done\n", .{shard});
        }
        return out;
    }
};
