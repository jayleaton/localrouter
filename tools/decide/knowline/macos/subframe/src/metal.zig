//! Minimal Metal runtime bindings over the Objective-C runtime (no MLX, no external deps).
const std = @import("std");

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

extern "c" fn objc_getClass(name: [*:0]const u8) ?*anyopaque;
extern "c" fn sel_registerName(name: [*:0]const u8) ?Sel;
extern "c" fn objc_msgSend() void;
extern "c" fn objc_retain(obj: Id) Id;
extern "c" fn objc_release(obj: Id) void;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
extern "c" fn MTLCreateSystemDefaultDevice() ?Id;
extern "c" fn dispatch_data_create(buffer: *const anyopaque, size: usize, queue: ?*anyopaque, destructor: ?*anyopaque) ?*anyopaque;
extern "c" fn dispatch_release(object: *anyopaque) void;

pub fn class(name: [*:0]const u8) *anyopaque {
    return objc_getClass(name) orelse std.debug.panic("objc: no class {s}", .{name});
}

pub fn sel(comptime name: [:0]const u8) Sel {
    const Cache = struct {
        const key = name;
        var value: ?Sel = null;
    };
    if (Cache.value) |s| return s;
    const s = sel_registerName(name.ptr) orelse std.debug.panic("objc: bad selector {s}", .{name});
    Cache.value = s;
    return s;
}

fn MsgFn(comptime Ret: type, comptime Args: type) type {
    const fields = @typeInfo(Args).@"struct".field_types;
    var params: [fields.len + 2]type = undefined;
    params[0] = *anyopaque;
    params[1] = Sel;
    for (fields, 0..) |t, i| params[i + 2] = t;
    const attrs: [fields.len + 2]std.lang.Type.Fn.ParamAttributes = @splat(.{});
    return @Fn(&params, &attrs, Ret, .{ .@"callconv" = .c });
}

pub fn msg(comptime Ret: type, target: anytype, comptime name: [:0]const u8, args: anytype) Ret {
    const f: *const MsgFn(Ret, @TypeOf(args)) = @ptrCast(&objc_msgSend);
    return @call(.auto, f, .{ @as(*anyopaque, @ptrCast(target)), sel(name) } ++ args);
}

pub fn release(obj: Id) void {
    objc_release(obj);
}

pub const Pool = struct {
    handle: ?*anyopaque,
    pub fn push() Pool {
        return .{ .handle = objc_autoreleasePoolPush() };
    }
    pub fn pop(self: Pool) void {
        objc_autoreleasePoolPop(self.handle);
    }
};

const utf8_encoding: usize = 4;

pub fn string(bytes: []const u8) Id {
    const raw = msg(Id, class("NSString"), "alloc", .{});
    return msg(?Id, raw, "initWithBytes:length:encoding:", .{ bytes.ptr, bytes.len, utf8_encoding }) orelse
        std.debug.panic("objc: string is not UTF-8", .{});
}

pub fn utf8(str: Id) [*:0]const u8 {
    return msg([*:0]const u8, str, "UTF8String", .{});
}

pub fn errorText(err: ?Id) [*:0]const u8 {
    const e = err orelse return "(no NSError)";
    return utf8(msg(Id, e, "localizedDescription", .{}));
}

pub const OsVersion = extern struct { major: isize, minor: isize, patch: isize };

pub fn osVersion() OsVersion {
    return msg(OsVersion, msg(Id, class("NSProcessInfo"), "processInfo", .{}), "operatingSystemVersion", .{});
}

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
    pub fn of(w: usize, h: usize, d: usize) Size {
        return .{ .width = w, .height = h, .depth = d };
    }
};

pub const Range = extern struct { location: usize, length: usize };

pub const ResourceOptions = struct {
    pub const shared: usize = 0;
    pub const private: usize = 2 << 4;
    pub const untracked: usize = 1 << 8;
};

pub const DispatchType = enum(usize) { serial = 0, concurrent = 1 };

pub const CompileOptions = struct {
    math_mode: isize = 0,
    math_functions: isize = 0,
    language: usize = (4 << 16) | 1,
};

pub const Buffer = struct {
    id: Id,
    pub fn contents(self: Buffer) [*]u8 {
        return msg([*]u8, self.id, "contents", .{});
    }
    pub fn length(self: Buffer) usize {
        return msg(usize, self.id, "length", .{});
    }
    pub fn slice(self: Buffer, comptime T: type, len: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(self.contents())))[0..len];
    }
    pub fn deinit(self: Buffer) void {
        objc_release(self.id);
    }
};

pub const Device = struct {
    id: Id,
    pub fn init() !Device {
        return .{ .id = MTLCreateSystemDefaultDevice() orelse return error.NoDevice };
    }
    pub fn deinit(self: Device) void {
        objc_release(self.id);
    }
    pub fn name(self: Device) [*:0]const u8 {
        return utf8(msg(Id, self.id, "name", .{}));
    }
    pub fn generation(self: Device) u32 {
        if (!self.responds("architecture")) return 0;
        const arch = msg(?Id, self.id, "architecture", .{}) orelse return 0;
        const nm = std.mem.span(utf8(msg(Id, arch, "name", .{})));
        const prefix = "applegpu_g";
        if (!std.mem.startsWith(u8, nm, prefix)) return 0;
        var end: usize = prefix.len;
        while (end < nm.len and std.ascii.isDigit(nm[end])) end += 1;
        return std.fmt.parseInt(u32, nm[prefix.len..end], 10) catch 0;
    }
    pub fn responds(self: Device, comptime selector: [:0]const u8) bool {
        return msg(bool, self.id, "respondsToSelector:", .{sel(selector)});
    }
    pub fn maxWorkingSet(self: Device) u64 {
        return msg(u64, self.id, "recommendedMaxWorkingSetSize", .{});
    }
    pub fn maxBufferLength(self: Device) u64 {
        return msg(u64, self.id, "maxBufferLength", .{});
    }
    pub fn allocated(self: Device) u64 {
        return msg(u64, self.id, "currentAllocatedSize", .{});
    }
    pub fn queue(self: Device) !Queue {
        return .{ .id = msg(?Id, self.id, "newCommandQueue", .{}) orelse return error.NoQueue };
    }
    pub fn buffer(self: Device, len: usize, options: usize) !Buffer {
        const id = msg(?Id, self.id, "newBufferWithLength:options:", .{ len, options });
        return .{ .id = id orelse return error.NoBuffer };
    }
    pub fn libraryFromBytes(self: Device, bytes: []const u8) !Library {
        const data = dispatch_data_create(bytes.ptr, bytes.len, null, null) orelse return error.LibraryLoad;
        defer dispatch_release(data);
        var err: ?Id = null;
        const id = msg(?Id, self.id, "newLibraryWithData:error:", .{ data, &err });
        if (id == null) {
            std.log.err("metal library load failed: {s}", .{errorText(err)});
            return error.LibraryLoad;
        }
        return .{ .id = id.? };
    }
    pub fn libraryFromFile(self: Device, path: []const u8) !Library {
        const str = string(path);
        defer objc_release(str);
        const url = msg(Id, class("NSURL"), "fileURLWithPath:", .{str});
        var err: ?Id = null;
        const id = msg(?Id, self.id, "newLibraryWithURL:error:", .{ url, &err });
        if (id == null) {
            std.log.err("metal library load failed: {s}", .{errorText(err)});
            return error.LibraryLoad;
        }
        return .{ .id = id.? };
    }
    pub fn libraryFromSource(self: Device, source: []const u8, opts: CompileOptions) !Library {
        const str = string(source);
        defer objc_release(str);
        const o = msg(Id, msg(Id, class("MTLCompileOptions"), "alloc", .{}), "init", .{});
        defer objc_release(o);
        msg(void, o, "setMathMode:", .{opts.math_mode});
        msg(void, o, "setMathFloatingPointFunctions:", .{opts.math_functions});
        msg(void, o, "setLanguageVersion:", .{opts.language});
        var err: ?Id = null;
        const id = msg(?Id, self.id, "newLibraryWithSource:options:error:", .{ str, o, &err });
        if (id == null) {
            std.log.err("metal library compile failed: {s}", .{errorText(err)});
            return error.LibraryLoad;
        }
        return .{ .id = id.? };
    }
};

pub const Library = struct {
    id: Id,
    pub fn function(self: Library, name: []const u8) !Id {
        const str = string(name);
        defer objc_release(str);
        return msg(?Id, self.id, "newFunctionWithName:", .{str}) orelse return error.NoFunction;
    }
    pub fn deinit(self: Library) void {
        objc_release(self.id);
    }
};

pub const Pipeline = struct {
    id: Id,
    pub fn init(device: Device, library: Library, name: []const u8) !Pipeline {
        const func = try library.function(name);
        defer objc_release(func);
        var err: ?Id = null;
        const id = msg(?Id, device.id, "newComputePipelineStateWithFunction:error:", .{ func, &err });
        if (id == null) {
            std.log.err("pipeline {s}: {s}", .{ name, errorText(err) });
            return error.PipelineBuild;
        }
        return .{ .id = id.? };
    }
    pub fn maxThreads(self: Pipeline) usize {
        return msg(usize, self.id, "maxTotalThreadsPerThreadgroup", .{});
    }
    pub fn simdWidth(self: Pipeline) usize {
        return msg(usize, self.id, "threadExecutionWidth", .{});
    }
    pub fn deinit(self: Pipeline) void {
        objc_release(self.id);
    }
};

pub const Queue = struct {
    id: Id,
    pub fn commandBuffer(self: Queue) CommandBuffer {
        return .{ .id = msg(Id, self.id, "commandBuffer", .{}) };
    }
    pub fn deinit(self: Queue) void {
        objc_release(self.id);
    }
};

pub const CommandBuffer = struct {
    id: Id,
    pub fn compute(self: CommandBuffer, dispatch: DispatchType) ComputeEncoder {
        return .{ .id = msg(Id, self.id, "computeCommandEncoderWithDispatchType:", .{@backingInt(dispatch)}) };
    }
    pub fn blit(self: CommandBuffer) BlitEncoder {
        return .{ .id = msg(Id, self.id, "blitCommandEncoder", .{}) };
    }
    pub fn commit(self: CommandBuffer) void {
        msg(void, self.id, "commit", .{});
    }
    pub fn wait(self: CommandBuffer) void {
        msg(void, self.id, "waitUntilCompleted", .{});
    }
    pub fn status(self: CommandBuffer) usize {
        return msg(usize, self.id, "status", .{});
    }
    pub fn gpuStart(self: CommandBuffer) f64 {
        return msg(f64, self.id, "GPUStartTime", .{});
    }
    pub fn gpuEnd(self: CommandBuffer) f64 {
        return msg(f64, self.id, "GPUEndTime", .{});
    }
    pub fn failure(self: CommandBuffer) ?[*:0]const u8 {
        if (self.status() != 5) return null;
        return errorText(msg(?Id, self.id, "error", .{}));
    }
    pub fn retain(self: CommandBuffer) CommandBuffer {
        return .{ .id = objc_retain(self.id) };
    }
    pub fn release(self: CommandBuffer) void {
        objc_release(self.id);
    }
};

pub const ComputeEncoder = struct {
    id: Id,
    pub fn setPipeline(self: ComputeEncoder, p: Pipeline) void {
        msg(void, self.id, "setComputePipelineState:", .{p.id});
    }
    pub fn setBuffer(self: ComputeEncoder, b: Buffer, offset: usize, index: usize) void {
        msg(void, self.id, "setBuffer:offset:atIndex:", .{ b.id, offset, index });
    }
    pub fn setBytes(self: ComputeEncoder, comptime T: type, value: *const T, index: usize) void {
        const len: usize = @sizeOf(T);
        msg(void, self.id, "setBytes:length:atIndex:", .{ @as(*const anyopaque, @ptrCast(value)), len, index });
    }
    pub fn setThreadgroupMemory(self: ComputeEncoder, len: usize, index: usize) void {
        msg(void, self.id, "setThreadgroupMemoryLength:atIndex:", .{ len, index });
    }
    pub fn dispatchThreadgroups(self: ComputeEncoder, groups: Size, threads: Size) void {
        msg(void, self.id, "dispatchThreadgroups:threadsPerThreadgroup:", .{ groups, threads });
    }
    pub fn dispatchThreads(self: ComputeEncoder, threads: Size, perGroup: Size) void {
        msg(void, self.id, "dispatchThreads:threadsPerThreadgroup:", .{ threads, perGroup });
    }
    pub fn endEncoding(self: ComputeEncoder) void {
        msg(void, self.id, "endEncoding", .{});
    }
};

pub const BlitEncoder = struct {
    id: Id,
    pub fn copy(self: BlitEncoder, from: Buffer, from_off: usize, to: Buffer, to_off: usize, size: usize) void {
        msg(void, self.id, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{ from.id, from_off, to.id, to_off, size });
    }
    pub fn fill(self: BlitEncoder, buffer: Buffer, offset: usize, size: usize, value: u8) void {
        msg(void, self.id, "fillBuffer:range:value:", .{ buffer.id, Range{ .location = offset, .length = size }, value });
    }
    pub fn endEncoding(self: BlitEncoder) void {
        msg(void, self.id, "endEncoding", .{});
    }
};
