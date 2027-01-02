//! SubFrame C11 ABI v1.0-candidate core for Inkling-2-Mini on Metal (TensorFold Metal engine).
const std = @import("std");
const abi = @import("subframe_abi");
const metal = @import("metal");
const lanes = @import("lanes");
const model_file = @import("families/inkling2/metal/model.zig");
const ink_state = @import("families/inkling2/metal/state.zig");
const fwd = @import("families/inkling2/metal/forward.zig");
const dflash2 = @import("families/inkling2/metal/dflash2.zig");
const vision = @import("families/inkling2/metal/vision.zig");
const vision_image = @import("families/inkling2/metal/vision_image.zig");
const snapshot = @import("families/inkling2/metal/snapshot.zig");
const picture = @import("core").picture;

const MODEL_ID = "inkling-2-mini";
const MAX_SLOTS: u32 = 16;
const DEFAULT_SEQ_LEN: u32 = 131072;
const MAX_SEQ_LIMIT: u32 = 1048576;
const MAX_VERIFY_ROWS: u32 = 16;
const MAX_TOP_K: usize = 1024;
const MAX_VISION_SPANS: usize = 16;
const DRAFT_MAX_WIDTH: u32 = 7;
const FEATURE_ROW_BYTES: usize = ink_state.feature_row_bytes;

const CAPS_JSON = "{\"backend\":\"metal\",\"lang\":\"zig\",\"model_id\":\"inkling-2-mini\",\"architecture\":\"inkling2_loop\",\"physical_layers\":24,\"execution_steps\":48,\"hidden_size\":2304,\"vocab_size\":200058,\"capabilities\":[\"slot_cow\",\"logits_topk\",\"batched_prefill\",\"deterministic\",\"external_drafter\",\"vision_encode\"],\"extensions\":[\"subframe.warmup.v1\"]}";

const SUPPORTED_STEP_FLAGS: u32 =
    abi.SF_STEP_FLAG_DETERMINISTIC |
    abi.SF_STEP_FLAG_RETURN_TOPK |
    abi.SF_STEP_FLAG_CAPTURE_PHASE |
    abi.SF_STEP_FLAG_ALL_ROW_LOGITS |
    abi.SF_STEP_FLAG_PREFILL_NO_LOGITS;

const TopEntry = struct { logit: f32, id: u32 };

const VisionSpan = struct {
    buffer: metal.Buffer,
    tokens: u32,
    insert_pos: u32,
    hash: u64,
};

const Slot = struct {
    active: bool = false,
    cache: ?*ink_state.Cache = null,
    stream: ?*lanes.Stream = null,
    snapshot: ?snapshot.Snap = null,
    verify_pos: u32 = 0,
    verify_rows: u32 = 0,
    verify_tap_row: u32 = 0,
    verify_taps: ?metal.Buffer = null,
};

const CoreState = struct {
    allocator: std.mem.Allocator,
    threaded: std.Io.Threaded,
    io: std.Io,
    device: metal.Device,
    queue: metal.Queue,
    model: ?*model_file.Model = null,
    scratch_decode: ?ink_state.Scratch = null,
    scratch_prompt: ?ink_state.Scratch = null,
    taps_decode: ?metal.Buffer = null,
    taps_prompt: ?metal.Buffer = null,
    drafter: ?*dflash2.Drafter = null,
    vision: ?*vision.Tower = null,
    model_dir: ?[]u8 = null,
    max_slots: u32 = 4,
    max_seq_len: u32 = DEFAULT_SEQ_LEN,
    loaded: bool = false,
    last_error: [256]u8 = @splat(0),
    slots: []Slot = &.{},
    heap_logits: [MAX_TOP_K]f32 = @splat(0),
    heap_ids: [MAX_TOP_K]u32 = @splat(0),
    sort_buf: [MAX_TOP_K]TopEntry = undefined,

    fn scratchBytes(self: *const CoreState) usize {
        _ = self;
        return ink_state.scratchBytes(64) + ink_state.scratchBytes(256) +
            ink_state.captureBytes(64) + ink_state.captureBytes(256);
    }
};

threadlocal var g_thread_err: [256]u8 = @splat(0);

fn writeCStr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
}

fn fail(state: *CoreState, code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(&state.last_error, msg);
    return code;
}

fn asState(core: ?*abi.SfCore) ?*CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn asConstState(core: ?*const abi.SfCore) ?*const CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn checkOutHeader(struct_size: u32, abi_version: u32, min_size: usize) abi.SfStatus {
    if (struct_size < min_size) return abi.SF_ERR_INVALID_ARG;
    if (abi_version != 0 and (abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return abi.SF_ERR_ABI_MISMATCH;
    return abi.SF_OK;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn roundUp(x: usize, a: usize) usize {
    return ((x + a - 1) / a) * a;
}

fn probeCaps(device_index: u32, out_isa: ?*abi.SfIsaCaps, out_dev: ?*abi.SfDeviceCaps) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const isa = out_isa orelse {
        writeCStr(&g_thread_err, "probe_caps received NULL out_isa");
        return abi.SF_ERR_INVALID_ARG;
    };
    const dev = out_dev orelse {
        writeCStr(&g_thread_err, "probe_caps received NULL out_dev");
        return abi.SF_ERR_INVALID_ARG;
    };
    const st_isa = checkOutHeader(isa.struct_size, isa.abi_version, @sizeOf(abi.SfIsaCaps));
    if (st_isa != abi.SF_OK) return st_isa;
    const st_dev = checkOutHeader(dev.struct_size, dev.abi_version, @sizeOf(abi.SfDeviceCaps));
    if (st_dev != abi.SF_OK) return st_dev;
    if (device_index != 0) {
        writeCStr(&g_thread_err, "inkling2 core only exposes device 0");
        return abi.SF_ERR_INVALID_ARG;
    }
    const device = metal.Device.init() catch {
        writeCStr(&g_thread_err, "no Metal device");
        return abi.SF_ERR_BACKEND;
    };
    defer device.deinit();
    const os = metal.objc.osVersion();
    isa.* = std.mem.zeroes(abi.SfIsaCaps);
    isa.struct_size = @sizeOf(abi.SfIsaCaps);
    isa.abi_version = abi.SF_ABI_VERSION;
    isa.backend_kind = abi.SF_BACKEND_METAL;
    isa.arch_id = device.generation();
    isa.arch_variant = 0;
    isa.wave_size = 32;
    isa.feature_flags = abi.SF_ISA_FEAT_BF16_MMA | abi.SF_ISA_FEAT_MXFP8 | abi.SF_ISA_FEAT_FP4_MMA | abi.SF_ISA_FEAT_METAL_TENSOR_UNIT;
    dev.* = std.mem.zeroes(abi.SfDeviceCaps);
    dev.struct_size = @sizeOf(abi.SfDeviceCaps);
    dev.abi_version = abi.SF_ABI_VERSION;
    dev.device_index = 0;
    dev.sm_or_cu_count = 64;
    dev.os_major = @intCast(@max(os.major, 0));
    dev.os_minor = @intCast(@max(os.minor, 0));
    dev.vram_bytes = device.maxWorkingSet();
    writeCStr(&dev.device_name, std.mem.span(device.name()));
    return abi.SF_OK;
}

fn coreCreate(params: ?*const abi.SfCoreCreateParams, out_core: ?*?*abi.SfCore) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const p = params orelse {
        writeCStr(&g_thread_err, "core_create received NULL params");
        return abi.SF_ERR_INVALID_ARG;
    };
    const out = out_core orelse {
        writeCStr(&g_thread_err, "core_create received NULL out_core");
        return abi.SF_ERR_INVALID_ARG;
    };
    if (p.struct_size < @sizeOf(abi.SfCoreCreateParams)) {
        writeCStr(&g_thread_err, "SfCoreCreateParams.struct_size too small");
        return abi.SF_ERR_INVALID_ARG;
    }
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        writeCStr(&g_thread_err, "ABI major version mismatch");
        return abi.SF_ERR_ABI_MISMATCH;
    }
    if ((p.flags & ~abi.SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0) {
        writeCStr(&g_thread_err, "unknown SfCoreCreateParams.flags bit");
        return abi.SF_ERR_INVALID_ARG;
    }
    if (p.device_index != 0) {
        writeCStr(&g_thread_err, "inkling2 core only exposes device 0");
        return abi.SF_ERR_INVALID_ARG;
    }
    const allocator = std.heap.c_allocator;
    const state = allocator.create(CoreState) catch {
        writeCStr(&g_thread_err, "out of memory allocating SfCore");
        return abi.SF_ERR_OUT_OF_MEMORY;
    };
    state.* = .{ .allocator = allocator, .threaded = undefined, .io = undefined, .device = undefined, .queue = undefined };
    state.threaded = std.Io.Threaded.init(allocator, .{});
    state.io = state.threaded.io();
    state.max_slots = if (p.max_batch_slots == 0 or p.max_batch_slots > MAX_SLOTS) MAX_SLOTS else p.max_batch_slots;
    const req_seq = if (p.max_seq_len == 0) DEFAULT_SEQ_LEN else p.max_seq_len;
    if (req_seq > MAX_SEQ_LIMIT) {
        state.threaded.deinit();
        allocator.destroy(state);
        writeCStr(&g_thread_err, "max_seq_len exceeds the model limit");
        return abi.SF_ERR_INVALID_ARG;
    }
    state.max_seq_len = req_seq;
    out.* = @ptrCast(state);
    return abi.SF_OK;
}

fn coreLoadWeights(core: ?*abi.SfCore, params: ?*const abi.SfWeightLoadParams) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return fail(state, abi.SF_ERR_INVALID_ARG, "core_load_weights received NULL params");
    if (p.model_dir == null) return fail(state, abi.SF_ERR_INVALID_ARG, "model_dir is NULL");
    if (p.struct_size < @sizeOf(abi.SfWeightLoadParams)) return fail(state, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    if (p.flags != 0) return fail(state, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.flags must be 0");
    if (state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights already loaded");
    const dir = std.mem.span(p.model_dir);
    const model = model_file.Model.load(state.allocator, state.io, dir) catch |err| {
        std.log.err("inkling2 model load failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_WEIGHTS, "failed to load Inkling-2-Mini weights");
    };
    errdefer model.deinit();
    state.device = model.device;
    state.queue = model.queue;
    var scratch_decode = ink_state.Scratch.init(state.device, 64) catch |err| {
        std.log.err("inkling2 decode scratch init failed: {s}", .{@errorName(err)});
        model.deinit();
        return fail(state, abi.SF_ERR_BACKEND, "failed to initialize decode scratch");
    };
    errdefer scratch_decode.deinit();
    var scratch_prompt = ink_state.Scratch.init(state.device, 256) catch |err| {
        std.log.err("inkling2 prompt scratch init failed: {s}", .{@errorName(err)});
        scratch_decode.deinit();
        model.deinit();
        return fail(state, abi.SF_ERR_BACKEND, "failed to initialize prompt scratch");
    };
    errdefer scratch_prompt.deinit();
    const taps_decode = state.device.buffer(ink_state.captureBytes(64), metal.ResourceOptions.shared) catch |err| {
        std.log.err("inkling2 decode taps alloc failed: {s}", .{@errorName(err)});
        scratch_prompt.deinit();
        scratch_decode.deinit();
        model.deinit();
        return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate decode taps");
    };
    errdefer taps_decode.deinit();
    const taps_prompt = state.device.buffer(ink_state.captureBytes(256), metal.ResourceOptions.shared) catch |err| {
        std.log.err("inkling2 prompt taps alloc failed: {s}", .{@errorName(err)});
        taps_decode.deinit();
        scratch_prompt.deinit();
        scratch_decode.deinit();
        model.deinit();
        return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate prompt taps");
    };
    errdefer taps_prompt.deinit();
    scratch_decode.taps = taps_decode;
    scratch_prompt.taps = taps_prompt;
    const slots = state.allocator.alloc(Slot, state.max_slots) catch {
        taps_prompt.deinit();
        taps_decode.deinit();
        scratch_prompt.deinit();
        scratch_decode.deinit();
        model.deinit();
        return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate slot table");
    };
    for (slots) |*s| s.* = .{};
    const dir_copy = state.allocator.dupe(u8, dir) catch {
        state.allocator.free(slots);
        taps_prompt.deinit();
        taps_decode.deinit();
        scratch_prompt.deinit();
        scratch_decode.deinit();
        model.deinit();
        return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to store model dir");
    };
    state.model = model;
    state.scratch_decode = scratch_decode;
    state.scratch_prompt = scratch_prompt;
    state.taps_decode = taps_decode;
    state.taps_prompt = taps_prompt;
    state.slots = slots;
    state.model_dir = dir_copy;
    state.loaded = true;
    state.last_error[0] = 0;
    return abi.SF_OK;
}

fn coreDescribe(core: ?*const abi.SfCore, out_desc: ?*abi.SfModelDesc) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const desc = out_desc orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkOutHeader(desc.struct_size, desc.abi_version, @sizeOf(abi.SfModelDesc));
    if (st != abi.SF_OK) return st;
    desc.* = std.mem.zeroes(abi.SfModelDesc);
    desc.struct_size = @sizeOf(abi.SfModelDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.execution_kind = abi.SF_EXEC_MULTIMODAL_LM;
    desc.weight_format = abi.SF_FMT_MIXED;
    desc.physical_layers = 24;
    desc.execution_steps = 48;
    desc.vocab_size = 200058;
    desc.max_seq_len = state.max_seq_len;
    desc.kv_page_tokens = 0;
    desc.max_batch_slots = state.max_slots;
    desc.max_draft_width = DRAFT_MAX_WIDTH;
    desc.vision_placement = abi.SF_VISION_HOST_STAGED;
    desc.state_flags = abi.SF_STATE_RECURRENT_SSM | abi.SF_STATE_RECURRENT_REPLAY | abi.SF_STATE_CONV_RING | abi.SF_STATE_LOOPED_STEPS;
    desc.core_cap_flags = abi.SF_CORE_CAP_SLOT_COW | abi.SF_CORE_CAP_LOGITS_TOPK | abi.SF_CORE_CAP_BATCHED_PREFILL | abi.SF_CORE_CAP_DETERMINISTIC | abi.SF_CORE_CAP_EXT_DRAFTER | abi.SF_CORE_CAP_VISION_ENCODE;
    if (state.model) |m| {
        desc.weights_bytes = m.checkpoint.residentBytes();
    }
    desc.kv_pool_bytes = @as(u64, state.max_slots) * ink_state.cacheBytes(state.max_seq_len);
    desc.recurrent_pool_bytes = @as(u64, state.max_slots) * ink_state.conv_bytes;
    desc.scratch_arena_bytes = state.scratchBytes();
    writeCStr(&desc.model_id, MODEL_ID);
    return abi.SF_OK;
}

fn coreCapabilitiesJson(core: ?*const abi.SfCore, buf: ?[*]u8, buf_cap: usize, out_len: ?*usize) callconv(.c) abi.SfStatus {
    _ = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const len_out = out_len orelse return abi.SF_ERR_INVALID_ARG;
    len_out.* = CAPS_JSON.len;
    const dst = buf orelse return abi.SF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < CAPS_JSON.len + 1) return abi.SF_ERR_BUFFER_TOO_SMALL;
    @memcpy(dst[0..CAPS_JSON.len], CAPS_JSON);
    dst[CAPS_JSON.len] = 0;
    return abi.SF_OK;
}

fn coreDestroy(core: ?*abi.SfCore) callconv(.c) void {
    const state = asState(core) orelse return;
    for (state.slots) |*s| if (s.active) slotFreeInternal(state, s);
    if (state.slots.len > 0) state.allocator.free(state.slots);
    if (state.drafter) |d| d.deinit();
    if (state.vision) |v| v.deinit();
    if (state.scratch_decode) |*sc| {
        sc.taps = null;
        sc.deinit();
    }
    if (state.scratch_prompt) |*sc| {
        sc.taps = null;
        sc.deinit();
    }
    if (state.taps_decode) |b| b.deinit();
    if (state.taps_prompt) |b| b.deinit();
    if (state.model) |m| m.deinit();
    if (state.model_dir) |d| state.allocator.free(d);
    state.threaded.deinit();
    state.allocator.destroy(state);
}

fn coreLastError(core: ?*const abi.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core)) |state| return @ptrCast(&state.last_error);
    return @ptrCast(&g_thread_err);
}

fn slotFreeInternal(state: *CoreState, s: *Slot) void {
    if (s.stream) |st| {
        if (state.drafter) |d| {
            var dr = d.drafter();
            dr.release(st);
        }
        st.deinit(state.allocator);
        state.allocator.destroy(st);
    }
    if (s.snapshot) |*snap| snap.deinit();
    if (s.cache) |c| {
        c.deinit();
        state.allocator.destroy(c);
    }
    s.* = .{};
}

fn ensureDrafterStream(state: *CoreState, s: *Slot) !void {
    if (state.drafter == null) return;
    if (s.stream == null) {
        const st = try state.allocator.create(lanes.Stream);
        errdefer state.allocator.destroy(st);
        const spec = lanes.stream.Spec{ .id = "slot", .prompt = &.{}, .max_new = 0, .drafts = true };
        st.* = try lanes.Stream.init(state.allocator, spec);
        s.stream = st;
    }
    var dr = state.drafter.?.drafter();
    dr.open(s.stream.?) catch |err| switch (err) {
        error.DraftStreamOpen => {},
        else => return err,
    };
}

fn resetDrafterStream(state: *CoreState, s: *Slot) void {
    if (state.drafter == null) return;
    if (s.stream) |st| {
        var dr = state.drafter.?.drafter();
        dr.release(st);
        dr.open(st) catch {};
        st.prompt_len = 0;
    }
}

fn allocSlot(state: *CoreState, out_id: *u32) !void {
    const model = state.model orelse return error.NotLoaded;
    for (state.slots, 0..) |*s, i| {
        if (!s.active) {
            s.* = .{ .active = true };
            const cache = try state.allocator.create(ink_state.Cache);
            errdefer state.allocator.destroy(cache);
            cache.* = try ink_state.Cache.init(state.device, state.max_seq_len, &model.weight_plan);
            errdefer cache.deinit();
            s.cache = cache;
            try ensureDrafterStream(state, s);
            out_id.* = @intCast(i);
            return;
        }
    }
    return error.NoFreeSlots;
}

fn slotAlloc(core: ?*abi.SfCore, out_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return fail(state, abi.SF_ERR_INVALID_ARG, "slot_alloc received NULL out_slot_id");
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    allocSlot(state, out) catch |err| switch (err) {
        error.NoFreeSlots => return fail(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots"),
        else => return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate slot cache"),
    };
    return abi.SF_OK;
}

fn slotFree(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (slot_id >= state.slots.len or !state.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    slotFreeInternal(state, &state.slots[slot_id]);
    return abi.SF_OK;
}

fn slotReset(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (slot_id >= state.slots.len or !state.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const s = &state.slots[slot_id];
    if (s.cache) |c| {
        if (c.pending != null) c.rollback(state.queue) catch {};
        c.len = 0;
        c.pending = null;
        c.tap = .{};
        const pool = metal.objc.Pool.push();
        defer pool.pop();
        const cb = state.queue.commandBuffer();
        const bl = cb.blit();
        bl.fill(c.conv, 0, ink_state.conv_bytes, 0);
        bl.end();
        cb.commit();
        cb.wait();
    }
    s.verify_pos = 0;
    s.verify_rows = 0;
    s.verify_tap_row = 0;
    s.verify_taps = null;
    resetDrafterStream(state, s);
    return abi.SF_OK;
}

fn copyCachePrefix(state: *CoreState, src: *const ink_state.Cache, dst: *ink_state.Cache, len: usize) !void {
    const pool = metal.objc.Pool.push();
    defer pool.pop();
    const cb = state.queue.commandBuffer();
    const bl = cb.blit();
    const head_bytes = 128 * 2;
    for (0..ink_state.visit_slots) |slot| {
        const live: usize = if (src.globals[slot]) len else @min(len, src.ring(slot));
        const n = live * head_bytes;
        if (n == 0) continue;
        const ring_bytes = src.ring(slot) * head_bytes;
        const heads = ink_state.kv_width / 128;
        for (0..heads) |h| {
            const koff = src.key_at[slot] + h * ring_bytes;
            const voff = src.value_at[slot] + h * ring_bytes;
            bl.copy(src.kv, koff, dst.kv, koff, n);
            bl.copy(src.kv, voff, dst.kv, voff, n);
        }
    }
    bl.copy(src.conv, 0, dst.conv, 0, ink_state.conv_bytes);
    bl.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2 prefix clone failed: {s}", .{msg});
        return error.GpuFailed;
    }
    dst.len = len;
}

fn slotCloneCow(core: ?*abi.SfCore, src_slot_id: u32, prefix_tokens: u32, out_dst_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_dst_slot_id orelse return fail(state, abi.SF_ERR_INVALID_ARG, "slot_clone_cow received NULL out_dst_slot_id");
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (src_slot_id >= state.slots.len or !state.slots[src_slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "source slot_id out of range or inactive");
    const src = &state.slots[src_slot_id];
    const src_cache = src.cache orelse return fail(state, abi.SF_ERR_INVALID_SLOT, "source slot has no cache");
    if (prefix_tokens > src_cache.len) return fail(state, abi.SF_ERR_INVALID_ARG, "prefix_tokens exceeds source sequence length");
    if (prefix_tokens < src_cache.len) return fail(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "recurrent state is not replayable at a shorter prefix");
    var dst_id: u32 = 0;
    allocSlot(state, &dst_id) catch |err| switch (err) {
        error.NoFreeSlots => return fail(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots"),
        else => return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate clone slot"),
    };
    const dst = &state.slots[dst_id];
    const dst_cache = dst.cache.?;
    copyCachePrefix(state, src_cache, dst_cache, prefix_tokens) catch {
        slotFreeInternal(state, dst);
        return fail(state, abi.SF_ERR_BACKEND, "failed to clone prefix state");
    };
    resetDrafterStream(state, dst);
    out.* = dst_id;
    return abi.SF_OK;
}

fn slotSnapshot(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (slot_id >= state.slots.len or !state.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const s = &state.slots[slot_id];
    const cache = s.cache orelse return fail(state, abi.SF_ERR_INVALID_SLOT, "slot has no cache");
    if (s.snapshot) |*old| old.deinit();
    s.snapshot = snapshot.save(state.device, state.queue, cache) catch |err| {
        std.log.err("inkling2 snapshot save failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_BACKEND, "slot_snapshot failed");
    };
    return abi.SF_OK;
}

fn slotRollback(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (slot_id >= state.slots.len or !state.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const s = &state.slots[slot_id];
    const cache = s.cache orelse return fail(state, abi.SF_ERR_INVALID_SLOT, "slot has no cache");
    const snap = if (s.snapshot) |*sp| sp else return fail(state, abi.SF_ERR_INVALID_ARG, "slot has no snapshot");
    if (cache.pending != null) cache.rollback(state.queue) catch {};
    cache.len = 0;
    cache.pending = null;
    snapshot.restore(cache, state.queue, snap) catch |err| {
        std.log.err("inkling2 snapshot restore failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_BACKEND, "slot_rollback failed");
    };
    resetDrafterStream(state, s);
    return abi.SF_OK;
}

fn absorbDrafter(state: *CoreState, s: *Slot, buf: metal.Buffer, row_offset: u32, rows: u32, start: u64, prompt: bool) !void {
    const d = state.drafter orelse return;
    const st = s.stream orelse return;
    if (rows == 0) return;
    var dr = d.drafter();
    const features = lanes.backend.Features{
        .buffer = @intFromPtr(buf.id),
        .offset = @as(u64, row_offset) * FEATURE_ROW_BYTES,
        .rows = rows,
        .row_bytes = @intCast(FEATURE_ROW_BYTES),
        .space = .device,
        .dtype = .bf16,
    };
    const item = lanes.drafter.Absorb{
        .stream = st,
        .features = features,
        .start = start,
        .follow = &.{},
        .rows = null,
        .prompt = prompt,
        .propose = true,
        .offered = 0,
    };
    dr.absorb(&.{item}) catch |err| {
        std.log.err("inkling2 drafter absorb failed: {s}", .{@errorName(err)});
        return err;
    };
}

fn slotCommitBatch(core: ?*abi.SfCore, slot_ids: ?[*]const u32, accepted_tokens: ?[*]const u32, num_slots: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (num_slots == 0) return abi.SF_OK;
    const ids = slot_ids orelse return fail(state, abi.SF_ERR_INVALID_ARG, "slot_ids is NULL");
    const acc = accepted_tokens orelse return fail(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens is NULL");
    // Preflight validate all entries before mutating any slot.
    var i: usize = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const a = acc[i];
        if (id >= state.slots.len or !state.slots[id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "invalid slot_id in slot_commit_batch");
        var j: usize = 0;
        while (j < i) : (j += 1) {
            if (ids[j] == id) return fail(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
        }
        const s = &state.slots[id];
        if (s.verify_rows == 0) return fail(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending VERIFY_REPLAY");
        if (a > s.verify_rows) return fail(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens exceeds pending verify rows");
        if (@as(u64, s.verify_pos) + @as(u64, a) > @as(u64, state.max_seq_len)) return fail(state, abi.SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
    }
    // Apply.
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const a = acc[i];
        const s = &state.slots[id];
        const cache = s.cache.?;
        cache.commit(state.queue, a) catch |err| {
            std.log.err("inkling2 cache commit failed: {s}", .{@errorName(err)});
            return fail(state, abi.SF_ERR_BACKEND, "slot_commit_batch cache commit failed");
        };
        if (a > 0) {
            if (s.verify_taps) |buf| {
                absorbDrafter(state, s, buf, s.verify_tap_row, a, s.verify_pos, false) catch {
                    return fail(state, abi.SF_ERR_BACKEND, "slot_commit_batch drafter absorb failed");
                };
            }
        }
        s.verify_rows = 0;
        s.verify_pos = 0;
        s.verify_tap_row = 0;
        s.verify_taps = null;
    }
    return abi.SF_OK;
}

fn slotSpill(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return fail(state, abi.SF_ERR_UNSUPPORTED, "slot_spill not supported");
}

fn slotRestore(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return fail(state, abi.SF_ERR_UNSUPPORTED, "slot_restore not supported");
}

fn slotStats(core: ?*const abi.SfCore, out_stats: ?*abi.SfSlotStats) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const stats = out_stats orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkOutHeader(stats.struct_size, stats.abi_version, @sizeOf(abi.SfSlotStats));
    if (st != abi.SF_OK) return st;
    var active: u32 = 0;
    for (state.slots) |s| {
        if (s.active) active += 1;
    }
    stats.* = std.mem.zeroes(abi.SfSlotStats);
    stats.struct_size = @sizeOf(abi.SfSlotStats);
    stats.abi_version = abi.SF_ABI_VERSION;
    stats.active_slots = active;
    stats.free_slots = state.max_slots -| active;
    return abi.SF_OK;
}

fn swapHeap(state: *CoreState, a: usize, b: usize) void {
    const tl = state.heap_logits[a];
    const ti = state.heap_ids[a];
    state.heap_logits[a] = state.heap_logits[b];
    state.heap_ids[a] = state.heap_ids[b];
    state.heap_logits[b] = tl;
    state.heap_ids[b] = ti;
}
fn worse(al: f32, ai: u32, bl: f32, bi: u32) bool {
    return al < bl or (al == bl and ai > bi);
}
fn better(al: f32, ai: u32, bl: f32, bi: u32) bool {
    return al > bl or (al == bl and ai < bi);
}
fn lessEntry(_: void, a: TopEntry, b: TopEntry) bool {
    if (a.logit > b.logit) return true;
    if (a.logit < b.logit) return false;
    return a.id < b.id;
}

fn computeRow(state: *CoreState, row: []const f32, top_k: usize, out_ids: ?[*]u32, out_logits: ?[*]f32, out_lse: ?*f32) u32 {
    const V = row.len;
    var max_v: f32 = -std.math.inf(f32);
    var argmax: u32 = 0;
    for (0..V) |i| {
        const v = row[i];
        if (v > max_v) {
            max_v = v;
            argmax = @intCast(i);
        }
    }
    if (out_lse != null or top_k > 0) {
        var sum: f64 = 0.0;
        const max64: f64 = @floatCast(max_v);
        for (0..V) |i| {
            const v: f64 = @floatCast(row[i]);
            sum += @exp(v - max64);
        }
        const lse: f32 = @floatCast(max64 + @log(sum));
        if (out_lse) |p| p.* = lse;
    }
    if (top_k > 0) {
        const k = @min(top_k, V);
        var size: usize = 0;
        for (0..V) |i| {
            const v = row[i];
            const id: u32 = @intCast(i);
            if (size < k) {
                var idx = size;
                state.heap_logits[idx] = v;
                state.heap_ids[idx] = id;
                size += 1;
                while (idx > 0) {
                    const parent = (idx - 1) / 2;
                    if (worse(state.heap_logits[idx], state.heap_ids[idx], state.heap_logits[parent], state.heap_ids[parent])) {
                        swapHeap(state, idx, parent);
                        idx = parent;
                    } else break;
                }
            } else if (better(v, id, state.heap_logits[0], state.heap_ids[0])) {
                state.heap_logits[0] = v;
                state.heap_ids[0] = id;
                var idx: usize = 0;
                while (true) {
                    const l = idx * 2 + 1;
                    const r = l + 1;
                    var worst = idx;
                    if (l < size and worse(state.heap_logits[l], state.heap_ids[l], state.heap_logits[worst], state.heap_ids[worst])) worst = l;
                    if (r < size and worse(state.heap_logits[r], state.heap_ids[r], state.heap_logits[worst], state.heap_ids[worst])) worst = r;
                    if (worst == idx) break;
                    swapHeap(state, idx, worst);
                    idx = worst;
                }
            }
        }
        for (0..size) |i| state.sort_buf[i] = .{ .logit = state.heap_logits[i], .id = state.heap_ids[i] };
        std.mem.sort(TopEntry, state.sort_buf[0..size], {}, lessEntry);
        if (out_ids) |p| for (0..size) |i| {
            p[i] = state.sort_buf[i].id;
        };
        if (out_logits) |p| for (0..size) |i| {
            p[i] = state.sort_buf[i].logit;
        };
    }
    return argmax;
}

const ChunkOut = struct {
    emit_all_rows: bool = false,
    write_row_tokens: bool = false,
    top_k: usize = 0,
    row_base: usize = 0,
    out_tokens: ?[*]u32 = null,
    out_top_ids: ?[*]u32 = null,
    out_top_logits: ?[*]f32 = null,
    out_row_lse: ?[*]f32 = null,
};

fn emitRows(state: *CoreState, logits_all: []const f32, rows: usize, vocab: usize, out: ChunkOut) u32 {
    var last_am: u32 = 0;
    for (0..rows) |r| {
        const row = logits_all[r * vocab ..][0..vocab];
        const global_row = out.row_base + r;
        var ids_ptr: ?[*]u32 = null;
        var logits_ptr: ?[*]f32 = null;
        var lse_ptr: ?*f32 = null;
        if (out.top_k > 0) {
            ids_ptr = out.out_top_ids.? + global_row * out.top_k;
            logits_ptr = out.out_top_logits.? + global_row * out.top_k;
            lse_ptr = &out.out_row_lse.?[global_row];
        }
        const am = computeRow(state, row, out.top_k, ids_ptr, logits_ptr, lse_ptr);
        if (out.write_row_tokens) out.out_tokens.?[global_row] = am;
        if (r == rows - 1) last_am = am;
    }
    return last_am;
}

fn buildImageRows(spans: []const *VisionSpan, chunk_start: u32, chunk_len: u32, out: *[MAX_VISION_SPANS]fwd.ImageRows) usize {
    var count: usize = 0;
    const chunk_end = chunk_start + chunk_len;
    for (spans) |span| {
        const span_start = span.insert_pos;
        const span_end = span_start + span.tokens;
        const lo = @max(span_start, chunk_start);
        const hi = @min(span_end, chunk_end);
        if (lo >= hi) continue;
        if (count >= MAX_VISION_SPANS) break;
        out[count] = .{
            .row = lo - chunk_start,
            .rows = hi - lo,
            .buf = span.buffer,
            .off = @as(usize, lo - span_start) * 2304 * 2,
        };
        count += 1;
    }
    return count;
}

fn writeTelemetry(opt_tel: ?*abi.SfStepTelemetry, inp: *const abi.SfStepInput, elapsed: u64) void {
    if (opt_tel) |tel| {
        tel.graphs_replayed = 0;
        tel.total_launches = 0;
        tel.kv_pages_used = 0;
        tel.core_host_ns = elapsed;
        tel.gpu_step_ns = 0;
        if ((inp.flags & abi.SF_STEP_FLAG_CAPTURE_PHASE) != 0 and tel.phases != null and tel.phases_cap > 0) {
            var sample = std.mem.zeroes(abi.SfPhaseSample);
            sample.phase_id = 1;
            sample.launches = 0;
            sample.duration_ns = elapsed;
            writeCStr(&sample.name, "step");
            tel.phases[0] = sample;
            tel.phases_written = 1;
        } else {
            tel.phases_written = 0;
        }
    }
}

fn step(core: ?*abi.SfCore, in_ptr: ?*const abi.SfStepInput, out_ptr: ?*abi.SfStepOutput, opt_tel: ?*abi.SfStepTelemetry) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const inp = in_ptr orelse return fail(state, abi.SF_ERR_INVALID_ARG, "step received NULL input");
    const out = out_ptr orelse return fail(state, abi.SF_ERR_INVALID_ARG, "step received NULL output");
    if (inp.struct_size < @sizeOf(abi.SfStepInput) or out.struct_size < @sizeOf(abi.SfStepOutput)) return fail(state, abi.SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    if (opt_tel) |tel| {
        if (tel.struct_size < @sizeOf(abi.SfStepTelemetry)) return fail(state, abi.SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        if ((tel.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
    }
    if ((inp.flags & ~SUPPORTED_STEP_FLAGS) != 0) return fail(state, abi.SF_ERR_UNSUPPORTED, "unsupported or unknown SF_STEP_FLAG_* bit");
    if (inp.mode != abi.SF_STEP_PREFILL and inp.mode != abi.SF_STEP_DECODE and inp.mode != abi.SF_STEP_VERIFY_REPLAY) return fail(state, abi.SF_ERR_INVALID_ARG, "unknown SfStepMode");
    if (inp.num_slots == 0) {
        if (inp.total_tokens != 0) return fail(state, abi.SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        if (opt_tel) |tel| {
            tel.graphs_replayed = 0;
            tel.total_launches = 0;
            tel.kv_pages_used = 0;
            tel.phases_written = 0;
            tel.core_host_ns = 0;
            tel.gpu_step_ns = 0;
        }
        return abi.SF_OK;
    }
    if (inp.slot_ids == null or inp.pos_offsets == null or inp.row_counts == null) return fail(state, abi.SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    if (inp.total_tokens > 0 and inp.token_ids == null) return fail(state, abi.SF_ERR_INVALID_ARG, "token_ids is NULL with nonzero total_tokens");
    const model = state.model orelse return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const vocab: usize = model.config.text.unpadded_vocab;
    const slot_ids: [*]const u32 = @ptrCast(inp.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(inp.pos_offsets);
    const row_counts: [*]const u32 = @ptrCast(inp.row_counts);

    // Preflight.
    if (inp.num_slots > MAX_SLOTS) return fail(state, abi.SF_ERR_INVALID_ARG, "num_slots exceeds max_batch_slots");
    var total_rows: u64 = 0;
    var i: usize = 0;
    while (i < inp.num_slots) : (i += 1) {
        const id = slot_ids[i];
        var j: usize = 0;
        while (j < i) : (j += 1) {
            if (slot_ids[j] == id) return fail(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in step batch");
        }
        if (id >= state.slots.len or !state.slots[id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        const s = &state.slots[id];
        const cache = s.cache orelse return fail(state, abi.SF_ERR_INVALID_SLOT, "slot has no cache");
        const rc = row_counts[i];
        const pos = pos_offsets[i];
        if (inp.mode == abi.SF_STEP_DECODE) {
            if (rc != 1) return fail(state, abi.SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
        } else if (rc == 0) {
            return fail(state, abi.SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY and rc > MAX_VERIFY_ROWS) return fail(state, abi.SF_ERR_INVALID_ARG, "verify row count exceeds max_verify_rows");
        if (pos != cache.len) return fail(state, abi.SF_ERR_INVALID_ARG, "pos_offset must equal the slot cache length");
        if (@as(u64, pos) + @as(u64, rc) > @as(u64, state.max_seq_len)) return fail(state, abi.SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        total_rows += rc;
    }
    if (total_rows != inp.total_tokens) return fail(state, abi.SF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    if (inp.total_tokens > 0) {
        const toks: [*]const u32 = @ptrCast(inp.token_ids);
        var t: usize = 0;
        while (t < inp.total_tokens) : (t += 1) {
            if (toks[t] >= model.config.text.vocab) return fail(state, abi.SF_ERR_INVALID_ARG, "token id out of range");
        }
    }
    const no_logits = (inp.flags & abi.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
    const required_out: u64 = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY)
        total_rows
    else if (inp.mode == abi.SF_STEP_DECODE or (inp.mode == abi.SF_STEP_PREFILL and !no_logits))
        inp.num_slots
    else
        0;
    if (required_out > 0) {
        if (out.out_tokens == null or out.out_tokens_cap < required_out) return fail(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }
    const return_topk = (inp.flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0 and !no_logits;
    if (return_topk) {
        if (inp.top_k == 0 or inp.top_k > MAX_TOP_K) return fail(state, abi.SF_ERR_INVALID_ARG, "top_k must be in 1..max_top_k");
        var topk_rows: u64 = 0;
        if (inp.mode == abi.SF_STEP_PREFILL and (inp.flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0) {
            topk_rows = total_rows;
        } else if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
            topk_rows = total_rows;
        } else {
            topk_rows = inp.num_slots;
        }
        if (out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null) return fail(state, abi.SF_ERR_BUFFER_TOO_SMALL, "top-k output buffers are NULL");
        if (out.out_topk_rows_cap < topk_rows) return fail(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_topk_rows_cap too small");
    }
    const out_tokens_ptr: ?[*]u32 = if (out.out_tokens != null) @ptrCast(out.out_tokens) else null;
    const out_top_ids_ptr: ?[*]u32 = if (out.out_top_ids != null) @ptrCast(out.out_top_ids) else null;
    const out_top_logits_ptr: ?[*]f32 = if (out.out_top_logits != null) @ptrCast(out.out_top_logits) else null;
    const out_row_lse_ptr: ?[*]f32 = if (out.out_row_lse != null) @ptrCast(out.out_row_lse) else null;

    const t0 = nowNs();
    const all_toks: [*]const u32 = if (inp.token_ids != null) @ptrCast(inp.token_ids) else undefined;

    if (inp.mode == abi.SF_STEP_DECODE) {
        var segments: [MAX_SLOTS]fwd.Segment = undefined;
        var ids_buf: [MAX_SLOTS]u32 = undefined;
        const n: usize = inp.num_slots;
        var cursor_d: usize = 0;
        for (0..n) |si| {
            const id = slot_ids[si];
            const s = &state.slots[id];
            const cache = s.cache.?;
            segments[si] = .{ .cache = cache, .rows = 1 };
            ids_buf[si] = all_toks[cursor_d];
            cursor_d += row_counts[si];
        }
        const opts = fwd.Options{ .all = true, .taps = .{ .buf = state.taps_decode.?, .off = 0 } };
        fwd.runShared(model, &state.scratch_decode.?, segments[0..n], ids_buf[0..n], opts) catch |err| {
            std.log.err("inkling2 decode forward failed: {s}", .{@errorName(err)});
            return fail(state, abi.SF_ERR_BACKEND, "decode forward failed");
        };
        const logits_all = state.scratch_decode.?.logits_all.slice(f32, n * vocab);
        const top_k: usize = if (return_topk) inp.top_k else 0;
        for (0..n) |si| {
            const id = slot_ids[si];
            const s = &state.slots[id];
            const cache = s.cache.?;
            cache.len += 1;
            if (state.drafter != null) {
                absorbDrafter(state, s, state.taps_decode.?, @intCast(si), 1, pos_offsets[si], false) catch {
                    return fail(state, abi.SF_ERR_BACKEND, "decode drafter absorb failed");
                };
            }
            const row = logits_all[si * vocab ..][0..vocab];
            var ids_ptr: ?[*]u32 = null;
            var logits_ptr: ?[*]f32 = null;
            var lse_ptr: ?*f32 = null;
            if (top_k > 0) {
                ids_ptr = out_top_ids_ptr.? + si * top_k;
                logits_ptr = out_top_logits_ptr.? + si * top_k;
                lse_ptr = &out_row_lse_ptr.?[si];
            }
            const am = computeRow(state, row, top_k, ids_ptr, logits_ptr, lse_ptr);
            if (out_tokens_ptr != null) out_tokens_ptr.?[si] = am;
        }
        writeTelemetry(opt_tel, inp, nowNs() - t0);
        return abi.SF_OK;
    }

    if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
        var segments: [MAX_SLOTS]fwd.Segment = undefined;
        var ids_buf: [MAX_SLOTS * MAX_VERIFY_ROWS]u32 = undefined;
        var seg_rows: [MAX_SLOTS]u32 = undefined;
        var seg_pos: [MAX_SLOTS]u32 = undefined;
        var seg_tap_row: [MAX_SLOTS]u32 = undefined;
        const n: usize = inp.num_slots;
        var total: usize = 0;
        var cursor_v: usize = 0;
        for (0..n) |si| {
            const id = slot_ids[si];
            const s = &state.slots[id];
            const cache = s.cache.?;
            const rc: usize = row_counts[si];
            segments[si] = .{ .cache = cache, .rows = rc };
            seg_rows[si] = @intCast(rc);
            seg_pos[si] = pos_offsets[si];
            seg_tap_row[si] = @intCast(total);
            @memcpy(ids_buf[total .. total + rc], all_toks[cursor_v .. cursor_v + rc]);
            total += rc;
            cursor_v += rc;
        }
        const use_prompt = total > 64;
        const scratch = if (use_prompt) &state.scratch_prompt.? else &state.scratch_decode.?;
        const taps_buf = if (use_prompt) state.taps_prompt.? else state.taps_decode.?;
        var begun: usize = 0;
        for (0..n) |si| {
            const id = slot_ids[si];
            const s = &state.slots[id];
            s.cache.?.begin(state.queue, seg_rows[si]) catch |err| {
                for (0..begun) |j| {
                    const jid = slot_ids[j];
                    state.slots[jid].cache.?.rollback(state.queue) catch {};
                }
                std.log.err("inkling2 verify begin failed: {s}", .{@errorName(err)});
                return fail(state, abi.SF_ERR_BACKEND, "verify begin failed");
            };
            begun += 1;
        }
        const opts = fwd.Options{ .all = true, .taps = .{ .buf = taps_buf, .off = 0 } };
        fwd.runShared(model, scratch, segments[0..n], ids_buf[0..total], opts) catch |err| {
            for (0..n) |j| {
                const jid = slot_ids[j];
                state.slots[jid].cache.?.rollback(state.queue) catch {};
            }
            std.log.err("inkling2 verify forward failed: {s}", .{@errorName(err)});
            return fail(state, abi.SF_ERR_BACKEND, "verify forward failed");
        };
        const logits_all = scratch.logits_all.slice(f32, total * vocab);
        var base_row: usize = 0;
        for (0..n) |si| {
            const id = slot_ids[si];
            const s = &state.slots[id];
            const rc: usize = seg_rows[si];
            s.verify_pos = seg_pos[si];
            s.verify_rows = seg_rows[si];
            s.verify_tap_row = seg_tap_row[si];
            s.verify_taps = taps_buf;
            const chunk_out = ChunkOut{
                .emit_all_rows = true,
                .write_row_tokens = true,
                .top_k = if (return_topk) inp.top_k else 0,
                .row_base = base_row,
                .out_tokens = out_tokens_ptr,
                .out_top_ids = out_top_ids_ptr,
                .out_top_logits = out_top_logits_ptr,
                .out_row_lse = out_row_lse_ptr,
            };
            const rows_slice = logits_all[base_row * vocab ..][0 .. rc * vocab];
            _ = emitRows(state, rows_slice, rc, vocab, chunk_out);
            base_row += rc;
        }
        writeTelemetry(opt_tel, inp, nowNs() - t0);
        return abi.SF_OK;
    }

    var cursor: usize = 0;
    var global_row: usize = 0;
    i = 0;
    while (i < inp.num_slots) : (i += 1) {
        const id = slot_ids[i];
        const s = &state.slots[id];
        const cache = s.cache.?;
        const rc: usize = row_counts[i];
        const pos: u32 = pos_offsets[i];
        const toks = all_toks[cursor .. cursor + rc];
        switch (inp.mode) {
            abi.SF_STEP_PREFILL => {
                if (s.stream) |st| st.prompt_len = pos + @as(u32, @intCast(rc));
                var chunk_start: usize = 0;
                while (chunk_start < rc) {
                    const chunk_len = @min(256, rc - chunk_start);
                    const is_last = chunk_start + chunk_len == rc;
                    const need_logits = is_last and !no_logits;
                    const emit_all = need_logits and (inp.flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
                    const row_base = if (emit_all) global_row + chunk_start else i;
                    const top_k: usize = if (return_topk and (emit_all or is_last)) inp.top_k else 0;
                    const chunk_pos = pos + @as(u32, @intCast(chunk_start));
                    const chunk_toks = toks[chunk_start .. chunk_start + chunk_len];
                    var image_rows: [MAX_VISION_SPANS]fwd.ImageRows = undefined;
                    var image_count: usize = 0;
                    if (inp.vision_span_counts != null and inp.vision_spans != null) {
                        const counts: [*]const u32 = @ptrCast(inp.vision_span_counts);
                        const spans_ptr: [*]const ?*abi.SfVisionSpan = @ptrCast(inp.vision_spans);
                        var span_cursor: usize = 0;
                        for (0..i) |k| span_cursor += counts[k];
                        const nspans = counts[i];
                        var local: [MAX_VISION_SPANS]*VisionSpan = undefined;
                        const nlocal = @min(@as(usize, nspans), MAX_VISION_SPANS);
                        for (0..nlocal) |k| {
                            const raw = spans_ptr[span_cursor + k] orelse return fail(state, abi.SF_ERR_INVALID_ARG, "NULL vision span");
                            local[k] = @ptrCast(@alignCast(raw));
                        }
                        image_count = buildImageRows(local[0..nlocal], chunk_pos, @intCast(chunk_len), &image_rows);
                    }
                    const opts = fwd.Options{
                        .all = emit_all,
                        .taps = .{ .buf = state.taps_prompt.?, .off = 0 },
                        .images = image_rows[0..image_count],
                    };
                    fwd.run(model, &state.scratch_prompt.?, cache, chunk_toks, opts) catch |err| {
                        std.log.err("inkling2 prefill forward failed: {s}", .{@errorName(err)});
                        return fail(state, abi.SF_ERR_BACKEND, "prefill forward failed");
                    };
                    cache.len += chunk_len;
                    if (state.drafter != null) {
                        absorbDrafter(state, s, state.taps_prompt.?, 0, @intCast(chunk_len), chunk_pos, true) catch {
                            return fail(state, abi.SF_ERR_BACKEND, "prefill drafter absorb failed");
                        };
                    }
                    if (need_logits) {
                        if (emit_all) {
                            const logits_all = state.scratch_prompt.?.logits_all.slice(f32, chunk_len * vocab);
                            const chunk_out = ChunkOut{
                                .emit_all_rows = true,
                                .write_row_tokens = false,
                                .top_k = top_k,
                                .row_base = row_base,
                                .out_tokens = out_tokens_ptr,
                                .out_top_ids = out_top_ids_ptr,
                                .out_top_logits = out_top_logits_ptr,
                                .out_row_lse = out_row_lse_ptr,
                            };
                            const am = emitRows(state, logits_all, chunk_len, vocab, chunk_out);
                            if (is_last and out_tokens_ptr != null) out_tokens_ptr.?[i] = am;
                        } else {
                            const row = cache.logits.slice(f32, vocab);
                            var ids_ptr: ?[*]u32 = null;
                            var logits_ptr: ?[*]f32 = null;
                            var lse_ptr: ?*f32 = null;
                            if (top_k > 0) {
                                ids_ptr = out_top_ids_ptr.? + i * top_k;
                                logits_ptr = out_top_logits_ptr.? + i * top_k;
                                lse_ptr = &out_row_lse_ptr.?[i];
                            }
                            const am = computeRow(state, row, top_k, ids_ptr, logits_ptr, lse_ptr);
                            if (out_tokens_ptr != null) out_tokens_ptr.?[i] = am;
                        }
                    }
                    chunk_start += chunk_len;
                }
                global_row += rc;
            },
            abi.SF_STEP_DECODE => {
                const top_k: usize = if (return_topk) inp.top_k else 0;
                const opts = fwd.Options{ .all = false, .taps = .{ .buf = state.taps_decode.?, .off = 0 } };
                fwd.run(model, &state.scratch_decode.?, cache, toks[0..1], opts) catch |err| {
                    std.log.err("inkling2 decode forward failed: {s}", .{@errorName(err)});
                    return fail(state, abi.SF_ERR_BACKEND, "decode forward failed");
                };
                cache.len += 1;
                if (state.drafter != null) {
                    absorbDrafter(state, s, state.taps_decode.?, 0, 1, pos, false) catch {
                        return fail(state, abi.SF_ERR_BACKEND, "decode drafter absorb failed");
                    };
                }
                const row = cache.logits.slice(f32, vocab);
                var ids_ptr: ?[*]u32 = null;
                var logits_ptr: ?[*]f32 = null;
                var lse_ptr: ?*f32 = null;
                if (top_k > 0) {
                    ids_ptr = out_top_ids_ptr.? + i * top_k;
                    logits_ptr = out_top_logits_ptr.? + i * top_k;
                    lse_ptr = &out_row_lse_ptr.?[i];
                }
                const am = computeRow(state, row, top_k, ids_ptr, logits_ptr, lse_ptr);
                if (out_tokens_ptr != null) out_tokens_ptr.?[i] = am;
                global_row += 1;
            },
            abi.SF_STEP_VERIFY_REPLAY => {
                cache.begin(state.queue, rc) catch |err| {
                    std.log.err("inkling2 verify begin failed: {s}", .{@errorName(err)});
                    return fail(state, abi.SF_ERR_BACKEND, "verify begin failed");
                };
                const opts = fwd.Options{ .all = true, .taps = .{ .buf = state.taps_decode.?, .off = global_row * FEATURE_ROW_BYTES } };
                fwd.run(model, &state.scratch_decode.?, cache, toks, opts) catch |err| {
                    cache.rollback(state.queue) catch {};
                    std.log.err("inkling2 verify forward failed: {s}", .{@errorName(err)});
                    return fail(state, abi.SF_ERR_BACKEND, "verify forward failed");
                };
                s.verify_pos = pos;
                s.verify_rows = @intCast(rc);
                s.verify_tap_row = @intCast(global_row);
                s.verify_taps = state.taps_decode.?;
                const logits_all = state.scratch_decode.?.logits_all.slice(f32, rc * vocab);
                const chunk_out = ChunkOut{
                    .emit_all_rows = true,
                    .write_row_tokens = true,
                    .top_k = if (return_topk) inp.top_k else 0,
                    .row_base = global_row,
                    .out_tokens = out_tokens_ptr,
                    .out_top_ids = out_top_ids_ptr,
                    .out_top_logits = out_top_logits_ptr,
                    .out_row_lse = out_row_lse_ptr,
                };
                _ = emitRows(state, logits_all, rc, vocab, chunk_out);
                global_row += rc;
            },
            else => unreachable,
        }
        cursor += rc;
    }
    writeTelemetry(opt_tel, inp, nowNs() - t0);
    return abi.SF_OK;
}

// ---------------------------------------------------------------------------
// External drafter hooks
// ---------------------------------------------------------------------------
fn draftLoad(core: ?*abi.SfCore, params: ?*const abi.SfDraftLoadParams, out_drafter: ?*?*abi.SfDrafter, out_desc: ?*abi.SfDrafterDesc) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return fail(state, abi.SF_ERR_INVALID_ARG, "draft_load received NULL params");
    const out_d = out_drafter orelse return fail(state, abi.SF_ERR_INVALID_ARG, "draft_load received NULL out_drafter");
    const desc = out_desc orelse return fail(state, abi.SF_ERR_INVALID_ARG, "draft_load received NULL out_desc");
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (p.struct_size < @sizeOf(abi.SfDraftLoadParams)) return fail(state, abi.SF_ERR_INVALID_ARG, "SfDraftLoadParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "SfDraftLoadParams ABI major mismatch");
    if (p.drafter_dir == null) return fail(state, abi.SF_ERR_INVALID_ARG, "drafter_dir is NULL");
    if (state.drafter != null) return fail(state, abi.SF_ERR_INVALID_ARG, "drafter already loaded");
    const dir = std.mem.span(p.drafter_dir);
    const model = state.model orelse return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const d = dflash2.Drafter.init(state.allocator, state.io, state.device, model, dir) catch |err| {
        std.log.err("inkling2 drafter load failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_WEIGHTS, "failed to load DFlash2 drafter");
    };
    state.drafter = d;
    out_d.* = @ptrCast(d);
    desc.* = std.mem.zeroes(abi.SfDrafterDesc);
    desc.struct_size = @sizeOf(abi.SfDrafterDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.max_draft_width = DRAFT_MAX_WIDTH;
    desc.step1_width = DRAFT_MAX_WIDTH;
    desc.est_draft_us = @intFromFloat(@max(d.step_ms, 0.0) * 1000.0);
    desc.drafter_flags = abi.SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB | abi.SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT;
    return abi.SF_OK;
}

fn draftDestroy(core: ?*abi.SfCore, _: ?*abi.SfDrafter) callconv(.c) void {
    const state = asState(core) orelse return;
    if (state.drafter) |d| {
        d.deinit();
        state.drafter = null;
    }
}

fn draftResetSlot(core: ?*abi.SfCore, _: ?*abi.SfDrafter, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.slots.len or !state.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    resetDrafterStream(state, &state.slots[slot_id]);
    return abi.SF_OK;
}

fn draftCloneSlot(core: ?*abi.SfCore, _: ?*abi.SfDrafter, src_slot_id: u32, dst_slot_id: u32, prefix_tokens: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (src_slot_id >= state.slots.len or !state.slots[src_slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "source slot_id out of range or inactive");
    if (dst_slot_id >= state.slots.len or !state.slots[dst_slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "destination slot_id out of range or inactive");
    if (src_slot_id == dst_slot_id) return fail(state, abi.SF_ERR_INVALID_ARG, "draft_clone_slot source and destination are the same slot");
    const d = state.drafter orelse return fail(state, abi.SF_ERR_INVALID_ARG, "drafter not loaded");
    const src = &state.slots[src_slot_id];
    const dst = &state.slots[dst_slot_id];
    const src_st = src.stream orelse return fail(state, abi.SF_ERR_INVALID_ARG, "source slot has no drafter stream");
    ensureDrafterStream(state, dst) catch |err| {
        std.log.err("inkling2 drafter clone stream open failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_BACKEND, "draft_clone_slot stream open failed");
    };
    const dst_st = dst.stream orelse return fail(state, abi.SF_ERR_INVALID_ARG, "destination slot has no drafter stream");
    d.cloneStream(src_st, dst_st, prefix_tokens) catch |err| {
        std.log.err("inkling2 drafter clone failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_BACKEND, "draft_clone_slot failed");
    };
    return abi.SF_OK;
}

fn draftAbsorb(core: ?*abi.SfCore, _: ?*abi.SfDrafter, _: ?[*]const u32, _: ?[*]const u32, _: u32) callconv(.c) abi.SfStatus {
    _ = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return abi.SF_OK;
}

fn draftPropose(core: ?*abi.SfCore, _: ?*abi.SfDrafter, in_ptr: ?*const abi.SfDraftProposeInput, out_ptr: ?*abi.SfDraftProposeOutput) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const inp = in_ptr orelse return fail(state, abi.SF_ERR_INVALID_ARG, "draft_propose received NULL input");
    const out = out_ptr orelse return fail(state, abi.SF_ERR_INVALID_ARG, "draft_propose received NULL output");
    if (inp.struct_size < @sizeOf(abi.SfDraftProposeInput) or out.struct_size < @sizeOf(abi.SfDraftProposeOutput)) return fail(state, abi.SF_ERR_INVALID_ARG, "draft_propose struct_size too small");
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "draft_propose ABI mismatch");
    const d = state.drafter orelse return fail(state, abi.SF_ERR_INVALID_ARG, "drafter not loaded");
    if (inp.num_slots == 0) return abi.SF_OK;
    if (inp.slot_ids == null or inp.pos_offsets == null or inp.anchor_tokens == null or inp.target_widths == null) return fail(state, abi.SF_ERR_INVALID_ARG, "draft_propose NULL input slice");
    if (out.out_draft_tokens == null or out.out_widths == null) return fail(state, abi.SF_ERR_INVALID_ARG, "draft_propose NULL output buffer");
    const slot_ids: [*]const u32 = @ptrCast(inp.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(inp.pos_offsets);
    const anchors: [*]const u32 = @ptrCast(inp.anchor_tokens);
    const widths: [*]const u32 = @ptrCast(inp.target_widths);
    const out_tokens: [*]u32 = @ptrCast(out.out_draft_tokens);
    const out_widths: [*]u32 = @ptrCast(out.out_widths);
    if (inp.num_slots > MAX_SLOTS) return fail(state, abi.SF_ERR_INVALID_ARG, "draft_propose num_slots exceeds max_batch_slots");
    var total_depth: u64 = 0;
    var pre_i: usize = 0;
    while (pre_i < inp.num_slots) : (pre_i += 1) {
        const id = slot_ids[pre_i];
        var j: usize = 0;
        while (j < pre_i) : (j += 1) {
            if (slot_ids[j] == id) return fail(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in draft_propose");
        }
        if (id >= state.slots.len or !state.slots[id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        if (state.slots[id].stream == null) return fail(state, abi.SF_ERR_INVALID_ARG, "slot has no drafter stream");
        total_depth += @min(widths[pre_i], DRAFT_MAX_WIDTH);
    }
    if (total_depth > out.out_tokens_cap) return fail(state, abi.SF_ERR_BUFFER_TOO_SMALL, "draft_propose out_tokens_cap too small");
    var dr = d.drafter();
    var offset: usize = 0;
    var i: usize = 0;
    while (i < inp.num_slots) : (i += 1) {
        const id = slot_ids[i];
        if (id >= state.slots.len or !state.slots[id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        const s = &state.slots[id];
        const depth = @min(widths[i], DRAFT_MAX_WIDTH);
        if (depth == 0) {
            out_widths[i] = 0;
            continue;
        }
        const st = s.stream orelse return fail(state, abi.SF_ERR_INVALID_ARG, "slot has no drafter stream");
        const hold = lanes.drafter.Hold{
            .stream = st,
            .pending = anchors[i],
            .position = @as(u64, pos_offsets[i]) + 1,
            .depth = depth,
        };
        dr.hold(&.{hold}) catch |err| {
            std.log.err("inkling2 drafter hold failed: {s}", .{@errorName(err)});
            return fail(state, abi.SF_ERR_BACKEND, "drafter hold failed");
        };
        const slice = out_tokens[offset .. offset + depth];
        dr.held(&.{st}, &.{slice}) catch |err| {
            std.log.err("inkling2 drafter held failed: {s}", .{@errorName(err)});
            return fail(state, abi.SF_ERR_BACKEND, "drafter held failed");
        };
        out_widths[i] = depth;
        offset += depth;
    }
    return abi.SF_OK;
}

fn draftSpill(core: ?*abi.SfCore, _: ?*abi.SfDrafter, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return fail(state, abi.SF_ERR_UNSUPPORTED, "draft_spill not supported");
}

fn draftRestore(core: ?*abi.SfCore, _: ?*abi.SfDrafter, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return fail(state, abi.SF_ERR_UNSUPPORTED, "draft_restore not supported");
}

// ---------------------------------------------------------------------------
// Vision hooks
// ---------------------------------------------------------------------------
fn visionEncode(core: ?*abi.SfCore, in_ptr: ?*const abi.SfVisionInput, out_span: ?*?*abi.SfVisionSpan) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const inp = in_ptr orelse return fail(state, abi.SF_ERR_INVALID_ARG, "vision_encode received NULL input");
    const out = out_span orelse return fail(state, abi.SF_ERR_INVALID_ARG, "vision_encode received NULL out_span");
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (inp.struct_size < @sizeOf(abi.SfVisionInput)) return fail(state, abi.SF_ERR_INVALID_ARG, "SfVisionInput.struct_size too small");
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "SfVisionInput ABI mismatch");
    if (inp.data == null) return fail(state, abi.SF_ERR_INVALID_ARG, "vision data is NULL");
    if (inp.dtype != abi.SF_DTYPE_U8 or inp.channels != 3) return fail(state, abi.SF_ERR_UNSUPPORTED, "vision_encode supports U8 RGB pixels only");
    const w: usize = inp.width;
    const h: usize = inp.height;
    if (w == 0 or h == 0) return fail(state, abi.SF_ERR_INVALID_ARG, "vision width/height must be positive");
    const need = w * h * 3;
    if (inp.data_bytes < need) return fail(state, abi.SF_ERR_INVALID_ARG, "vision data_bytes too small");
    const model = state.model orelse return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (state.vision == null) {
        const dir = state.model_dir orelse return fail(state, abi.SF_ERR_INVALID_ARG, "model dir unavailable");
        state.vision = vision.Tower.load(state.allocator, state.io, dir, state.device, state.queue, &model.config, .{ .max_tokens = 4096 }) catch |err| {
            std.log.err("inkling2 vision tower load failed: {s}", .{@errorName(err)});
            return fail(state, abi.SF_ERR_WEIGHTS, "failed to load vision tower");
        };
    }
    const raw: [*]const u8 = @ptrCast(inp.data.?);
    const bytes = raw[0..need];
    const rgb = picture.Rgb{ .width = w, .height = h, .pixels = @constCast(bytes) };
    const hash = std.hash.Wyhash.hash(0, bytes);
    const prepared = vision_image.fromRgb(state.allocator, rgb, hash, 4096) catch |err| {
        std.log.err("inkling2 vision prepare failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_INVALID_ARG, "failed to prepare image");
    };
    defer state.allocator.free(prepared.pixels);
    const buf = state.vision.?.encodeInput(prepared.pixels, prepared.gh, prepared.gw) catch |err| {
        std.log.err("inkling2 vision encode failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_BACKEND, "vision encode failed");
    };
    const span = state.allocator.create(VisionSpan) catch {
        buf.deinit();
        return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate vision span");
    };
    span.* = .{ .buffer = buf, .tokens = prepared.tokens, .insert_pos = inp.insert_token_pos, .hash = prepared.hash };
    out.* = @ptrCast(span);
    return abi.SF_OK;
}

fn visionSpanFree(core: ?*abi.SfCore, span: ?*abi.SfVisionSpan) callconv(.c) void {
    const state = asState(core) orelse return;
    const raw = span orelse return;
    const s: *VisionSpan = @ptrCast(@alignCast(raw));
    s.buffer.deinit();
    state.allocator.destroy(s);
}

// ---------------------------------------------------------------------------
// Warmup extension
// ---------------------------------------------------------------------------
const WarmupExt = extern struct {
    header: abi.SfExtensionHeader,
    core_warmup: ?*const fn (?*abi.SfCore, ?*abi.SfDrafter, ?*const abi.SfWarmupParamsV1) callconv(.c) abi.SfStatus,
};

fn coreWarmup(core: ?*abi.SfCore, _: ?*abi.SfDrafter, params: ?*const abi.SfWarmupParamsV1) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (params) |p| {
        if (p.struct_size < @sizeOf(abi.SfWarmupParamsV1)) return fail(state, abi.SF_ERR_INVALID_ARG, "SfWarmupParamsV1.struct_size too small");
        if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "SfWarmupParamsV1 ABI mismatch");
    }
    var slot_id: u32 = 0;
    allocSlot(state, &slot_id) catch return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "warmup slot allocation failed");
    const s = &state.slots[slot_id];
    const model = state.model.?;
    const warm_tokens = [_]u32{ 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007 };
    fwd.run(model, &state.scratch_decode.?, s.cache.?, &warm_tokens, .{ .all = false }) catch {
        slotFreeInternal(state, s);
        return fail(state, abi.SF_ERR_BACKEND, "warmup forward failed");
    };
    slotFreeInternal(state, s);
    return abi.SF_OK;
}

const WARMUP_EXT = WarmupExt{
    .header = .{ .struct_size = @sizeOf(WarmupExt), .abi_version = abi.SF_ABI_VERSION },
    .core_warmup = coreWarmup,
};

export fn sf_core_query_extension_v1(ext_id: ?[*:0]const u8) callconv(.c) ?*const anyopaque {
    const id = ext_id orelse return null;
    const name = std.mem.span(id);
    if (std.mem.eql(u8, name, "subframe.warmup.v1")) return @ptrCast(&WARMUP_EXT);
    return null;
}

const CORE_VTABLE_V1: abi.SfCoreVtableV1 = .{
    .struct_size = @sizeOf(abi.SfCoreVtableV1),
    .abi_version = abi.SF_ABI_VERSION,
    .probe_caps = probeCaps,
    .core_create = coreCreate,
    .core_load_weights = coreLoadWeights,
    .core_describe = coreDescribe,
    .core_capabilities_json = coreCapabilitiesJson,
    .core_destroy = coreDestroy,
    .core_last_error = coreLastError,
    .slot_alloc = slotAlloc,
    .slot_free = slotFree,
    .slot_reset = slotReset,
    .slot_clone_cow = slotCloneCow,
    .slot_snapshot = slotSnapshot,
    .slot_commit_batch = slotCommitBatch,
    .slot_rollback = slotRollback,
    .slot_spill = slotSpill,
    .slot_restore = slotRestore,
    .slot_stats = slotStats,
    .step = step,
    .draft_load = draftLoad,
    .draft_destroy = draftDestroy,
    .draft_reset_slot = draftResetSlot,
    .draft_clone_slot = draftCloneSlot,
    .draft_absorb = draftAbsorb,
    .draft_propose = draftPropose,
    .draft_spill = draftSpill,
    .draft_restore = draftRestore,
    .vision_encode = visionEncode,
    .vision_span_free = visionSpanFree,
};

export fn sf_core_export_v1() callconv(.c) *const abi.SfCoreVtableV1 {
    return &CORE_VTABLE_V1;
}
