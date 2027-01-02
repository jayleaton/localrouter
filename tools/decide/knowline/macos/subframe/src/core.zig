//! SubFrame C11 ABI v1.0-candidate core for KnowLine-4B (Qwen3.5-4B hybrid) on Metal.
const std = @import("std");
const abi = @import("subframe_abi");
const metal = @import("metal.zig");
const sf = @import("safetensors.zig");
const model = @import("model.zig");
const forward = @import("forward.zig");

const MODEL_ID = "knowline-4b";
const MAX_SLOTS: u32 = 16;
const DEFAULT_SEQ_LEN: u32 = 8192;
const WEIGHTS_BYTES: u64 = 8411510272 + 24 * 2 * 64 * 2560 * 2;
const CAPS_JSON = "{\"backend\":\"metal\",\"lang\":\"zig\",\"model_id\":\"knowline-4b\",\"architecture\":\"qwen3_5\",\"hidden_size\":2560,\"layers\":32,\"vocab_size\":248320,\"capabilities\":[\"logits_topk\",\"batched_prefill\",\"deterministic\",\"recurrent_ssm\",\"conv_ring\"],\"extensions\":[\"subframe.warmup.v1\",\"knowline.systemone.v1\"]}";

const SUPPORTED_STEP_FLAGS: u32 =
    abi.SF_STEP_FLAG_DETERMINISTIC |
    abi.SF_STEP_FLAG_RETURN_TOPK |
    abi.SF_STEP_FLAG_CAPTURE_PHASE |
    abi.SF_STEP_FLAG_ALL_ROW_LOGITS |
    abi.SF_STEP_FLAG_PREFILL_NO_LOGITS;

const CoreState = struct {
    allocator: std.mem.Allocator,
    device: metal.Device,
    queue: metal.Queue,
    checkpoint: ?sf.Checkpoint = null,
    engine: ?forward.Engine = null,
    max_slots: u32 = 4,
    max_seq_len: u32 = DEFAULT_SEQ_LEN,
    loaded: bool = false,
    last_error: [256]u8 = @splat(0),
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
        writeCStr(&g_thread_err, "knowline core only exposes device 0");
        return abi.SF_ERR_INVALID_ARG;
    }
    const device = metal.Device.init() catch {
        writeCStr(&g_thread_err, "no Metal device");
        return abi.SF_ERR_BACKEND;
    };
    defer device.deinit();
    const os = metal.osVersion();
    isa.* = std.mem.zeroes(abi.SfIsaCaps);
    isa.struct_size = @sizeOf(abi.SfIsaCaps);
    isa.abi_version = abi.SF_ABI_VERSION;
    isa.backend_kind = abi.SF_BACKEND_METAL;
    isa.arch_id = device.generation();
    isa.arch_variant = 0;
    isa.wave_size = 32;
    isa.feature_flags = abi.SF_ISA_FEAT_BF16_MMA | abi.SF_ISA_FEAT_METAL_TENSOR_UNIT;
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
        writeCStr(&g_thread_err, "knowline core only exposes device 0");
        return abi.SF_ERR_INVALID_ARG;
    }
    const allocator = std.heap.c_allocator;
    const state = allocator.create(CoreState) catch {
        writeCStr(&g_thread_err, "out of memory allocating SfCore");
        return abi.SF_ERR_OUT_OF_MEMORY;
    };
    state.* = .{ .allocator = allocator, .device = undefined, .queue = undefined };
    state.device = metal.Device.init() catch {
        allocator.destroy(state);
        writeCStr(&g_thread_err, "no Metal device");
        return abi.SF_ERR_BACKEND;
    };
    state.queue = state.device.queue() catch {
        state.device.deinit();
        allocator.destroy(state);
        writeCStr(&g_thread_err, "no Metal command queue");
        return abi.SF_ERR_BACKEND;
    };
    state.max_slots = if (p.max_batch_slots == 0 or p.max_batch_slots > MAX_SLOTS) MAX_SLOTS else p.max_batch_slots;
    const req_seq = if (p.max_seq_len == 0) DEFAULT_SEQ_LEN else p.max_seq_len;
    if (req_seq > model.max_seq_limit) {
        state.queue.deinit();
        state.device.deinit();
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
    std.debug.print("knowline: loading checkpoint from {s}\n", .{dir});
    var ckpt = sf.Checkpoint.load(state.allocator, state.device, dir) catch |err| {
        std.log.err("knowline checkpoint load failed: {s}", .{@errorName(err)});
        return fail(state, abi.SF_ERR_WEIGHTS, "failed to load checkpoint tensors");
    };
    errdefer ckpt.deinit();
    std.debug.print("knowline: checkpoint loaded, tensors={d}\n", .{ckpt.tensors.count()});
    const weights = model.load(state.allocator, state.device, &ckpt) catch |err| {
        std.log.err("knowline weight validation failed: {s}", .{@errorName(err)});
        ckpt.deinit();
        return fail(state, abi.SF_ERR_WEIGHTS, "checkpoint does not match KnowLine-4B geometry");
    };
    std.debug.print("knowline: weights validated, initializing engine\n", .{});
    const eng = forward.Engine.init(state.allocator, state.device, state.queue, weights, state.max_seq_len, state.max_slots) catch |err| {
        std.log.err("knowline engine init failed: {s}", .{@errorName(err)});
        ckpt.deinit();
        return fail(state, abi.SF_ERR_BACKEND, "failed to initialize Metal kernels and scratch");
    };
    std.debug.print("knowline: engine ready\n", .{});
    state.checkpoint = ckpt;
    state.engine = eng;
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
    desc.execution_kind = abi.SF_EXEC_CAUSAL_LM;
    desc.weight_format = abi.SF_FMT_BF16;
    desc.physical_layers = model.layers;
    desc.execution_steps = model.layers;
    desc.vocab_size = model.vocab;
    desc.max_seq_len = state.max_seq_len;
    desc.kv_page_tokens = 16;
    desc.max_batch_slots = state.max_slots;
    desc.max_draft_width = 0;
    desc.vision_placement = abi.SF_VISION_NONE;
    desc.state_flags = abi.SF_STATE_PAGED_KV | abi.SF_STATE_RECURRENT_SSM | abi.SF_STATE_RECURRENT_REPLAY | abi.SF_STATE_CONV_RING;
    desc.core_cap_flags = abi.SF_CORE_CAP_LOGITS_TOPK | abi.SF_CORE_CAP_BATCHED_PREFILL | abi.SF_CORE_CAP_DETERMINISTIC;
    desc.weights_bytes = WEIGHTS_BYTES;
    if (state.engine) |*eng| {
        desc.kv_pool_bytes = @as(u64, state.max_slots) * eng.kv_bytes;
        desc.recurrent_pool_bytes = @as(u64, state.max_slots) * (eng.conv_bytes + eng.gdn_bytes);
        desc.scratch_arena_bytes = eng.scratchBytes();
    }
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
    if (state.engine) |*eng| eng.deinit();
    if (state.checkpoint) |*ckpt| ckpt.deinit();
    state.queue.deinit();
    state.device.deinit();
    state.allocator.destroy(state);
}

fn coreLastError(core: ?*const abi.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core)) |state| return @ptrCast(&state.last_error);
    return @ptrCast(&g_thread_err);
}

fn slotAlloc(core: ?*abi.SfCore, out_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return fail(state, abi.SF_ERR_INVALID_ARG, "slot_alloc received NULL out_slot_id");
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const eng = &state.engine.?;
    eng.slotAlloc(out) catch |err| switch (err) {
        error.NoFreeSlots => return fail(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots"),
        else => return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate slot buffers"),
    };
    return abi.SF_OK;
}

fn slotFree(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const eng = &state.engine.?;
    if (slot_id >= eng.max_slots or !eng.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    eng.slotFree(&eng.slots[slot_id]);
    return abi.SF_OK;
}

fn slotReset(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const eng = &state.engine.?;
    if (slot_id >= eng.max_slots or !eng.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    eng.slotReset(&eng.slots[slot_id]) catch return fail(state, abi.SF_ERR_BACKEND, "slot_reset GPU clear failed");
    return abi.SF_OK;
}

fn slotCloneCow(core: ?*abi.SfCore, _: u32, _: u32, _: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return fail(state, abi.SF_ERR_UNSUPPORTED, "slot_clone_cow not supported");
}

fn slotSnapshot(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const eng = &state.engine.?;
    if (slot_id >= eng.max_slots or !eng.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    eng.slotSnapshot(&eng.slots[slot_id]) catch return fail(state, abi.SF_ERR_BACKEND, "slot_snapshot failed");
    return abi.SF_OK;
}

fn slotCommitBatch(core: ?*abi.SfCore, slot_ids: ?[*]const u32, accepted_tokens: ?[*]const u32, num_slots: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (num_slots == 0) return abi.SF_OK;
    const ids = slot_ids orelse return fail(state, abi.SF_ERR_INVALID_ARG, "slot_ids is NULL");
    const acc = accepted_tokens orelse return fail(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens is NULL");
    const eng = &state.engine.?;
    // Preflight validate all entries before mutating any slot.
    var i: usize = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const a = acc[i];
        if (id >= eng.max_slots or !eng.slots[id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "invalid slot_id in slot_commit_batch");
        var j: usize = 0;
        while (j < i) : (j += 1) {
            if (ids[j] == id) return fail(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
        }
        const s = &eng.slots[id];
        if (s.pending_verify_rows == 0) return fail(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending VERIFY_REPLAY");
        if (a > s.pending_verify_rows) return fail(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens exceeds pending verify rows");
        if (@as(u64, s.verify_pos) + @as(u64, a) > @as(u64, eng.max_seq_len)) return fail(state, abi.SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
    }
    // Apply.
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const a = acc[i];
        const s = &eng.slots[id];
        const pending = s.pending_verify_rows;
        if (a == 0) {
            eng.restoreBackup(s) catch return fail(state, abi.SF_ERR_BACKEND, "commit rollback failed");
            s.seq_len = s.verify_pos;
        } else if (a == pending) {
            s.seq_len = s.verify_pos + a;
        } else {
            eng.restoreBackup(s) catch return fail(state, abi.SF_ERR_BACKEND, "commit rollback failed");
            const toks = s.verify_tokens[0..@intCast(a)];
            _ = eng.runChunk(s, toks, s.verify_pos, @intCast(a), false, .{}) catch return fail(state, abi.SF_ERR_BACKEND, "commit replay failed");
            s.seq_len = s.verify_pos + a;
        }
        s.pending_verify_rows = 0;
    }
    return abi.SF_OK;
}

fn slotRollback(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const eng = &state.engine.?;
    if (slot_id >= eng.max_slots or !eng.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    eng.slotRollback(&eng.slots[slot_id]) catch return fail(state, abi.SF_ERR_BACKEND, "slot_rollback failed");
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
    if (state.engine) |*eng| {
        for (eng.slots) |s| {
            if (s.active) active += 1;
        }
    }
    stats.* = std.mem.zeroes(abi.SfSlotStats);
    stats.struct_size = @sizeOf(abi.SfSlotStats);
    stats.abi_version = abi.SF_ABI_VERSION;
    stats.active_slots = active;
    stats.free_slots = state.max_slots -| active;
    return abi.SF_OK;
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
    const eng = &state.engine.?;
    const slot_ids: [*]const u32 = @ptrCast(inp.slot_ids);
    const pos_offsets: [*]const u32 = @ptrCast(inp.pos_offsets);
    const row_counts: [*]const u32 = @ptrCast(inp.row_counts);

    // Preflight: slots, counts, positions, tokens.
    var total_rows: u64 = 0;
    var i: usize = 0;
    while (i < inp.num_slots) : (i += 1) {
        const id = slot_ids[i];
        if (id >= eng.max_slots or !eng.slots[id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        const rc = row_counts[i];
        const pos = pos_offsets[i];
        if (inp.mode == abi.SF_STEP_DECODE) {
            if (rc != 1) return fail(state, abi.SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
        } else if (rc == 0) {
            return fail(state, abi.SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY and rc > forward.max_verify_rows) return fail(state, abi.SF_ERR_INVALID_ARG, "verify row count exceeds max_verify_rows");
        if (pos != eng.slots[id].seq_len) return fail(state, abi.SF_ERR_INVALID_ARG, "pos_offset must equal the slot sequence length");
        if (@as(u64, pos) + @as(u64, rc) > @as(u64, eng.max_seq_len)) return fail(state, abi.SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        total_rows += rc;
    }
    if (total_rows != inp.total_tokens) return fail(state, abi.SF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    if (inp.total_tokens > 0) {
        const toks: [*]const u32 = @ptrCast(inp.token_ids);
        var t: usize = 0;
        while (t < inp.total_tokens) : (t += 1) {
            if (toks[t] >= model.vocab) return fail(state, abi.SF_ERR_INVALID_ARG, "token id out of range");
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
        if (inp.top_k == 0 or inp.top_k > forward.max_top_k) return fail(state, abi.SF_ERR_INVALID_ARG, "top_k must be in 1..max_top_k");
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
    if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
        i = 0;
        while (i < inp.num_slots) : (i += 1) {
            eng.ensureBackup(&eng.slots[slot_ids[i]]) catch return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate verify backup buffer");
        }
    }

    const out_tokens_ptr: ?[*]u32 = if (out.out_tokens != null) @ptrCast(out.out_tokens) else null;
    const out_top_ids_ptr: ?[*]u32 = if (out.out_top_ids != null) @ptrCast(out.out_top_ids) else null;
    const out_top_logits_ptr: ?[*]f32 = if (out.out_top_logits != null) @ptrCast(out.out_top_logits) else null;
    const out_row_lse_ptr: ?[*]f32 = if (out.out_row_lse != null) @ptrCast(out.out_row_lse) else null;
    const t0 = nowNs();
    var cursor: usize = 0;
    var global_row: usize = 0;
    i = 0;
    while (i < inp.num_slots) : (i += 1) {
        const id = slot_ids[i];
        const s = &eng.slots[id];
        const rc: usize = row_counts[i];
        const pos: u32 = pos_offsets[i];
        const all_toks: [*]const u32 = @ptrCast(inp.token_ids);
        const toks = all_toks[cursor .. cursor + rc];
        switch (inp.mode) {
            abi.SF_STEP_PREFILL => {
                var chunk_start: usize = 0;
                while (chunk_start < rc) {
                    const chunk_len = @min(eng.chunk_rows, rc - chunk_start);
                    const is_last = chunk_start + chunk_len == rc;
                    const need_logits = is_last and !no_logits;
                    const emit_all = need_logits and (inp.flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
                    const row_base = if (emit_all) global_row + chunk_start else i;
                    const top_k: usize = if (return_topk and (emit_all or is_last)) inp.top_k else 0;
                    const chunk_out = forward.ChunkOut{
                        .emit_all_rows = emit_all,
                        .write_row_tokens = false,
                        .top_k = top_k,
                        .row_base = row_base,
                        .out_tokens = out_tokens_ptr,
                        .out_top_ids = out_top_ids_ptr,
                        .out_top_logits = out_top_logits_ptr,
                        .out_row_lse = out_row_lse_ptr,
                        .slot_token_index = null,
                    };
                    const am = eng.runChunk(s, toks[chunk_start .. chunk_start + chunk_len], pos + @as(u32, @intCast(chunk_start)), chunk_len, need_logits, chunk_out) catch return fail(state, abi.SF_ERR_BACKEND, "prefill forward failed");
                    if (is_last and !no_logits and out_tokens_ptr != null) out_tokens_ptr.?[i] = am;
                    chunk_start += chunk_len;
                }
                s.seq_len = pos + @as(u32, @intCast(rc));
                global_row += rc;
            },
            abi.SF_STEP_DECODE => {
                const top_k: usize = if (return_topk) inp.top_k else 0;
                const chunk_out = forward.ChunkOut{
                    .emit_all_rows = false,
                    .write_row_tokens = false,
                    .top_k = top_k,
                    .row_base = i,
                    .out_tokens = out_tokens_ptr,
                    .out_top_ids = out_top_ids_ptr,
                    .out_top_logits = out_top_logits_ptr,
                    .out_row_lse = out_row_lse_ptr,
                    .slot_token_index = null,
                };
                const am = eng.runChunk(s, toks[0..1], pos, 1, true, chunk_out) catch return fail(state, abi.SF_ERR_BACKEND, "decode forward failed");
                if (out_tokens_ptr != null) out_tokens_ptr.?[i] = am;
                s.seq_len = pos + 1;
                global_row += 1;
            },
            abi.SF_STEP_VERIFY_REPLAY => {
                eng.saveBackup(s) catch return fail(state, abi.SF_ERR_BACKEND, "verify backup failed");
                s.verify_pos = pos;
                s.pending_verify_rows = @intCast(rc);
                for (0..rc) |r| s.verify_tokens[r] = toks[r];
                const top_k: usize = if (return_topk) inp.top_k else 0;
                const chunk_out = forward.ChunkOut{
                    .emit_all_rows = true,
                    .write_row_tokens = true,
                    .top_k = top_k,
                    .row_base = global_row,
                    .out_tokens = out.out_tokens,
                    .out_top_ids = out.out_top_ids,
                    .out_top_logits = out.out_top_logits,
                    .out_row_lse = out.out_row_lse,
                    .slot_token_index = null,
                };
                _ = eng.runChunk(s, toks, pos, rc, true, chunk_out) catch return fail(state, abi.SF_ERR_BACKEND, "verify forward failed");
                global_row += rc;
            },
            else => unreachable,
        }
        cursor += rc;
    }
    const elapsed = nowNs() - t0;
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
    return abi.SF_OK;
}

// ---------------------------------------------------------------------------
// Extensions
// ---------------------------------------------------------------------------
const WarmupExt = extern struct {
    header: abi.SfExtensionHeader,
    core_warmup: ?*const fn (?*abi.SfCore, ?*abi.SfDrafter, ?*const abi.SfWarmupParamsV1) callconv(.c) abi.SfStatus,
};

const SystemoneExt = extern struct {
    header: abi.SfExtensionHeader,
    label_logits: ?*const fn (?*abi.SfCore, u32, ?[*]const u32, u32, ?[*]f32) callconv(.c) abi.SfStatus,
};

fn coreWarmup(core: ?*abi.SfCore, _: ?*abi.SfDrafter, params: ?*const abi.SfWarmupParamsV1) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    if (params) |p| {
        if (p.struct_size < @sizeOf(abi.SfWarmupParamsV1)) return fail(state, abi.SF_ERR_INVALID_ARG, "SfWarmupParamsV1.struct_size too small");
        if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return fail(state, abi.SF_ERR_ABI_MISMATCH, "SfWarmupParamsV1 ABI mismatch");
    }
    const eng = &state.engine.?;
    var slot_id: u32 = 0;
    eng.slotAlloc(&slot_id) catch return fail(state, abi.SF_ERR_OUT_OF_MEMORY, "warmup slot allocation failed");
    const s = &eng.slots[slot_id];
    const warm_tokens = [_]u32{ 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007 };
    _ = eng.runChunk(s, &warm_tokens, 0, warm_tokens.len, true, .{}) catch {
        eng.slotFree(s);
        return fail(state, abi.SF_ERR_BACKEND, "warmup forward failed");
    };
    eng.slotFree(s);
    return abi.SF_OK;
}

fn labelLogits(core: ?*abi.SfCore, slot_id: u32, label_ids: ?[*]const u32, n_labels: u32, out_logits: ?[*]f32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (!state.loaded) return fail(state, abi.SF_ERR_INVALID_ARG, "weights not loaded");
    const ids = label_ids orelse return fail(state, abi.SF_ERR_INVALID_ARG, "label_ids is NULL");
    const out = out_logits orelse return fail(state, abi.SF_ERR_INVALID_ARG, "out_logits is NULL");
    const eng = &state.engine.?;
    if (slot_id >= eng.max_slots or !eng.slots[slot_id].active) return fail(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const s = &eng.slots[slot_id];
    const buf = s.last_logits orelse return fail(state, abi.SF_ERR_INVALID_ARG, "no logits computed for slot");
    const src = buf.slice(u16, model.vocab);
    var i: u32 = 0;
    while (i < n_labels) : (i += 1) {
        const id = ids[i];
        if (id >= model.vocab) return fail(state, abi.SF_ERR_INVALID_ARG, "label id out of range");
        out[i] = forward.bf16ToF32(src[id]);
    }
    return abi.SF_OK;
}

const WARMUP_EXT = WarmupExt{
    .header = .{ .struct_size = @sizeOf(WarmupExt), .abi_version = abi.SF_ABI_VERSION },
    .core_warmup = coreWarmup,
};
const SYSTEMONE_EXT = SystemoneExt{
    .header = .{ .struct_size = @sizeOf(SystemoneExt), .abi_version = abi.SF_ABI_VERSION },
    .label_logits = labelLogits,
};

export fn sf_core_query_extension_v1(ext_id: ?[*:0]const u8) callconv(.c) ?*const anyopaque {
    const id = ext_id orelse return null;
    const name = std.mem.span(id);
    if (std.mem.eql(u8, name, "subframe.warmup.v1")) return @ptrCast(&WARMUP_EXT);
    if (std.mem.eql(u8, name, "knowline.systemone.v1")) return @ptrCast(&SYSTEMONE_EXT);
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
    .draft_load = null,
    .draft_destroy = null,
    .draft_reset_slot = null,
    .draft_clone_slot = null,
    .draft_absorb = null,
    .draft_propose = null,
    .draft_spill = null,
    .draft_restore = null,
    .vision_encode = null,
    .vision_span_free = null,
};

export fn sf_core_export_v1() callconv(.c) *const abi.SfCoreVtableV1 {
    return &CORE_VTABLE_V1;
}
