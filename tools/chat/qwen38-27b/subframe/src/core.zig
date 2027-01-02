const std = @import("std");
const abi = @import("subframe_abi");
const q = @import("qwen27");
const mtl = @import("metal");
const core = @import("core");
const tree_round = @import("tree_round");
const tree_round_gpu = @import("tree_round_gpu");
const tree_commit_gpu = @import("tree_commit_gpu");
const bf16_topk = @import("bf16_topk");

const MODEL_ID: []const u8 = "qwen3.8-27b-subframe-metal";
const MAX_SLOTS_CAP: usize = 16;
const MAX_DRAFT_WIDTH: u32 = 15;
const MAX_TOP_K: u32 = 64;
const DRAFTER_MAX_WIDTH: u32 = 7;
const MAX_VERIFY_ROWS: usize = MAX_DRAFT_WIDTH + 1;
const SUPPORTED_STEP_FLAGS: u32 =
    abi.SF_STEP_FLAG_DETERMINISTIC |
    abi.SF_STEP_FLAG_RETURN_TOPK |
    abi.SF_STEP_FLAG_CAPTURE_PHASE |
    abi.SF_STEP_FLAG_ALL_ROW_LOGITS |
    abi.SF_STEP_FLAG_PREFILL_NO_LOGITS |
    abi.SF_STEP_FLAG_USE_MTP;

const STEP_ARENA_BYTES: usize = 64 << 20;
const VERIFY_ARENA_BYTES: usize = 64 << 20;

const AllocMode = enum { persistent, step, verify };

const ScratchAllocator = struct {
    mode: AllocMode = .persistent,
    persistent: std.mem.Allocator = std.heap.c_allocator,
    step_buf: []u8 = &.{},
    step_pos: usize = 0,
    verify_buf: []u8 = &.{},
    verify_pos: usize = 0,
    heap_allocs: u64 = 0,
    heap_frees: u64 = 0,
    arena_allocs: u64 = 0,
    arena_frees: u64 = 0,

    fn allocator(self: *ScratchAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = std.mem.Allocator.VTable{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    fn allocFn(ptr: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *ScratchAllocator = @ptrCast(@alignCast(ptr));
        if (self.mode == .persistent) {
            self.heap_allocs += 1;
            return self.persistent.vtable.alloc(self.persistent.ptr, len, alignment, ret_addr);
        }
        const buf = if (self.mode == .step) self.step_buf else self.verify_buf;
        const pos_ptr = if (self.mode == .step) &self.step_pos else &self.verify_pos;
        const start = alignment.forward(pos_ptr.*);
        const end = std.math.add(usize, start, len) catch return null;
        if (end > buf.len) return null;
        pos_ptr.* = end;
        self.arena_allocs += 1;
        return buf.ptr + start;
    }

    fn resizeFn(ptr: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *ScratchAllocator = @ptrCast(@alignCast(ptr));
        if (self.mode == .persistent) {
            return self.persistent.vtable.resize(self.persistent.ptr, memory, alignment, new_len, ret_addr);
        }
        return new_len <= memory.len;
    }

    fn remapFn(ptr: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *ScratchAllocator = @ptrCast(@alignCast(ptr));
        if (self.mode == .persistent) {
            return self.persistent.vtable.remap(self.persistent.ptr, memory, alignment, new_len, ret_addr);
        }
        return null;
    }

    fn freeFn(ptr: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *ScratchAllocator = @ptrCast(@alignCast(ptr));
        if (self.mode == .persistent) {
            self.heap_frees += 1;
            self.persistent.vtable.free(self.persistent.ptr, memory, alignment, ret_addr);
        } else {
            self.arena_frees += 1;
        }
    }

    fn resetStep(self: *ScratchAllocator) void {
        self.mode = .step;
        self.step_pos = 0;
    }

    fn resetVerify(self: *ScratchAllocator) void {
        self.mode = .verify;
        self.verify_pos = 0;
    }

    fn persistentMode(self: *ScratchAllocator) void {
        self.mode = .persistent;
    }
};

const PendingVerify = struct {
    round: *q.round_plan.Round,
    n: u32,
    slots: [MAX_SLOTS_CAP]u32 = @splat(0),
    firsts: [MAX_SLOTS_CAP]u32 = @splat(0),
    rows: [MAX_SLOTS_CAP]u32 = @splat(0),
    pos0: [MAX_SLOTS_CAP]u32 = @splat(0),
};

const LastTaps = struct {
    n: u32,
    slots: [MAX_SLOTS_CAP]u32 = @splat(0),
    firsts: [MAX_SLOTS_CAP]u32 = @splat(0),
    rows: [MAX_SLOTS_CAP]u32 = @splat(0),
};

const DrafterState = struct {
    model: *q.dflash.runtime_model.Model,
    contexts: [MAX_SLOTS_CAP]?*q.dflash.runtime_model.Context = @splat(null),
    gather: mtl.Buffer,
    gather_stride: usize,
    gather_rows: u32,
    max_slots: u32,
    owns_model: bool = true,
};

const CoreState = struct {
    allocator: std.mem.Allocator,
    threaded: std.Io.Threaded = std.Io.Threaded.init_single_threaded,
    device_index: u32 = 0,
    max_slots: u32 = 1,
    max_seq_len: u32 = 4096,
    capacity: u32 = 0,
    rows: u32 = 0,
    loaded: bool = false,
    model: ?*q.model.Model = null,
    runner: ?*q.decode_round.Runner = null,
    drafter: ?*DrafterState = null,
    active: [MAX_SLOTS_CAP]bool = @splat(false),
    drafter_synced: [MAX_SLOTS_CAP]bool = @splat(false),
    snapshots: [MAX_SLOTS_CAP]?*q.snapshot.State = @splat(null),
    pending: ?PendingVerify = null,
    last_taps: ?LastTaps = null,
    last_taps_absorbed: bool = false,
    scratch: ScratchAllocator = .{},
    argmax_ops: ?tree_round_gpu.Ops = null,
    picks: ?mtl.Buffer = null,
    matcher: ?q.dflash.round_gpu.Matcher = null,
    commit_ops: ?tree_commit_gpu.Ops = null,
    weights_bytes: u64 = 0,
    kv_pool_bytes: u64 = 0,
    recurrent_pool_bytes: u64 = 0,
    last_error: [256]u8 = @splat(0),
    step_heap_allocs: u64 = 0,
    step_arena_allocs: u64 = 0,

    fn deinit(self: *CoreState) void {
        self.scratch.persistentMode();
        if (self.drafter) |d| {
            self.destroyDrafter(d);
            self.drafter = null;
        }
        for (&self.snapshots) |*s| if (s.*) |st| {
            q.snapshot.drop(self.allocator, st);
            s.* = null;
        };
        if (self.pending) |p| {
            p.round.deinit();
            self.pending = null;
        }
        if (self.picks) |b| {
            b.deinit();
            self.picks = null;
        }
        if (self.argmax_ops) |*ops| {
            ops.deinit();
            self.argmax_ops = null;
        }
        if (self.matcher) |*m| {
            m.deinit();
            self.matcher = null;
        }
        if (self.commit_ops) |*ops| {
            ops.deinit();
            self.commit_ops = null;
        }
        if (self.runner) |r| {
            r.deinit();
            self.allocator.destroy(r);
            self.runner = null;
        }
        if (self.model) |m| {
            m.deinit();
            self.model = null;
        }
        if (self.scratch.step_buf.len > 0) {
            self.allocator.free(self.scratch.step_buf);
            self.scratch.step_buf = &.{};
        }
        if (self.scratch.verify_buf.len > 0) {
            self.allocator.free(self.scratch.verify_buf);
            self.scratch.verify_buf = &.{};
        }
        self.loaded = false;
    }

    fn destroyDrafter(self: *CoreState, d: *DrafterState) void {
        for (&d.contexts) |*c| if (c.*) |x| {
            x.deinit(self.allocator);
            c.* = null;
        };
        d.gather.deinit();
        if (d.owns_model) d.model.deinit();
        self.allocator.destroy(d);
    }
};

threadlocal var g_thread_err: [256]u8 = @splat(0);

fn writeCStr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
}

fn asState(core_ptr: ?*abi.SfCore) ?*CoreState {
    const ptr = core_ptr orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn asConstState(core_ptr: ?*const abi.SfCore) ?*const CoreState {
    const ptr = core_ptr orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn failCore(state: *CoreState, code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(&state.last_error, msg);
    return code;
}

fn checkOutHeader(struct_size: u32, abi_version: u32, min_size: usize) abi.SfStatus {
    if (struct_size < min_size) return abi.SF_ERR_INVALID_ARG;
    if (abi_version != 0 and (abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return abi.SF_ERR_ABI_MISMATCH;
    return abi.SF_OK;
}

fn alignForward16(n: u32) u32 {
    return (n + 15) & ~@as(u32, 15);
}

fn probeCaps(
    device_index: u32,
    out_isa: ?*abi.SfIsaCaps,
    out_dev: ?*abi.SfDeviceCaps,
) callconv(.c) abi.SfStatus {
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
        writeCStr(&g_thread_err, "qwen3.8-27b Metal core exposes device 0 only");
        return abi.SF_ERR_INVALID_ARG;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch {
        writeCStr(&g_thread_err, "no Metal device available");
        return abi.SF_ERR_UNSUPPORTED;
    };
    defer device.deinit();
    const generation = device.generation();
    const units = device.tensorUnits();
    const name = device.name();

    isa.* = std.mem.zeroes(abi.SfIsaCaps);
    isa.struct_size = @sizeOf(abi.SfIsaCaps);
    isa.abi_version = abi.SF_ABI_VERSION;
    isa.backend_kind = abi.SF_BACKEND_METAL;
    isa.arch_id = generation;
    isa.wave_size = 32;
    isa.feature_flags = abi.SF_ISA_FEAT_FP16_MMA | abi.SF_ISA_FEAT_BF16_MMA | abi.SF_ISA_FEAT_INT8_WMMA | abi.SF_ISA_FEAT_ASYNC_COPY;
    if (units) isa.feature_flags |= abi.SF_ISA_FEAT_METAL_TENSOR_UNIT;

    dev.* = std.mem.zeroes(abi.SfDeviceCaps);
    dev.struct_size = @sizeOf(abi.SfDeviceCaps);
    dev.abi_version = abi.SF_ABI_VERSION;
    dev.device_index = 0;
    dev.sm_or_cu_count = if (generation >= 17) 64 else 0;
    dev.os_major = 27;
    dev.os_minor = 3;
    dev.vram_bytes = device.maxWorkingSet();
    dev.uma_carveout_bytes = device.maxWorkingSet();
    dev.runtime_flags = abi.SF_DEV_FLAG_UNIFIED_MEMORY | abi.SF_DEV_FLAG_METAL4_QUEUES | abi.SF_DEV_FLAG_ANE_AVAILABLE | abi.SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED;
    writeCStr(&dev.device_name, std.mem.span(name));
    return abi.SF_OK;
}

fn coreCreate(
    params: ?*const abi.SfCoreCreateParams,
    out_core: ?*?*abi.SfCore,
) callconv(.c) abi.SfStatus {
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
    if (p.device_index != 0) {
        writeCStr(&g_thread_err, "qwen3.8-27b Metal core supports device 0 only");
        return abi.SF_ERR_INVALID_ARG;
    }
    if (p.flags & ~abi.SF_CORE_CREATE_FLAG_DETERMINISTIC != 0) {
        writeCStr(&g_thread_err, "unknown SfCoreCreateParams.flags bit");
        return abi.SF_ERR_UNSUPPORTED;
    }
    if (p.topology != null) {
        const topo: *const abi.SfTopologyConfig = @ptrCast(p.topology);
        if (topo.tp_size != 1 or topo.pp_size != 1 or topo.ep_size != 1 or topo.world_size != 1) {
            writeCStr(&g_thread_err, "qwen3.8-27b Metal core supports TP=1 PP=1 EP=1 only");
            return abi.SF_ERR_UNSUPPORTED;
        }
    }
    const allocator = std.heap.c_allocator;
    const state = allocator.create(CoreState) catch {
        writeCStr(&g_thread_err, "out of memory allocating SfCore");
        return abi.SF_ERR_OUT_OF_MEMORY;
    };
    state.* = .{ .allocator = allocator };
    const req_slots = p.max_batch_slots;
    state.max_slots = if (req_slots == 0 or req_slots > MAX_SLOTS_CAP) MAX_SLOTS_CAP else req_slots;
    const req_seq = p.max_seq_len;
    state.max_seq_len = if (req_seq == 0) 32768 else req_seq;
    state.capacity = alignForward16(state.max_seq_len + 16);
    state.scratch.step_buf = allocator.alignedAlloc(u8, .@"16", STEP_ARENA_BYTES) catch {
        allocator.destroy(state);
        writeCStr(&g_thread_err, "out of memory allocating step scratch arena");
        return abi.SF_ERR_OUT_OF_MEMORY;
    };
    state.scratch.verify_buf = allocator.alignedAlloc(u8, .@"16", VERIFY_ARENA_BYTES) catch {
        allocator.free(state.scratch.step_buf);
        allocator.destroy(state);
        writeCStr(&g_thread_err, "out of memory allocating verify scratch arena");
        return abi.SF_ERR_OUT_OF_MEMORY;
    };
    out.* = @ptrCast(state);
    return abi.SF_OK;
}

const LoadedResources = struct {
    runner: *q.decode_round.Runner,
    ops: tree_round_gpu.Ops,
    picks: mtl.Buffer,
    matcher: q.dflash.round_gpu.Matcher,
    commit_ops: tree_commit_gpu.Ops,
};

fn initLoadedResources(state: *CoreState, model: *q.model.Model) !LoadedResources {
    const runner = try state.allocator.create(q.decode_round.Runner);
    var runner_ready = false;
    errdefer {
        if (runner_ready) runner.deinit();
        state.allocator.destroy(runner);
    }
    runner.* = try q.decode_round.Runner.initReady(state.scratch.allocator(), model, state.max_slots, state.capacity, 1);
    runner_ready = true;
    const ops = try tree_round_gpu.Ops.init(model.device);
    errdefer ops.deinit();
    const picks = try model.device.buffer(@as(usize, 256) * @sizeOf(tree_round.Pick), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer picks.deinit();
    const matcher = try q.dflash.round_gpu.Matcher.init(model.device);
    errdefer matcher.deinit();
    const commit_ops = try tree_commit_gpu.Ops.init(model.device);
    errdefer commit_ops.deinit();
    return .{ .runner = runner, .ops = ops, .picks = picks, .matcher = matcher, .commit_ops = commit_ops };
}

fn coreLoadWeights(
    core_ptr: ?*abi.SfCore,
    params: ?*const abi.SfWeightLoadParams,
) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "core_load_weights received NULL params");
    if (p.struct_size < @sizeOf(abi.SfWeightLoadParams)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    }
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    }
    if (p.flags != 0) return failCore(state, abi.SF_ERR_UNSUPPORTED, "SfWeightLoadParams.flags must be 0");
    const model_dir_z = p.model_dir orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "model_dir is NULL");
    if (state.loaded) return failCore(state, abi.SF_ERR_INVALID_ARG, "weights already loaded");
    const model_dir = std.mem.span(model_dir_z);
    if (model_dir.len == 0 or std.mem.eql(u8, model_dir, "mock") or std.mem.eql(u8, model_dir, "mock/weights")) {
        return failCore(state, abi.SF_ERR_WEIGHTS, "qwen3.8-27b Metal core requires a real checkpoint directory");
    }
    state.scratch.persistentMode();
    const io = state.threaded.io();
    const rows: u32 = if (state.max_seq_len >= 2048) 2048 else @max(128, alignForward16(state.max_seq_len));
    const model = q.model.Model.load(state.allocator, io, model_dir, rows, null) catch |err| {
        return failCore(state, abi.SF_ERR_WEIGHTS, @errorName(err));
    };
    const res = initLoadedResources(state, model) catch |err| {
        model.deinit();
        const status: abi.SfStatus = if (err == error.OutOfMemory) abi.SF_ERR_OUT_OF_MEMORY else abi.SF_ERR_BACKEND;
        return failCore(state, status, @errorName(err));
    };
    state.model = model;
    state.runner = res.runner;
    state.argmax_ops = res.ops;
    state.picks = res.picks;
    state.matcher = res.matcher;
    state.commit_ops = res.commit_ops;
    state.rows = model.frame.capacity;
    state.capacity = res.runner.capacity;
    state.weights_bytes = modelWeightBytes(model);
    state.kv_pool_bytes = @as(u64, res.runner.slotBytes()) * state.max_slots;
    state.recurrent_pool_bytes = @as(u64, res.runner.gdn.budget.state + res.runner.gdn.budget.history) * 2;
    if (p.aux_dir != null) {
        const aux = std.mem.span(p.aux_dir);
        if (aux.len > 0 and !std.mem.eql(u8, aux, "none") and !std.mem.eql(u8, aux, "mock")) {
            _ = attachDrafter(state, aux) catch |err| {
                state.scratch.persistentMode();
                state.deinit();
                return failCore(state, abi.SF_ERR_WEIGHTS, @errorName(err));
            };
        }
    }
    state.loaded = true;
    return abi.SF_OK;
}

fn modelWeightBytes(model: *const q.model.Model) u64 {
    var total: u64 = 0;
    var it = model.checkpoint.tensors.valueIterator();
    while (it.next()) |t| total += t.bytes;
    return total;
}

fn coreDescribe(
    core_ptr: ?*const abi.SfCore,
    out_desc: ?*abi.SfModelDesc,
) callconv(.c) abi.SfStatus {
    const state = asConstState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const desc = out_desc orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkOutHeader(desc.struct_size, desc.abi_version, @sizeOf(abi.SfModelDesc));
    if (st != abi.SF_OK) return st;
    const model = state.model orelse return abi.SF_ERR_INTERNAL;
    desc.* = std.mem.zeroes(abi.SfModelDesc);
    desc.struct_size = @sizeOf(abi.SfModelDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.execution_kind = abi.SF_EXEC_CAUSAL_LM;
    desc.weight_format = abi.SF_FMT_CUSTOM;
    desc.physical_layers = @intCast(model.config.layers);
    desc.execution_steps = @intCast(model.config.layers);
    desc.vocab_size = @intCast(model.config.vocab);
    desc.max_seq_len = state.max_seq_len;
    desc.kv_page_tokens = 16;
    desc.max_batch_slots = state.max_slots;
    desc.max_draft_width = MAX_DRAFT_WIDTH;
    desc.vision_placement = abi.SF_VISION_NONE;
    desc.state_flags = abi.SF_STATE_PAGED_KV | abi.SF_STATE_RECURRENT_SSM | abi.SF_STATE_RECURRENT_REPLAY | abi.SF_STATE_CONV_RING;
    desc.core_cap_flags = abi.SF_CORE_CAP_SLOT_COW | abi.SF_CORE_CAP_EXT_DRAFTER | abi.SF_CORE_CAP_LOGITS_TOPK | abi.SF_CORE_CAP_IN_MODEL_MTP | abi.SF_CORE_CAP_DETERMINISTIC;
    desc.weights_bytes = state.weights_bytes;
    desc.kv_pool_bytes = state.kv_pool_bytes;
    desc.recurrent_pool_bytes = state.recurrent_pool_bytes;
    desc.scratch_arena_bytes = @as(u64, state.scratch.step_buf.len + state.scratch.verify_buf.len);
    writeCStr(&desc.model_id, MODEL_ID);
    return abi.SF_OK;
}

fn coreCapabilitiesJson(
    core_ptr: ?*const abi.SfCore,
    buf: ?[*]u8,
    buf_cap: usize,
    out_len: ?*usize,
) callconv(.c) abi.SfStatus {
    const state = asConstState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const len_out = out_len orelse return abi.SF_ERR_INVALID_ARG;
    const model = state.model orelse return abi.SF_ERR_INTERNAL;
    var tmp: [768]u8 = undefined;
    const json = std.fmt.bufPrint(
        &tmp,
        "{{\"backend\":\"metal\",\"lang\":\"zig\",\"model_id\":\"{s}\",\"mode\":\"safetensors\"," ++
            "\"quantization\":\"mlx_affine_4bit\",\"layers\":{d},\"linear_layers\":48,\"full_layers\":16," ++
            "\"max_slots\":{d},\"max_draft_width\":{d},\"logits_topk\":true,\"slot_cow\":true," ++
            "\"recurrent_replay\":true,\"in_model_mtp\":true,\"drafter\":{},\"step_heap_allocs\":{d},\"step_arena_allocs\":{d}}}",
        .{ MODEL_ID, model.config.layers, state.max_slots, MAX_DRAFT_WIDTH, state.drafter != null, state.step_heap_allocs, state.step_arena_allocs },
    ) catch return abi.SF_ERR_INTERNAL;
    len_out.* = json.len;
    const dst = buf orelse return abi.SF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < json.len + 1) return abi.SF_ERR_BUFFER_TOO_SMALL;
    @memcpy(dst[0..json.len], json);
    dst[json.len] = 0;
    return abi.SF_OK;
}

fn coreDestroy(core_ptr: ?*abi.SfCore) callconv(.c) void {
    const state = asState(core_ptr) orelse return;
    state.deinit();
    state.allocator.destroy(state);
}

fn coreLastError(core_ptr: ?*const abi.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core_ptr)) |state| return @ptrCast(&state.last_error);
    return @ptrCast(&g_thread_err);
}

fn resetDrafterSlot(state: *CoreState, slot: u32) void {
    if (state.drafter) |d| {
        if (slot < d.max_slots) {
            state.scratch.persistentMode();
            if (slot == 0) {
                d.model.reset() catch {};
            } else if (d.contexts[slot]) |x| {
                x.reset(d.model.graph.config) catch {};
            }
        }
    }
    if (slot < MAX_SLOTS_CAP) state.drafter_synced[slot] = true;
}

fn slotAlloc(core_ptr: ?*abi.SfCore, out_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_alloc received NULL out_slot_id");
    const runner = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    var i: u32 = 0;
    while (i < state.max_slots) : (i += 1) {
        if (!state.active[i]) {
            if (i >= runner.ready) {
                _ = runner.ensure(i) catch |err| return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
            }
            resetDrafterSlot(state, i);
            state.active[i] = true;
            out.* = i;
            return abi.SF_OK;
        }
    }
    return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots");
}

fn slotFree(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or !state.active[slot_id]) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    state.scratch.persistentMode();
    if (state.snapshots[slot_id]) |st| {
        q.snapshot.drop(state.allocator, st);
        state.snapshots[slot_id] = null;
    }
    if (state.pending) |p| {
        for (p.slots[0..p.n]) |s| if (s == slot_id) {
            p.round.deinit();
            state.pending = null;
            state.scratch.resetVerify();
            break;
        };
    }
    if (state.runner) |r| {
        if (slot_id < r.ready) r.reset(slot_id) catch {};
    }
    resetDrafterSlot(state, slot_id);
    state.active[slot_id] = false;
    state.drafter_synced[slot_id] = false;
    return abi.SF_OK;
}

fn slotReset(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or !state.active[slot_id]) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    state.scratch.persistentMode();
    if (state.snapshots[slot_id]) |st| {
        q.snapshot.drop(state.allocator, st);
        state.snapshots[slot_id] = null;
    }
    if (state.pending) |p| {
        for (p.slots[0..p.n]) |s| if (s == slot_id) {
            p.round.deinit();
            state.pending = null;
            state.scratch.resetVerify();
            break;
        };
    }
    if (state.runner) |r| {
        if (slot_id < r.ready) r.reset(slot_id) catch |err| return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    }
    resetDrafterSlot(state, slot_id);
    return abi.SF_OK;
}

fn slotCloneCow(
    core_ptr: ?*abi.SfCore,
    src_slot_id: u32,
    prefix_tokens: u32,
    out_dst_slot_id: ?*u32,
) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_dst_slot_id orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_clone_cow received NULL dst");
    if (src_slot_id >= state.max_slots or !state.active[src_slot_id]) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "invalid source slot for slot_clone_cow");
    }
    const runner = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    if (prefix_tokens > runner.offsets[src_slot_id]) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "prefix_tokens exceeds source sequence length");
    }
    if (prefix_tokens != runner.offsets[src_slot_id]) {
        return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "hybrid recurrent slot_clone_cow requires exact prefix match");
    }
    var dst: u32 = 0;
    while (dst < state.max_slots) : (dst += 1) if (!state.active[dst]) break;
    if (dst >= state.max_slots) return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots for slot_clone_cow");
    state.scratch.persistentMode();
    if (dst >= runner.ready) {
        _ = runner.ensure(dst) catch |err| return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    }
    const ring: ?q.tap_ring.Ring = if (state.drafter) |d| blk: {
        if (src_slot_id == 0) break :blk d.model.ring();
        const x = d.contexts[src_slot_id] orelse break :blk null;
        break :blk x.ring(d.model.graph.config);
    } else null;
    const st = q.snapshot.saveSlot(state.allocator, runner, src_slot_id, ring, prefix_tokens, null) catch |err| {
        return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    };
    defer q.snapshot.drop(state.allocator, st);
    q.snapshot.restoreSlot(state.allocator, runner, dst, ring, st) catch |err| {
        return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    };
    state.drafter_synced[dst] = false;
    if (state.drafter) |d| {
        if (state.drafter_synced[src_slot_id]) {
            copyDrafterState(d, src_slot_id, dst) catch |err| {
                return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
            };
            state.drafter_synced[dst] = true;
        }
    }
    state.active[dst] = true;
    out.* = dst;
    return abi.SF_OK;
}

fn slotSnapshot(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or !state.active[slot_id]) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    const runner = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    if (runner.active != null) return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_snapshot during pending verify");
    state.scratch.persistentMode();
    if (state.snapshots[slot_id]) |old| {
        q.snapshot.drop(state.allocator, old);
        state.snapshots[slot_id] = null;
    }
    const ring: ?q.tap_ring.Ring = if (state.drafter) |d| blk: {
        if (slot_id == 0) break :blk d.model.ring();
        const x = d.contexts[slot_id] orelse break :blk null;
        break :blk x.ring(d.model.graph.config);
    } else null;
    const st = q.snapshot.saveSlot(state.allocator, runner, slot_id, ring, runner.offsets[slot_id], null) catch |err| {
        return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    };
    state.snapshots[slot_id] = st;
    return abi.SF_OK;
}

fn slotCommitBatch(
    core_ptr: ?*abi.SfCore,
    slot_ids: ?[*]const u32,
    accepted_tokens: ?[*]const u32,
    num_slots: u32,
) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (num_slots == 0) return abi.SF_OK;
    const ids = slot_ids orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_commit_batch NULL slot_ids");
    const acc = accepted_tokens orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_commit_batch NULL accepted_tokens");
    const runner = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    const pend = if (state.pending) |*p| p else return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending VERIFY_REPLAY");
    // Preflight all entries before mutating any slot state.
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const a = acc[i];
        if (id >= state.max_slots or !state.active[id]) {
            return failCore(state, abi.SF_ERR_INVALID_SLOT, "invalid slot_id in slot_commit_batch");
        }
        var j: u32 = 0;
        while (j < i) : (j += 1) if (ids[j] == id) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
        };
        var found: ?u32 = null;
        var k: u32 = 0;
        while (k < pend.n) : (k += 1) if (pend.slots[k] == id) {
            found = k;
            break;
        };
        const idx = found orelse return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch slot has no pending verify");
        if (a > pend.rows[idx]) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens exceeds verified count");
        }
        if (pend.pos0[idx] > state.max_seq_len or a > state.max_seq_len - pend.pos0[idx]) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
        }
    }
    // Build accepted paths for every slot in the pending round.
    var path_buf: [MAX_SLOTS_CAP][MAX_VERIFY_ROWS]u32 = undefined;
    var paths: [MAX_SLOTS_CAP][]const u32 = undefined;
    var any_commit = false;
    var k: u32 = 0;
    while (k < pend.n) : (k += 1) {
        const sid = pend.slots[k];
        var a: u32 = 0;
        var j: u32 = 0;
        while (j < num_slots) : (j += 1) if (ids[j] == sid) {
            a = acc[j];
            break;
        };
        if (a > 0) {
            var r: u32 = 0;
            while (r < a) : (r += 1) path_buf[k][r] = r;
            paths[k] = path_buf[k][0..a];
            any_commit = true;
        } else {
            paths[k] = &.{};
        }
    }
    state.scratch.resetStep();
    if (any_commit) {
        runner.keep(pend.round, paths[0..pend.n]) catch |err| {
            return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
        };
    } else {
        runner.active = null;
    }
    pend.round.deinit();
    state.pending = null;
    state.scratch.resetVerify();
    return abi.SF_OK;
}

fn slotRollback(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or !state.active[slot_id]) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    const runner = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    if (state.pending) |p| {
        for (p.slots[0..p.n]) |s| if (s == slot_id) {
            p.round.deinit();
            state.pending = null;
            state.scratch.resetVerify();
            break;
        };
    }
    runner.active = null;
    if (state.snapshots[slot_id]) |st| {
        state.scratch.persistentMode();
        const ring: ?q.tap_ring.Ring = if (state.drafter) |d| blk: {
            if (slot_id == 0) break :blk d.model.ring();
            const x = d.contexts[slot_id] orelse break :blk null;
            break :blk x.ring(d.model.graph.config);
        } else null;
        q.snapshot.restoreSlot(state.allocator, runner, slot_id, ring, st) catch |err| {
            return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
        };
    }
    return abi.SF_OK;
}

fn slotSpill(core_ptr: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_spill is not enabled");
}

fn slotRestore(core_ptr: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_restore is not enabled");
}

fn slotStats(core_ptr: ?*const abi.SfCore, out_stats: ?*abi.SfSlotStats) callconv(.c) abi.SfStatus {
    const state = asConstState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const stats = out_stats orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkOutHeader(stats.struct_size, stats.abi_version, @sizeOf(abi.SfSlotStats));
    if (st != abi.SF_OK) return st;
    var active: u32 = 0;
    for (state.active[0..state.max_slots]) |a| active += @intFromBool(a);
    stats.* = std.mem.zeroes(abi.SfSlotStats);
    stats.struct_size = @sizeOf(abi.SfSlotStats);
    stats.abi_version = abi.SF_ABI_VERSION;
    stats.active_slots = active;
    stats.free_slots = state.max_slots -| active;
    stats.kv_pages_total = if (state.runner) |r| @as(u32, @intCast((r.capacity + 15) / 16)) * state.max_slots else 0;
    stats.kv_pages_used = if (state.runner) |r| blk: {
        var used: u32 = 0;
        for (0..state.max_slots) |i| {
            if (state.active[i]) used += (r.offsets[i] + 15) / 16;
        }
        break :blk used;
    } else 0;
    return abi.SF_OK;
}

fn argmaxRows(state: *CoreState, first: usize, rows: usize, out: []u32) !void {
    const r = state.runner orelse return error.NotLoaded;
    const ops = if (state.argmax_ops) |*o| o else return error.NotLoaded;
    const picks_buf = state.picks orelse return error.NotLoaded;
    const logits = r.model.frame.get(.logits);
    const vocab: u32 = @intCast(r.model.config.vocab);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = r.model.queue.commandBuffer();
    const e = cb.compute(.serial);
    var at = first;
    while (at < first + rows) : (at += tree_round.max_rows) {
        const n = @min(first + rows - at, tree_round.max_rows);
        try ops.argmax(e, .{ .buf = logits.buffer, .off = logits.offset + at * vocab * 2 }, .{ .buf = picks_buf, .off = at * @sizeOf(tree_round.Pick) }, .{ .rows = @intCast(n), .vocab = vocab, .stride = vocab });
    }
    e.end();
    cb.commit();
    cb.wait();
    if (q.decode_round.gpuFailed(cb, "a draw")) return error.DrawGpuFailure;
    const picks: [*]const tree_round.Pick = @ptrCast(@alignCast(picks_buf.contents()));
    for (out[0..rows], picks[first..][0..rows]) |*t, p| {
        if (p.token == tree_round.invalid_token or p.nonfinite != 0) return error.NonfiniteLogits;
        t.* = p.token;
    }
}

const TopEntry = struct { score: f32, token: u32 };

fn betterEntry(a: TopEntry, b: TopEntry) bool {
    return a.score > b.score or (a.score == b.score and a.token < b.token);
}

fn heapSiftUp(heap: []TopEntry, start: usize) void {
    var i = start;
    while (i > 0) {
        const parent = (i - 1) / 2;
        if (!betterEntry(heap[parent], heap[i])) break;
        std.mem.swap(TopEntry, &heap[parent], &heap[i]);
        i = parent;
    }
}

fn heapSiftDown(heap: []TopEntry, start: usize) void {
    var i = start;
    while (true) {
        const left = i * 2 + 1;
        if (left >= heap.len) break;
        var worst = left;
        const right = left + 1;
        if (right < heap.len and betterEntry(heap[left], heap[right])) worst = right;
        if (!betterEntry(heap[i], heap[worst])) break;
        std.mem.swap(TopEntry, &heap[i], &heap[worst]);
        i = worst;
    }
}

fn topkRow(words: []const u16, k: usize, out_ids: []u32, out_logits: []f32) !f32 {
    var heap: [MAX_TOP_K]TopEntry = undefined;
    if (k == 0 or k > words.len or k > heap.len) return error.BadTopK;
    var max_val: f32 = -std.math.inf(f32);
    for (words) |raw| {
        const v: f32 = @bitCast(@as(u32, raw) << 16);
        if (!std.math.isFinite(v)) return error.NonfiniteLogits;
        if (v > max_val) max_val = v;
    }
    var sum_exp: f64 = 0.0;
    var heap_len: usize = 0;
    for (words, 0..) |raw, id| {
        const v: f32 = @bitCast(@as(u32, raw) << 16);
        sum_exp += @exp(@as(f64, v) - @as(f64, max_val));
        const entry = TopEntry{ .score = v, .token = @intCast(id) };
        if (heap_len < k) {
            heap[heap_len] = entry;
            heapSiftUp(heap[0 .. heap_len + 1], heap_len);
            heap_len += 1;
        } else if (betterEntry(entry, heap[0])) {
            heap[0] = entry;
            heapSiftDown(heap[0..heap_len], 0);
        }
    }
    // Sort heap descending by betterEntry (insertion sort on k <= 64).
    var i: usize = 1;
    while (i < heap_len) : (i += 1) {
        const cur = heap[i];
        var j = i;
        while (j > 0 and betterEntry(cur, heap[j - 1])) : (j -= 1) heap[j] = heap[j - 1];
        heap[j] = cur;
    }
    for (0..k) |idx| {
        out_ids[idx] = heap[idx].token;
        out_logits[idx] = heap[idx].score;
    }
    const lse: f64 = @as(f64, max_val) + @log(sum_exp);
    return @floatCast(lse);
}

fn emitTopk(state: *CoreState, first_row: usize, rows: usize, top_k: u32, out: *abi.SfStepOutput, out_row_offset: usize) !void {
    const r = state.runner orelse return error.NotLoaded;
    const vocab: usize = r.model.config.vocab;
    const logits = r.model.frame.get(.logits);
    const words: [*]const u16 = @ptrCast(@alignCast(logits.buffer.contents() + logits.offset));
    if (out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null) return error.BadOutput;
    const ids: [*]u32 = @ptrCast(out.out_top_ids);
    const logs: [*]f32 = @ptrCast(out.out_top_logits);
    const lse: [*]f32 = @ptrCast(out.out_row_lse);
    const k: usize = @intCast(top_k);
    for (0..rows) |row| {
        const row_words = words[(first_row + row) * vocab ..][0..vocab];
        const dst_row = out_row_offset + row;
        const l = try topkRow(row_words, k, ids[dst_row * k ..][0..k], logs[dst_row * k ..][0..k]);
        lse[dst_row] = l;
    }
}

fn prefillSlot(state: *CoreState, slot: u32, ids: []const u32, emit_logits: bool, all_row_logits: bool, top_k: u32, out: *abi.SfStepOutput, out_row_start: usize) !void {
    const r = state.runner orelse return error.NotLoaded;
    const chunk_cap: usize = @intCast(r.model.frame.capacity);
    const vocab: u32 = @intCast(r.model.config.vocab);
    r.model.kernels.prompt = true;
    defer r.model.kernels.prompt = false;
    _ = all_row_logits;
    _ = top_k;
    _ = out;
    _ = out_row_start;
    var first: usize = 0;
    while (first < ids.len) {
        const remaining = ids.len - first;
        const take = @min(remaining, chunk_cap);
        const is_last = first + take == ids.len;
        const sub = ids[first..][0..take];
        if (emit_logits and is_last) {
            try runChunk(state, slot, sub, .last);
        } else {
            try runChunk(state, slot, sub, .none);
        }
        first += take;
    }
    _ = vocab;
}

fn runChunk(state: *CoreState, slot: u32, ids: []const u32, head: @import("qwen27").forward.Head) !void {
    const r = state.runner orelse return error.NotLoaded;
    var inputs = [_]q.round_plan.Input{.{ .slot = slot, .start = r.offsets[slot], .capacity = r.capacity, .ids = ids }};
    var round = try q.round_plan.Round.init(r.allocator, &inputs, @intCast(r.model.config.conv_kernel), r.slots, @intCast(r.model.config.vocab));
    defer round.deinit();
    try r.advance(&round, head);
}

fn runDecodeBatch(state: *CoreState, slots: []const u32, tokens: []const u32) !void {
    const r = state.runner orelse return error.NotLoaded;
    var ids_buf: [MAX_SLOTS_CAP][1]u32 = undefined;
    var inputs: [MAX_SLOTS_CAP]q.round_plan.Input = undefined;
    for (slots, tokens, 0..) |slot, tok, i| {
        ids_buf[i][0] = tok;
        inputs[i] = .{ .slot = slot, .start = r.offsets[slot], .capacity = r.capacity, .ids = ids_buf[i][0..1] };
    }
    var round = try q.round_plan.Round.init(r.allocator, inputs[0..slots.len], @intCast(r.model.config.conv_kernel), r.slots, @intCast(r.model.config.vocab));
    defer round.deinit();
    try r.advance(&round, .all);
}

fn runVerifyBatch(state: *CoreState, slots: []const u32, pos_offsets: []const u32, row_counts: []const u32, tokens: []const u32) !*q.round_plan.Round {
    const r = state.runner orelse return error.NotLoaded;
    var ids_buf: [MAX_SLOTS_CAP][MAX_VERIFY_ROWS]u32 = undefined;
    var parents_buf: [MAX_SLOTS_CAP][MAX_VERIFY_ROWS]i32 = undefined;
    var inputs: [MAX_SLOTS_CAP]q.round_plan.Input = undefined;
    var tok_at: usize = 0;
    for (slots, pos_offsets, row_counts, 0..) |slot, pos, rc, i| {
        const n: usize = @intCast(rc);
        @memcpy(ids_buf[i][0..n], tokens[tok_at..][0..n]);
        for (0..n) |row| parents_buf[i][row] = if (row == 0) -1 else @intCast(row - 1);
        inputs[i] = .{ .slot = slot, .start = pos, .capacity = r.capacity, .ids = ids_buf[i][0..n], .parents = parents_buf[i][0..n] };
        tok_at += n;
    }
    const round_ptr = try r.allocator.create(q.round_plan.Round);
    round_ptr.* = try q.round_plan.Round.init(r.allocator, inputs[0..slots.len], @intCast(r.model.config.conv_kernel), r.slots, @intCast(r.model.config.vocab));
    errdefer {
        round_ptr.deinit();
        r.allocator.destroy(round_ptr);
    }
    try r.verifyHead(round_ptr, .all);
    return round_ptr;
}

fn step(
    core_ptr: ?*abi.SfCore,
    in_ptr: ?*const abi.SfStepInput,
    out_ptr: ?*abi.SfStepOutput,
    opt_tel: ?*abi.SfStepTelemetry,
) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const inp = in_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "step received NULL input");
    const out = out_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "step received NULL output");
    if (inp.struct_size < @sizeOf(abi.SfStepInput) or out.struct_size < @sizeOf(abi.SfStepOutput)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        return failCore(state, abi.SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel) |tel| {
        if (tel.struct_size < @sizeOf(abi.SfStepTelemetry)) return failCore(state, abi.SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        if ((tel.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
    }
    if (inp.mode != abi.SF_STEP_PREFILL and inp.mode != abi.SF_STEP_DECODE and inp.mode != abi.SF_STEP_VERIFY_REPLAY) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "unknown SfStepMode");
    }
    if ((inp.flags & ~SUPPORTED_STEP_FLAGS) != 0) {
        return failCore(state, abi.SF_ERR_UNSUPPORTED, "unsupported or unknown SF_STEP_FLAG_* bit");
    }
    const use_mtp = (inp.flags & abi.SF_STEP_FLAG_USE_MTP) != 0;
    if (use_mtp and inp.mode != abi.SF_STEP_DECODE) {
        return failCore(state, abi.SF_ERR_UNSUPPORTED, "SF_STEP_FLAG_USE_MTP is valid only on SF_STEP_DECODE");
    }
    if (use_mtp and (inp.flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0) {
        return failCore(state, abi.SF_ERR_UNSUPPORTED, "RETURN_TOPK with USE_MTP is not supported");
    }
    if (inp.num_slots == 0) {
        if (inp.total_tokens != 0) return failCore(state, abi.SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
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
    if (inp.slot_ids == null or inp.pos_offsets == null or inp.row_counts == null) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }
    const r = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    const model = state.model orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    const vocab: u32 = @intCast(model.config.vocab);
    const slot_ids: []const u32 = @as([*]const u32, @ptrCast(inp.slot_ids))[0..inp.num_slots];
    const pos_offsets: []const u32 = @as([*]const u32, @ptrCast(inp.pos_offsets))[0..inp.num_slots];
    const row_counts: []const u32 = @as([*]const u32, @ptrCast(inp.row_counts))[0..inp.num_slots];
    var total_rows: u64 = 0;
    for (slot_ids, pos_offsets, row_counts, 0..) |sid, pos, rc, i| {
        if (sid >= state.max_slots or !state.active[sid]) {
            return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        for (slot_ids[0..i]) |prev| if (prev == sid) return failCore(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in step");
        if (inp.mode == abi.SF_STEP_DECODE) {
            if (rc != 1) return failCore(state, abi.SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
        } else if (rc == 0) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY and rc > MAX_VERIFY_ROWS) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "VERIFY_REPLAY row_count exceeds max_draft_width + 1");
        }
        if (pos != r.offsets[sid]) return failCore(state, abi.SF_ERR_INVALID_ARG, "pos_offset does not match slot state position");
        if (pos >= state.max_seq_len or rc > state.max_seq_len - pos) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows += rc;
    }
    if (total_rows != inp.total_tokens) return failCore(state, abi.SF_ERR_INVALID_ARG, "sum(row_counts) must equal total_tokens");
    if (inp.total_tokens > 0 and inp.token_ids == null) return failCore(state, abi.SF_ERR_INVALID_ARG, "NULL token_ids with nonzero total_tokens");
    const tokens: []const u32 = if (inp.total_tokens == 0) &.{} else @as([*]const u32, @ptrCast(inp.token_ids))[0..inp.total_tokens];
    for (tokens) |t| if (t >= vocab) return failCore(state, abi.SF_ERR_INVALID_ARG, "token id out of range");

    const prefill_no_logits = inp.mode == abi.SF_STEP_PREFILL and (inp.flags & abi.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
    const return_topk = (inp.flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const all_row_logits = (inp.flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
    if (all_row_logits and inp.mode != abi.SF_STEP_PREFILL) return failCore(state, abi.SF_ERR_UNSUPPORTED, "ALL_ROW_LOGITS is valid only on PREFILL");
    if (return_topk and inp.top_k == 0) return failCore(state, abi.SF_ERR_INVALID_ARG, "RETURN_TOPK requires top_k >= 1");
    if (return_topk and inp.top_k > MAX_TOP_K) return failCore(state, abi.SF_ERR_INVALID_ARG, "top_k exceeds MAX_TOP_K");
    if (return_topk and inp.top_k > vocab) return failCore(state, abi.SF_ERR_INVALID_ARG, "top_k exceeds vocab_size");

    const need_out_tokens = !prefill_no_logits;
    if (need_out_tokens) {
        if (out.out_tokens == null) return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_tokens is NULL");
        const need_cap: u32 = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) inp.total_tokens else if (use_mtp) inp.num_slots * (MAX_DRAFT_WIDTH + 1) else inp.num_slots;
        if (out.out_tokens_cap < need_cap) return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_tokens_cap too small");
    }
    if (use_mtp and out.out_accepted_counts == null) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "USE_MTP requires out_accepted_counts");
    }
    if (return_topk) {
        const rows_needed: u32 = if (inp.mode == abi.SF_STEP_PREFILL and all_row_logits) inp.total_tokens else if (inp.mode == abi.SF_STEP_PREFILL) inp.num_slots else inp.total_tokens;
        if (out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null) {
            return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "RETURN_TOPK requires top-k output buffers");
        }
        if (out.out_topk_rows_cap < rows_needed) return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_topk_rows_cap too small");
    }
    if (inp.mode == abi.SF_STEP_VERIFY_REPLAY and state.pending != null) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "VERIFY_REPLAY while another verify is pending");
    }

    const heap_before = state.scratch.heap_allocs;
    const arena_before = state.scratch.arena_allocs;
    const t0 = std.Io.Clock.awake.now(state.threaded.io());

    state.last_taps_absorbed = false;
    if (inp.mode == abi.SF_STEP_PREFILL) {
        state.scratch.resetStep();
        var tok_at: usize = 0;
        var out_row: usize = 0;
        for (slot_ids, row_counts, 0..) |sid, rc, i| {
            const n: usize = @intCast(rc);
            const sub = tokens[tok_at..][0..n];
            if (prefill_no_logits) {
                tryPrefillChunks(state, sid, sub, false, false, 0, out, 0) catch |err| return mapStepError(state, err);
            } else if (return_topk and all_row_logits) {
                // Process in <= logit_rows pieces with head=.all and emit top-k per piece.
                var first: usize = 0;
                while (first < sub.len) {
                    const take = @min(sub.len - first, @as(usize, @intCast(128)));
                    const piece = sub[first..][0..take];
                    runChunk(state, sid, piece, .all) catch |err| return mapStepError(state, err);
                    maybeAbsorbPrefill(state, sid, @intCast(take)) catch |err| return mapStepError(state, err);
                    emitTopk(state, 0, take, inp.top_k, out, out_row) catch |err| return mapStepError(state, err);
                    first += take;
                    out_row += take;
                }
                const k: usize = @intCast(inp.top_k);
                const ot: [*]u32 = @ptrCast(out.out_tokens);
                const ti: [*]u32 = @ptrCast(out.out_top_ids);
                ot[i] = ti[(out_row - 1) * k];
            } else if (return_topk) {
                // Final greedy + top-k for the last row only.
                tryPrefillFinal(state, sid, sub, true, inp.top_k, out, i, i) catch |err| return mapStepError(state, err);
                out_row += 1;
            } else {
                tryPrefillFinal(state, sid, sub, false, 0, out, i, i) catch |err| return mapStepError(state, err);
                out_row += 1;
            }
            tok_at += n;
        }
    } else if (inp.mode == abi.SF_STEP_DECODE) {
        state.scratch.resetStep();
        if (use_mtp) {
            runMtpBatch(state, slot_ids, tokens, out) catch |err| return mapStepError(state, err);
        } else {
            runDecodeBatch(state, slot_ids, tokens) catch |err| return mapStepError(state, err);
            if (return_topk) {
                emitTopk(state, 0, slot_ids.len, inp.top_k, out, 0) catch |err| return mapStepError(state, err);
            }
            const ot_dec: [*]u32 = @ptrCast(out.out_tokens);
            argmaxRows(state, 0, slot_ids.len, ot_dec[0..slot_ids.len]) catch |err| return mapStepError(state, err);
            state.last_taps = .{ .n = inp.num_slots, .slots = undefined, .firsts = undefined, .rows = undefined };
            for (0..inp.num_slots) |i| {
                state.last_taps.?.slots[i] = slot_ids[i];
                state.last_taps.?.firsts[i] = @intCast(i);
                state.last_taps.?.rows[i] = 1;
            }
        }
    } else {
        // VERIFY_REPLAY
        state.scratch.resetVerify();
        const round_ptr = runVerifyBatch(state, slot_ids, pos_offsets, row_counts, tokens) catch |err| return mapStepError(state, err);
        var pend = PendingVerify{ .round = round_ptr, .n = inp.num_slots };
        var first_row: u32 = 0;
        for (0..inp.num_slots) |i| {
            pend.slots[i] = slot_ids[i];
            pend.firsts[i] = first_row;
            pend.rows[i] = row_counts[i];
            pend.pos0[i] = pos_offsets[i];
            first_row += row_counts[i];
        }
        state.pending = pend;
        if (return_topk) {
            emitTopk(state, 0, inp.total_tokens, inp.top_k, out, 0) catch |err| return mapStepError(state, err);
        }
        const ot_ver: [*]u32 = @ptrCast(out.out_tokens);
        argmaxRows(state, 0, inp.total_tokens, ot_ver[0..inp.total_tokens]) catch |err| return mapStepError(state, err);
        state.last_taps = .{ .n = inp.num_slots, .slots = undefined, .firsts = undefined, .rows = undefined };
        for (0..inp.num_slots) |i| {
            state.last_taps.?.slots[i] = slot_ids[i];
            state.last_taps.?.firsts[i] = pend.firsts[i];
            state.last_taps.?.rows[i] = pend.rows[i];
        }
    }

    const dt_ns = t0.durationTo(std.Io.Clock.awake.now(state.threaded.io())).toNanoseconds();
    state.step_heap_allocs = state.scratch.heap_allocs - heap_before;
    state.step_arena_allocs = state.scratch.arena_allocs - arena_before;
    if (opt_tel) |tel| {
        tel.graphs_replayed = 0;
        tel.total_launches = 0;
        tel.kv_pages_used = 0;
        tel.phases_written = 0;
        tel.core_host_ns = @intCast(@max(dt_ns, 0));
        tel.gpu_step_ns = 0;
    }
    return abi.SF_OK;
}

fn mapStepError(state: *CoreState, err: anyerror) abi.SfStatus {
    return switch (err) {
        error.NonfiniteLogits => failCore(state, abi.SF_ERR_BACKEND, "non-finite logits"),
        error.OutOfMemory => failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "scratch arena exhausted"),
        else => failCore(state, abi.SF_ERR_BACKEND, @errorName(err)),
    };
}

fn tryPrefillChunks(state: *CoreState, slot: u32, ids: []const u32, emit_logits: bool, all_rows: bool, top_k: u32, out: *abi.SfStepOutput, out_row: usize) !void {
    _ = all_rows;
    _ = top_k;
    _ = out;
    _ = out_row;
    const r = state.runner orelse return error.NotLoaded;
    const chunk_cap: usize = @intCast(r.model.frame.capacity);
    r.model.kernels.prompt = true;
    defer r.model.kernels.prompt = false;
    var first: usize = 0;
    while (first < ids.len) {
        const take = @min(ids.len - first, chunk_cap);
        const is_last = first + take == ids.len;
        const sub = ids[first..][0..take];
        const head: @import("qwen27").forward.Head = if (!emit_logits) .none else if (is_last) .last else .none;
        runChunk(state, slot, sub, head) catch |err| return err;
        maybeAbsorbPrefill(state, slot, @intCast(take)) catch |err| return err;
        first += take;
    }
}

fn tryPrefillFinal(state: *CoreState, slot: u32, ids: []const u32, want_topk: bool, top_k: u32, out: *abi.SfStepOutput, slot_index: usize, out_row_offset: usize) !void {
    const r = state.runner orelse return error.NotLoaded;
    const chunk_cap: usize = @intCast(r.model.frame.capacity);
    r.model.kernels.prompt = true;
    defer r.model.kernels.prompt = false;
    var first: usize = 0;
    while (first < ids.len) {
        const take = @min(ids.len - first, chunk_cap);
        const is_last = first + take == ids.len;
        const sub = ids[first..][0..take];
        const head: @import("qwen27").forward.Head = if (is_last) .last else .none;
        runChunk(state, slot, sub, head) catch |err| return err;
        maybeAbsorbPrefill(state, slot, @intCast(take)) catch |err| return err;
        first += take;
    }
    if (want_topk) {
        emitTopk(state, 0, 1, top_k, out, out_row_offset) catch |err| return err;
    }
    const ot: [*]u32 = @ptrCast(out.out_tokens);
    argmaxRows(state, 0, 1, ot[slot_index..][0..1]) catch |err| return err;
}

fn modelRing(d: *DrafterState) q.tap_ring.Ring {
    const c = d.model.graph.config;
    return .{ .buf = d.model.pending, .end = &d.model.committed_end, .window = c.window, .stride = @as(usize, c.tapWidth()) * 2 };
}

fn drafterCommittedEnd(d: *DrafterState, slot: u32) u64 {
    if (slot == 0) return d.model.committed_end;
    if (d.contexts[slot]) |x| return x.committed_end;
    return 0;
}

fn absorbTapRows(state: *CoreState, slot: u32, rows: []const u32, check: bool) !void {
    if (rows.len == 0) return;
    const d = state.drafter orelse return;
    const r = state.runner orelse return error.NotLoaded;
    const stride = d.gather_stride;
    if (rows.len * stride > d.gather.length()) return error.BadTapGather;
    const planes = r.taps.buffer.contents()[0..r.taps.buffer.length()];
    const out = d.gather.contents()[0 .. rows.len * stride];
    try q.tap_gather.gather(planes, r.taps.capacity, r.taps.rows, r.taps.width, rows, out);
    if (slot == 0) {
        const ring = modelRing(d);
        try ring.absorb(d.gather, 0, @intCast(rows.len));
        try d.model.flush();
        if (check and d.model.committed_end != r.offsets[0]) return error.BadDraftPosition;
    } else {
        const x = d.contexts[slot] orelse return error.DraftContextNotReady;
        try d.model.swap(x);
        defer d.model.swap(x) catch {};
        const ring = modelRing(d);
        try ring.absorb(d.gather, 0, @intCast(rows.len));
        try d.model.flush();
        if (check and d.model.committed_end != r.offsets[slot]) return error.BadDraftPosition;
    }
}

fn absorbTapsForSlot(state: *CoreState, slot: u32, first_row: u32, rows: u32, check: bool) !void {
    if (rows == 0) return;
    const r = state.runner orelse return error.NotLoaded;
    if (r.taps.rows < first_row + rows) return error.BadTapGather;
    var row_ids: [128]u32 = undefined;
    if (rows > row_ids.len) return error.BadTapGather;
    for (0..rows) |i| row_ids[i] = first_row + @as(u32, @intCast(i));
    try absorbTapRows(state, slot, row_ids[0..rows], check);
}

fn maybeAbsorbPrefill(state: *CoreState, slot: u32, rows: u32) !void {
    if (state.drafter == null) return;
    if (!state.drafter_synced[slot]) return;
    state.scratch.resetStep();
    var first: u32 = 0;
    while (first < rows) {
        const take = @min(rows - first, 128);
        try absorbTapsForSlot(state, slot, first, take, false);
        first += take;
    }
    const d = state.drafter.?;
    const r = state.runner orelse return error.NotLoaded;
    if (drafterCommittedEnd(d, slot) != r.offsets[slot]) return error.BadDraftPosition;
    state.last_taps_absorbed = true;
}

fn copyDrafterState(d: *DrafterState, src_slot: u32, dst_slot: u32) !void {
    if (src_slot == dst_slot) return;
    const c = d.model.graph.config;
    const stride = @as(usize, c.tapWidth()) * 2;
    const pending_bytes = @as(usize, c.window) * stride;
    if (dst_slot != 0 and d.contexts[dst_slot] == null) {
        d.contexts[dst_slot] = try q.dflash.runtime_model.Context.init(d.model.allocator, d.model, true);
    }
    const src_pending: []const u8 = if (src_slot == 0) d.model.pending.contents()[0..pending_bytes] else d.contexts[src_slot].?.pending.contents()[0..pending_bytes];
    const dst_pending: []u8 = if (dst_slot == 0) d.model.pending.contents()[0..pending_bytes] else d.contexts[dst_slot].?.pending.contents()[0..pending_bytes];
    @memcpy(dst_pending, src_pending);
    const src_end = if (src_slot == 0) d.model.committed_end else d.contexts[src_slot].?.committed_end;
    const src_session = if (src_slot == 0) d.model.session else d.contexts[src_slot].?.session;
    const src_context = if (src_slot == 0) d.model.backend.context else d.contexts[src_slot].?.context;
    const src_caches = if (src_slot == 0) d.model.backend.caches else d.contexts[src_slot].?.caches;
    if (dst_slot == 0) {
        d.model.committed_end = src_end;
        d.model.session = src_session;
        d.model.backend.context = src_context;
        for (src_caches, d.model.backend.caches) |s, dd| {
            @memcpy(dd.keys.contents()[0..s.keys.length()], s.keys.contents()[0..s.keys.length()]);
            @memcpy(dd.values.contents()[0..s.values.length()], s.values.contents()[0..s.values.length()]);
        }
    } else {
        const x = d.contexts[dst_slot].?;
        x.committed_end = src_end;
        x.session = src_session;
        x.context = src_context;
        for (src_caches, x.caches) |s, dd| {
            @memcpy(dd.keys.contents()[0..s.keys.length()], s.keys.contents()[0..s.keys.length()]);
            @memcpy(dd.values.contents()[0..s.values.length()], s.values.contents()[0..s.values.length()]);
        }
    }
}

fn proposeForSlot(d: *DrafterState, slot: u32, anchor: u32, k: u32, out_tokens: [*]u32, cursor: *usize) !u32 {
    if (k == 0) return 0;
    const c = d.model.graph.config;
    if (anchor >= c.vocab) return error.BadDraftOptions;
    if (slot == 0) {
        if (d.model.committed_end == 0) return error.DraftContextNotReady;
        var tree = try d.model.proposeOptions(anchor, .{ .nodes = k, .children = 1 });
        defer tree.deinit();
        const n = @min(tree.tokens.len, k);
        for (0..n) |i| out_tokens[cursor.* + i] = tree.tokens[i];
        cursor.* += n;
        return @intCast(n);
    } else {
        const x = d.contexts[slot] orelse return error.DraftContextNotReady;
        try d.model.swap(x);
        defer d.model.swap(x) catch {};
        if (d.model.committed_end == 0) return error.DraftContextNotReady;
        var tree = try d.model.proposeOptions(anchor, .{ .nodes = k, .children = 1 });
        defer tree.deinit();
        const n = @min(tree.tokens.len, k);
        for (0..n) |i| out_tokens[cursor.* + i] = tree.tokens[i];
        cursor.* += n;
        return @intCast(n);
    }
}

fn proposeTree(d: *DrafterState, anchor: u32, nodes: u32) !q.dflash.selector.Tree {
    return d.model.proposeOptions(anchor, .{ .nodes = nodes, .children = 16 });
}

fn absorbGatheredRows(state: *CoreState, slot: u32, rows: u32) !void {
    if (rows == 0) return;
    const d = state.drafter orelse return;
    const r = state.runner orelse return error.NotLoaded;
    if (slot == 0) {
        const ring = modelRing(d);
        try ring.absorb(d.gather, 0, rows);
        try d.model.flush();
        if (d.model.committed_end != r.offsets[0]) return error.BadDraftPosition;
    } else {
        const x = d.contexts[slot] orelse return error.DraftContextNotReady;
        try d.model.swap(x);
        defer d.model.swap(x) catch {};
        const ring = modelRing(d);
        try ring.absorb(d.gather, 0, rows);
        try d.model.flush();
        if (d.model.committed_end != r.offsets[slot]) return error.BadDraftPosition;
    }
}

fn packMtpOutput(out_tokens: [*]u32, out_counts: [*]u32, emitted: *const [MAX_SLOTS_CAP][16]u32, emitted_n: *const [MAX_SLOTS_CAP]u32, n: usize) !void {
    var cursor: usize = 0;
    for (0..n) |i| {
        const cnt: usize = emitted_n[i];
        if (cnt == 0) return error.EmptyAcceptedDraft;
        @memcpy(out_tokens[cursor..][0..cnt], emitted[i][0..cnt]);
        out_counts[i] = @intCast(cnt);
        cursor += cnt;
    }
}

fn runMtpBatch(state: *CoreState, slot_ids: []const u32, tokens: []const u32, out: *abi.SfStepOutput) !void {
    const r = state.runner orelse return error.NotLoaded;
    const n = slot_ids.len;
    const out_tokens: [*]u32 = @ptrCast(out.out_tokens);
    const out_counts: [*]u32 = @ptrCast(out.out_accepted_counts);
    var eligible: [MAX_SLOTS_CAP]bool = @splat(false);
    var any_eligible = false;
    var plain_slots: [MAX_SLOTS_CAP]u32 = undefined;
    var plain_tokens: [MAX_SLOTS_CAP]u32 = undefined;
    var plain_idx: [MAX_SLOTS_CAP]usize = undefined;
    var plain_n: usize = 0;
    for (slot_ids, tokens, 0..) |sid, tok, i| {
        var ok = false;
        if (state.drafter) |d| {
            if (state.drafter_synced[sid]) {
                const cend = if (sid == 0) d.model.committed_end else if (d.contexts[sid]) |x| x.committed_end else 0;
                if (cend == r.offsets[sid] and r.capacity - r.offsets[sid] >= 2) ok = true;
            }
        }
        eligible[i] = ok;
        if (ok) {
            any_eligible = true;
        } else {
            plain_slots[plain_n] = sid;
            plain_tokens[plain_n] = tok;
            plain_idx[plain_n] = i;
            plain_n += 1;
        }
    }
    var emitted: [MAX_SLOTS_CAP][16]u32 = undefined;
    var emitted_n: [MAX_SLOTS_CAP]u32 = @splat(0);
    if (plain_n > 0) {
        runDecodeBatch(state, plain_slots[0..plain_n], plain_tokens[0..plain_n]) catch |err| return err;
        var plain_out: [MAX_SLOTS_CAP]u32 = undefined;
        argmaxRows(state, 0, plain_n, plain_out[0..plain_n]) catch |err| return err;
        for (0..plain_n) |j| {
            const i = plain_idx[j];
            emitted[i][0] = plain_out[j];
            emitted_n[i] = 1;
        }
    }
    if (!any_eligible) {
        try packMtpOutput(out_tokens, out_counts, &emitted, &emitted_n, n);
        return;
    }
    var start_i: usize = 0;
    while (start_i < n) {
        var chunk_idx: [MAX_SLOTS_CAP]usize = undefined;
        var chunk_n: usize = 0;
        var total_rows: u32 = 0;
        var ids_buf: [MAX_SLOTS_CAP][16]u32 = undefined;
        var parents_buf: [MAX_SLOTS_CAP][16]i32 = undefined;
        var rows_buf: [MAX_SLOTS_CAP]u32 = undefined;
        var firsts_buf: [MAX_SLOTS_CAP]u32 = undefined;
        var i = start_i;
        while (i < n and chunk_n < 8) : (i += 1) {
            if (!eligible[i]) continue;
            const sid = slot_ids[i];
            const available = r.capacity - r.offsets[sid];
            const nodes: u32 = @intCast(@min(@as(usize, 15), available - 1));
            if (nodes == 0) continue;
            chunk_idx[chunk_n] = i;
            chunk_n += 1;
        }
        if (chunk_n == 0) {
            start_i += 1;
            continue;
        }
        const d = state.drafter.?;
        if (chunk_n == 1) {
            const only_i = chunk_idx[0];
            const sid = slot_ids[only_i];
            const anchor = tokens[only_i];
            const available = r.capacity - r.offsets[sid];
            const nodes: u32 = @intCast(@min(@as(usize, 15), available - 1));
            var tree: q.dflash.selector.Tree = undefined;
            if (sid == 0) {
                tree = proposeTree(d, anchor, nodes) catch |err| return err;
            } else {
                const x = d.contexts[sid] orelse return error.DraftContextNotReady;
                d.model.swap(x) catch |err| return err;
                defer d.model.swap(x) catch {};
                tree = proposeTree(d, anchor, nodes) catch |err| return err;
            }
            defer tree.deinit();
            const n_nodes = @min(tree.tokens.len, 15);
            const n_rows: u32 = 1 + @as(u32, @intCast(n_nodes));
            ids_buf[0][0] = anchor;
            @memcpy(ids_buf[0][1..][0..n_nodes], tree.tokens[0..n_nodes]);
            parents_buf[0][0] = -1;
            for (0..n_nodes) |k| parents_buf[0][1 + k] = tree.parents[k] + 1;
            rows_buf[0] = n_rows;
            firsts_buf[0] = 0;
            total_rows = n_rows;
        } else {
            var entries: [8]q.dflash.runtime_model.Model.Proposal = undefined;
            var trees: [8]q.dflash.selector.Tree = undefined;
            for (0..chunk_n) |k| {
                const slot_i = chunk_idx[k];
                const sid = slot_ids[slot_i];
                const anchor = tokens[slot_i];
                const available = r.capacity - r.offsets[sid];
                const nodes: u32 = @intCast(@min(@as(usize, 7), available - 1));
                const ctx: ?*q.dflash.runtime_model.Context = if (sid == 0) null else (d.contexts[sid] orelse return error.DraftContextNotReady);
                entries[k] = .{ .context = ctx, .pending = anchor, .nodes = nodes, .costs = &.{}, .overhead_ms = 0, .defer_price = true };
            }
            d.model.proposeBatch(entries[0..chunk_n], trees[0..chunk_n]) catch |err| return err;
            defer {
                for (0..chunk_n) |k| trees[k].deinit();
            }
            for (0..chunk_n) |k| {
                const slot_i = chunk_idx[k];
                const anchor = tokens[slot_i];
                const n_nodes = @min(trees[k].tokens.len, 7);
                const n_rows: u32 = 1 + @as(u32, @intCast(n_nodes));
                ids_buf[k][0] = anchor;
                @memcpy(ids_buf[k][1..][0..n_nodes], trees[k].tokens[0..n_nodes]);
                parents_buf[k][0] = -1;
                for (0..n_nodes) |j| parents_buf[k][1 + j] = trees[k].parents[j] + 1;
                rows_buf[k] = n_rows;
                firsts_buf[k] = total_rows;
                total_rows += n_rows;
            }
        }
        if (chunk_n == 0) {
            start_i += 1;
            continue;
        }
        var inputs: [MAX_SLOTS_CAP]q.round_plan.Input = undefined;
        for (0..chunk_n) |k| {
            const slot_i = chunk_idx[k];
            const sid = slot_ids[slot_i];
            const rows: usize = @intCast(rows_buf[k]);
            inputs[k] = .{ .slot = sid, .start = r.offsets[sid], .capacity = r.capacity, .ids = ids_buf[k][0..rows], .parents = parents_buf[k][0..rows] };
        }
        const round_ptr = try r.allocator.create(q.round_plan.Round);
        round_ptr.* = try q.round_plan.Round.init(r.allocator, inputs[0..chunk_n], @intCast(r.model.config.conv_kernel), r.slots, @intCast(r.model.config.vocab));
        errdefer {
            round_ptr.deinit();
            r.allocator.destroy(round_ptr);
        }
        try r.verifyHead(round_ptr, .all);
        if (chunk_n == 1 and total_rows <= tree_round.max_rows) {
            const slot_i = chunk_idx[0];
            const sid = slot_ids[slot_i];
            const rows: usize = @intCast(rows_buf[0]);
            const budget: u32 = @min(MAX_DRAFT_WIDTH + 1, state.max_seq_len - r.offsets[sid]);
            const matcher = if (state.matcher) |*m| m else return error.NotLoaded;
            const commit_ops = state.commit_ops orelse return error.NotLoaded;
            const drafter = state.drafter orelse return error.NotLoaded;
            const logits = r.model.frame.get(.logits);
            const vocab: u32 = @intCast(r.model.config.vocab);
            const shape = tree_round.Match{ .rows = @intCast(rows), .vocab = vocab, .budget = budget, .eos_count = 0 };
            const pick = r.model.queue.commandBuffer();
            const e = pick.compute(.concurrent);
            _ = matcher.encode(e, .{ .buf = logits.buffer, .off = logits.offset }, ids_buf[0][0..rows], parents_buf[0][0..rows], vocab, budget, &.{}) catch |err| return err;
            const result_ref = tree_commit_gpu.Ref{ .buf = matcher.buffers[4] };
            commit_ops.taps(e, result_ref, .{ .buf = r.taps.buffer }, .{ .buf = drafter.gather }, .{ .rows = @intCast(rows), .width = r.taps.width, .capacity = r.taps.capacity, .planes = 5 }) catch |err| return err;
            e.end();
            pick.commit();
            const keep = r.model.queue.commandBuffer();
            const k = keep.compute(.concurrent);
            r.keepDevice(round_ptr, k, commit_ops, result_ref) catch |err| return err;
            k.end();
            pick.wait();
            if (q.decode_round.gpuFailed(pick, "mtp picks")) return error.DrawGpuFailure;
            const decoded = matcher.read(shape) catch |err| return err;
            if (decoded.status != .ok) return error.InvalidTargetDraftRound;
            keep.commit();
            var keep_waited = false;
            errdefer if (!keep_waited) keep.wait();
            r.completeDeviceKeep(round_ptr, decoded.path) catch |err| return err;
            const tlen = decoded.tokens.len;
            if (tlen == 0 or tlen > 16) return error.EmptyAcceptedDraft;
            @memcpy(emitted[slot_i][0..tlen], decoded.tokens);
            emitted_n[slot_i] = @intCast(tlen);
            absorbGatheredRows(state, sid, @intCast(decoded.path.len)) catch |err| return err;
            keep.wait();
            keep_waited = true;
            if (q.decode_round.gpuFailed(keep, "mtp keep")) return error.RoundGpuFailure;
            round_ptr.deinit();
            r.allocator.destroy(round_ptr);
            start_i = chunk_idx[chunk_n - 1] + 1;
            continue;
        }
        var picks_out: [128]u32 = undefined;
        argmaxRows(state, 0, @intCast(total_rows), picks_out[0..@as(usize, @intCast(total_rows))]) catch |err| return err;
        var picks_pick: [128]tree_round.Pick = undefined;
        for (0..@as(usize, @intCast(total_rows))) |pi| picks_pick[pi] = .{ .token = picks_out[pi], .nonfinite = 0 };
        var paths_buf: [MAX_SLOTS_CAP][16]u32 = undefined;
        var paths: [MAX_SLOTS_CAP][]const u32 = undefined;
        var tokens_buf: [MAX_SLOTS_CAP][16]u32 = undefined;
        const vocab: u32 = @intCast(r.model.config.vocab);
        for (0..chunk_n) |k| {
            const slot_i = chunk_idx[k];
            const rows: usize = @intCast(rows_buf[k]);
            const first: usize = @intCast(firsts_buf[k]);
            const budget: u32 = @min(MAX_DRAFT_WIDTH + 1, state.max_seq_len - r.offsets[slot_ids[slot_i]]);
            const match = tree_round.Match{ .rows = @intCast(rows), .vocab = vocab, .budget = budget, .eos_count = 0 };
            const result = try tree_round.oracle(match, ids_buf[k][0..rows], parents_buf[k][0..rows], picks_pick[first..][0..rows], &.{});
            const decoded = try tree_round.decode(&result, match);
            if (decoded.status != .ok) return error.InvalidTargetDraftRound;
            const plen = decoded.path.len;
            if (plen == 0 or plen > 16) return error.EmptyAcceptedDraft;
            @memcpy(paths_buf[k][0..plen], decoded.path);
            paths[k] = paths_buf[k][0..plen];
            const tlen = decoded.tokens.len;
            if (tlen == 0 or tlen > 16) return error.EmptyAcceptedDraft;
            @memcpy(tokens_buf[k][0..tlen], decoded.tokens);
            @memcpy(emitted[slot_i][0..tlen], tokens_buf[k][0..tlen]);
            emitted_n[slot_i] = @intCast(tlen);
        }
        r.keep(round_ptr, paths[0..chunk_n]) catch |err| return err;
        for (0..chunk_n) |k| {
            const slot_i = chunk_idx[k];
            const sid = slot_ids[slot_i];
            const plen = paths[k].len;
            var abs_rows: [16]u32 = undefined;
            const first: u32 = firsts_buf[k];
            for (0..plen) |j| abs_rows[j] = first + paths[k][j];
            absorbTapRows(state, sid, abs_rows[0..plen], true) catch |err| return err;
        }
        round_ptr.deinit();
        r.allocator.destroy(round_ptr);
        start_i = chunk_idx[chunk_n - 1] + 1;
    }
    try packMtpOutput(out_tokens, out_counts, &emitted, &emitted_n, n);
}

fn attachDrafter(state: *CoreState, dir: []const u8) !*DrafterState {
    const model = state.model orelse return error.NotLoaded;
    const runner = state.runner orelse return error.NotLoaded;
    if (state.drafter != null) return error.DrafterAlreadyLoaded;
    state.scratch.persistentMode();
    const io = state.threaded.io();
    const draft_model = try q.dflash.runtime_model.Model.load(state.allocator, io, model, dir, .prepared_q4_reference);
    errdefer draft_model.deinit();
    const stride: usize = @as(usize, draft_model.graph.config.tapWidth()) * 2;
    const gather = try model.device.buffer(@as(usize, 128) * stride, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer gather.deinit();
    const d = try state.allocator.create(DrafterState);
    d.* = .{ .model = draft_model, .gather = gather, .gather_stride = stride, .gather_rows = 128, .max_slots = state.max_slots };
    draft_model.allocator = state.scratch.allocator();
    draft_model.backend.allocator = state.scratch.allocator();
    var s: u32 = 1;
    while (s < state.max_slots) : (s += 1) {
        d.contexts[s] = q.dflash.runtime_model.Context.init(state.allocator, draft_model, true) catch null;
    }
    runner.capture_taps = true;
    for (draft_model.graph.config.taps, &runner.taps.ids) |id, *to| to.* = id;
    for (&state.drafter_synced) |*syn| syn.* = false;
    state.drafter = d;
    return d;
}

fn draftLoad(
    core_ptr: ?*abi.SfCore,
    params: ?*const abi.SfDraftLoadParams,
    out_drafter: ?*?*abi.SfDrafter,
    out_desc: ?*abi.SfDrafterDesc,
) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_load received NULL params");
    const out_d = out_drafter orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_load received NULL out_drafter");
    const desc = out_desc orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_load received NULL out_desc");
    if (p.struct_size < @sizeOf(abi.SfDraftLoadParams)) return failCore(state, abi.SF_ERR_INVALID_ARG, "SfDraftLoadParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfDraftLoadParams ABI major mismatch");
    if (p.flags != 0) return failCore(state, abi.SF_ERR_UNSUPPORTED, "SfDraftLoadParams.flags must be 0");
    const dir_z = p.drafter_dir orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "drafter_dir is NULL");
    const dir = std.mem.span(dir_z);
    if (dir.len == 0 or std.mem.eql(u8, dir, "mock") or std.mem.eql(u8, dir, "none")) {
        return failCore(state, abi.SF_ERR_WEIGHTS, "qwen3.8-27b drafter requires a real checkpoint directory");
    }
    const d = attachDrafter(state, dir) catch |err| return failCore(state, abi.SF_ERR_WEIGHTS, @errorName(err));
    desc.* = std.mem.zeroes(abi.SfDrafterDesc);
    desc.struct_size = @sizeOf(abi.SfDrafterDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.max_draft_width = DRAFTER_MAX_WIDTH;
    desc.step1_width = DRAFTER_MAX_WIDTH;
    desc.est_draft_us = 0;
    desc.drafter_flags = abi.SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB | abi.SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT;
    out_d.* = @ptrCast(d);
    return abi.SF_OK;
}

fn draftDestroy(core_ptr: ?*abi.SfCore, drafter: ?*abi.SfDrafter) callconv(.c) void {
    const state = asState(core_ptr) orelse return;
    const ptr = drafter orelse return;
    const d: *DrafterState = @ptrCast(@alignCast(ptr));
    if (state.drafter == d) state.drafter = null;
    if (state.runner) |r| r.capture_taps = false;
    state.scratch.persistentMode();
    state.destroyDrafter(d);
}

fn draftResetSlot(core_ptr: ?*abi.SfCore, drafter: ?*abi.SfDrafter, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const ptr = drafter orelse return abi.SF_ERR_INVALID_ARG;
    const d: *DrafterState = @ptrCast(@alignCast(ptr));
    if (slot_id >= d.max_slots) return failCore(state, abi.SF_ERR_INVALID_SLOT, "invalid drafter slot");
    state.scratch.persistentMode();
    if (slot_id == 0) {
        d.model.reset() catch |err| {
            return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
        };
    } else if (d.contexts[slot_id]) |x| {
        x.reset(d.model.graph.config) catch |err| return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    }
    state.drafter_synced[slot_id] = false;
    return abi.SF_OK;
}

fn draftCloneSlot(core_ptr: ?*abi.SfCore, drafter: ?*abi.SfDrafter, src_slot_id: u32, dst_slot_id: u32, prefix_tokens: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const ptr = drafter orelse return abi.SF_ERR_INVALID_ARG;
    const d: *DrafterState = @ptrCast(@alignCast(ptr));
    if (src_slot_id >= d.max_slots or dst_slot_id >= d.max_slots) return failCore(state, abi.SF_ERR_INVALID_SLOT, "invalid drafter slot");
    if (src_slot_id == dst_slot_id) return abi.SF_OK;
    if (!state.drafter_synced[src_slot_id]) return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "source drafter slot is not synced");
    const r = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    if (prefix_tokens != r.offsets[src_slot_id]) return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "drafter clone requires exact prefix match");
    state.scratch.persistentMode();
    copyDrafterState(d, src_slot_id, dst_slot_id) catch |err| return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    state.drafter_synced[dst_slot_id] = true;
    return abi.SF_OK;
}

fn draftAbsorb(core_ptr: ?*abi.SfCore, drafter: ?*abi.SfDrafter, slot_ids: ?[*]const u32, accepted_counts: ?[*]const u32, num_slots: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    _ = drafter orelse return abi.SF_ERR_INVALID_ARG;
    if (num_slots == 0) return abi.SF_OK;
    if (state.last_taps_absorbed) return abi.SF_OK;
    const ids = slot_ids orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_absorb NULL slot_ids");
    const acc = accepted_counts orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_absorb NULL accepted_counts");
    const lt = state.last_taps orelse return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "draft_absorb without prior target taps");
    state.scratch.resetStep();
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const sid = ids[i];
        const count = acc[i];
        if (count == 0) continue;
        var found: ?u32 = null;
        var k: u32 = 0;
        while (k < lt.n) : (k += 1) if (lt.slots[k] == sid) {
            found = k;
            break;
        };
        const idx = found orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_absorb slot not in last step");
        if (count > lt.rows[idx]) return failCore(state, abi.SF_ERR_INVALID_ARG, "accepted count exceeds last step rows");
        absorbTapsForSlot(state, sid, lt.firsts[idx], count, true) catch |err| return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
    }
    state.last_taps_absorbed = true;
    return abi.SF_OK;
}

fn draftPropose(core_ptr: ?*abi.SfCore, drafter: ?*abi.SfDrafter, in_ptr: ?*const abi.SfDraftProposeInput, out_ptr: ?*abi.SfDraftProposeOutput) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const dptr = drafter orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose NULL drafter");
    const d: *DrafterState = @ptrCast(@alignCast(dptr));
    const inp = in_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose NULL input");
    const out = out_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose NULL output");
    if (inp.struct_size < @sizeOf(abi.SfDraftProposeInput) or out.struct_size < @sizeOf(abi.SfDraftProposeOutput)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose struct_size too small");
    }
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        return failCore(state, abi.SF_ERR_ABI_MISMATCH, "draft_propose ABI major mismatch");
    }
    if (inp.flags != 0) return failCore(state, abi.SF_ERR_UNSUPPORTED, "draft_propose flags must be 0");
    if (inp.num_slots == 0) return abi.SF_OK;
    if (inp.slot_ids == null or inp.pos_offsets == null or inp.anchor_tokens == null or inp.target_widths == null) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose NULL input slice");
    }
    if (out.out_draft_tokens == null or out.out_widths == null) {
        return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "draft_propose NULL output buffers");
    }
    const r = state.runner orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded");
    const slot_ids: []const u32 = @as([*]const u32, @ptrCast(inp.slot_ids))[0..inp.num_slots];
    const pos_offsets: []const u32 = @as([*]const u32, @ptrCast(inp.pos_offsets))[0..inp.num_slots];
    const anchors: []const u32 = @as([*]const u32, @ptrCast(inp.anchor_tokens))[0..inp.num_slots];
    const widths: []const u32 = @as([*]const u32, @ptrCast(inp.target_widths))[0..inp.num_slots];
    const vocab: u32 = @intCast(d.model.graph.config.vocab);
    var cap_needed: u32 = 0;
    for (slot_ids, pos_offsets, anchors, widths, 0..) |sid, pos, anchor, w, i| {
        if (sid >= state.max_slots or !state.active[sid]) return failCore(state, abi.SF_ERR_INVALID_SLOT, "invalid slot in draft_propose");
        for (slot_ids[0..i]) |prev| if (prev == sid) return failCore(state, abi.SF_ERR_INVALID_ARG, "duplicate slot in draft_propose");
        if (pos != r.offsets[sid]) return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose pos mismatch");
        if (anchor >= vocab) return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose anchor out of range");
        const k = @min(w, DRAFTER_MAX_WIDTH);
        if (pos + k + 1 > state.max_seq_len) return failCore(state, abi.SF_ERR_INVALID_ARG, "draft_propose exceeds max_seq_len");
        cap_needed += k;
    }
    if (out.out_tokens_cap < cap_needed) return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "draft_propose out_tokens_cap too small");
    const out_tokens: [*]u32 = @ptrCast(out.out_draft_tokens);
    const out_widths: [*]u32 = @ptrCast(out.out_widths);
    const conf: ?[*]f32 = if (out.out_confidences != null) @ptrCast(out.out_confidences) else null;
    state.scratch.resetStep();
    var cursor: usize = 0;
    var conf_cursor: usize = 0;
    for (slot_ids, anchors, widths, 0..) |sid, anchor, w, i| {
        const k = @min(w, DRAFTER_MAX_WIDTH);
        const n = proposeForSlot(d, sid, anchor, k, out_tokens, &cursor) catch |err| {
            return failCore(state, abi.SF_ERR_BACKEND, @errorName(err));
        };
        out_widths[i] = n;
        if (conf) |cptr| {
            for (0..n) |j| cptr[conf_cursor + j] = 0.0;
            conf_cursor += n;
        }
    }
    return abi.SF_OK;
}

fn draftSpill(core_ptr: ?*abi.SfCore, _: ?*abi.SfDrafter, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "draft_spill is not enabled");
}

fn draftRestore(core_ptr: ?*abi.SfCore, _: ?*abi.SfDrafter, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "draft_restore is not enabled");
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
    .vision_encode = null,
    .vision_span_free = null,
};

export fn sf_core_export_v1() callconv(.c) *const abi.SfCoreVtableV1 {
    return &CORE_VTABLE_V1;
}
