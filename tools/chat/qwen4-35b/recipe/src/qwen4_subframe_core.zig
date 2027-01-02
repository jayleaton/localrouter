//! SubFrame v1.0-candidate Metal Zig model core for Qwen4-35B-A3B (EXL3 4.08 bpw).
//! Wraps the pinned TensorFold RC13 Metal engine, vision tower and DFlash2 drafter behind
//! include/subframe_core.h: zero per-op dynamic dispatch, zero steady-state heap allocations,
//! zero tuning getenv() switches.
const std = @import("std");
const abi = @import("subframe_abi");
const M = @import("metal");
const tf = @import("tensorfold");
const Api = @import("engine_api");
const lanes = @import("lanes");
const F = @import("qwen4").family;
const WindowCosts = @import("qwen4").window_costs;
const Vision = @import("native/qwen4_images.zig").Vision;
const DFlash = @import("native/qwen4_dflash2.zig").Drafter;

const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);
const Snap = F.snapshot.Snapshot(B);
const ArgmaxOut = F.gpu_ops.Ops(G).ArgmaxOut;
const Features = lanes.backend.Features;
const Absorb = lanes.drafter.Absorb;
const Hold = lanes.drafter.Hold;
const Stream = lanes.stream.Stream;

const MAX_SLOTS: u32 = 8;
const DEFAULT_SEQ_LEN: u32 = 32768;
const MAX_SEQ_LEN_CAP: u32 = 1048576;
const MAX_TOPK: u32 = 64;
const ARGMAX_SCRATCH_ROWS: usize = 256;
const MAX_GROUPS: u32 = 32;
const MAX_DRAFT_WIDTH: u32 = 7;
const KV_PAGE_TOKENS: u32 = 16;

const CAPABILITIES_JSON =
    "{\"backend\":\"metal\",\"lang\":\"zig\",\"model_id\":\"qwen4-35b-a3b-metal\"," ++
    "\"family\":\"qwen4_moe\",\"quant\":\"exl3\",\"bits_per_weight\":4.08,\"layers\":40," ++
    "\"vocab_size\":248320,\"vision\":true,\"drafter\":\"DFlash2\",\"max_draft_width\":7," ++
    "\"speculative\":true}";

// ---------------------------------------------------------------------------
// Metal kernels: exact argmax, exact top-K (K <= 64, score desc / id asc) and full-vocab LSE.
// ---------------------------------------------------------------------------
const kernel_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct TopkParams { uint rows; uint vocab; uint k; uint stride; uint groups; };
    \\struct Entry { uint key; uint id; };
    \\inline uint q4_key(float v) {
    \\  uint b = as_type<uint>(v);
    \\  if ((b & 0x7fffffffu) == 0u) b = 0u;
    \\  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    \\}
    \\inline float q4_val(uint k) {
    \\  uint b = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    \\  return as_type<float>(b);
    \\}
    \\inline bool q4_before(uint ka, uint ia, uint kb, uint ib) {
    \\  return ka > kb || (ka == kb && ia < ib);
    \\}
    \\kernel void q4_argmax(const device float* logits [[buffer(0)]], device uint* out [[buffer(1)]],
    \\    constant TopkParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint row = tg.y;
    \\  const device float* x = logits + ulong(row) * p.stride;
    \\  uint best_k = 0u, best_i = 0xffffffffu;
    \\  for (uint i = tid; i < p.vocab; i += 256u) {
    \\    const uint k = q4_key(x[i]);
    \\    if (best_i == 0xffffffffu || q4_before(k, i, best_k, best_i)) { best_k = k; best_i = i; }
    \\  }
    \\  for (ushort o = 16; o > 0; o >>= 1) {
    \\    const uint ok = simd_shuffle_xor(best_k, o), oi = simd_shuffle_xor(best_i, o);
    \\    if (q4_before(ok, oi, best_k, best_i)) { best_k = ok; best_i = oi; }
    \\  }
    \\  threadgroup uint tgk[8];
    \\  threadgroup uint tgi[8];
    \\  if (lane == 0u) { tgk[sg] = best_k; tgi[sg] = best_i; }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  uint k = (lane < 8u) ? tgk[lane] : 0u;
    \\  uint i = (lane < 8u) ? tgi[lane] : 0xffffffffu;
    \\  for (ushort o = 4; o > 0; o >>= 1) {
    \\    const uint ok = simd_shuffle_xor(k, o), oi = simd_shuffle_xor(i, o);
    \\    if (q4_before(ok, oi, k, i)) { k = ok; i = oi; }
    \\  }
    \\  if (sg == 0u && lane == 0u) out[row] = i;
    \\}
    \\kernel void q4_topk_part(const device float* logits [[buffer(0)]], device uint* part_ids [[buffer(1)]],
    \\    device float* part_scores [[buffer(2)]], device float* lse_part [[buffer(3)]],
    \\    constant TopkParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup Entry heap[2048];
    \\  const uint row = tg.y;
    \\  const uint g = tg.z;
    \\  const uint K = p.k;
    \\  const device float* x = logits + ulong(row) * p.stride;
    \\  const uint chunk = (p.vocab + p.groups - 1u) / p.groups;
    \\  const uint beg = g * chunk;
    \\  const uint end = min(beg + chunk, p.vocab);
    \\  const uint base = tid * 64u;
    \\  uint count = 0u;
    \\  float m = -INFINITY, s = 0.0f;
    \\  bool nan = false;
    \\  for (uint i = beg + tid; i < end; i += 32u) {
    \\    const float v = x[i];
    \\    if (isnan(v)) { nan = true; }
    \\    else if (v != -INFINITY) {
    \\      if (v > m) { s = s * exp(m - v) + 1.0f; m = v; } else { s += exp(v - m); }
    \\    }
    \\    const uint k = q4_key(v);
    \\    const uint id = i;
    \\    if (count < K) {
    \\      uint at = count;
    \\      while (at > 0u && q4_before(k, id, heap[base + at - 1u].key, heap[base + at - 1u].id)) {
    \\        heap[base + at] = heap[base + at - 1u];
    \\        at--;
    \\      }
    \\      heap[base + at] = { k, id };
    \\      count++;
    \\    } else if (q4_before(k, id, heap[base + K - 1u].key, heap[base + K - 1u].id)) {
    \\      uint at = K - 1u;
    \\      while (at > 0u && q4_before(k, id, heap[base + at - 1u].key, heap[base + at - 1u].id)) {
    \\        heap[base + at] = heap[base + at - 1u];
    \\        at--;
    \\      }
    \\      heap[base + at] = { k, id };
    \\    }
    \\  }
    \\  if (nan) { m = NAN; s = NAN; }
    \\  for (ushort o = 16; o > 0; o >>= 1) {
    \\    const float om = simd_shuffle_xor(m, o), os = simd_shuffle_xor(s, o);
    \\    if (isnan(om) || isnan(m)) { m = NAN; s = NAN; }
    \\    else if (om > m) { s = s * exp(m - om) + os; m = om; }
    \\    else { s += os * exp(om - m); }
    \\  }
    \\  for (uint j = count; j < 64u; ++j) heap[base + j] = { 0u, 0xffffffffu };
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  uint ptr = 0u;
    \\  const uint out_base = (row * p.groups + g) * K;
    \\  for (uint j = 0u; j < K; ++j) {
    \\    const Entry e = heap[base + ptr];
    \\    uint bk = e.key, bi = e.id, bl = tid;
    \\    for (ushort o = 16; o > 0; o >>= 1) {
    \\      const uint ok = simd_shuffle_xor(bk, o), oi = simd_shuffle_xor(bi, o), ol = simd_shuffle_xor(bl, o);
    \\      if (q4_before(ok, oi, bk, bi)) { bk = ok; bi = oi; bl = ol; }
    \\    }
    \\    if (lane == 0u) {
    \\      part_ids[out_base + j] = bi;
    \\      part_scores[out_base + j] = q4_val(bk);
    \\    }
    \\    if (tid == bl) ptr++;
    \\  }
    \\  if (tid == 0u) {
    \\    lse_part[row * p.groups + g] = isnan(m) ? NAN : (m == -INFINITY ? -INFINITY : m + log(s));
    \\  }
    \\}
    \\kernel void q4_topk_merge(const device uint* part_ids [[buffer(0)]], const device float* part_scores [[buffer(1)]],
    \\    device uint* out_ids [[buffer(2)]], device float* out_scores [[buffer(3)]],
    \\    const device float* lse_part [[buffer(4)]], device float* out_lse [[buffer(5)]],
    \\    constant TopkParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup Entry heap[2048];
    \\  const uint row = tg.y;
    \\  const uint K = p.k;
    \\  const uint cand = p.groups * K;
    \\  const uint chunk = (cand + 31u) / 32u;
    \\  const uint beg = tid * chunk;
    \\  const uint end = min(beg + chunk, cand);
    \\  const uint base = tid * 64u;
    \\  uint count = 0u;
    \\  const uint row_base = row * p.stride;
    \\  for (uint i = beg; i < end; ++i) {
    \\    const float sc = part_scores[row_base + i];
    \\    const uint id = part_ids[row_base + i];
    \\    const uint k = q4_key(sc);
    \\    if (count < K) {
    \\      uint at = count;
    \\      while (at > 0u && q4_before(k, id, heap[base + at - 1u].key, heap[base + at - 1u].id)) {
    \\        heap[base + at] = heap[base + at - 1u];
    \\        at--;
    \\      }
    \\      heap[base + at] = { k, id };
    \\      count++;
    \\    } else if (q4_before(k, id, heap[base + K - 1u].key, heap[base + K - 1u].id)) {
    \\      uint at = K - 1u;
    \\      while (at > 0u && q4_before(k, id, heap[base + at - 1u].key, heap[base + at - 1u].id)) {
    \\        heap[base + at] = heap[base + at - 1u];
    \\        at--;
    \\      }
    \\      heap[base + at] = { k, id };
    \\    }
    \\  }
    \\  for (uint j = count; j < 64u; ++j) heap[base + j] = { 0u, 0xffffffffu };
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  uint ptr = 0u;
    \\  for (uint j = 0u; j < K; ++j) {
    \\    const Entry e = heap[base + ptr];
    \\    uint bk = e.key, bi = e.id, bl = tid;
    \\    for (ushort o = 16; o > 0; o >>= 1) {
    \\      const uint ok = simd_shuffle_xor(bk, o), oi = simd_shuffle_xor(bi, o), ol = simd_shuffle_xor(bl, o);
    \\      if (q4_before(ok, oi, bk, bi)) { bk = ok; bi = oi; bl = ol; }
    \\    }
    \\    if (lane == 0u) {
    \\      out_ids[row * K + j] = bi;
    \\      out_scores[row * K + j] = q4_val(bk);
    \\    }
    \\    if (tid == bl) ptr++;
    \\  }
    \\  if (tid == 0u) {
    \\    float m = -INFINITY, s = 0.0f;
    \\    bool nan = false;
    \\    for (uint g = 0u; g < p.groups; ++g) {
    \\      const float v = lse_part[row * p.groups + g];
    \\      if (isnan(v)) { nan = true; }
    \\      else if (v != -INFINITY) {
    \\        if (v > m) { s = s * exp(m - v) + 1.0f; m = v; } else { s += exp(v - m); }
    \\      }
    \\    }
    \\    out_lse[row] = nan ? NAN : (m == -INFINITY ? -INFINITY : m + log(s));
    \\  }
    \\}
;
const TopkParams = extern struct { rows: u32, vocab: u32, k: u32, stride: u32, groups: u32 };

const Kernels = struct {
    lib: M.Library,
    argmax: M.Pipeline,
    topk: M.Pipeline,
    topk_merge: M.Pipeline,
    pub fn load(device: M.Device) !Kernels {
        const lib = try M.Library.fromSource(device, kernel_source, M.CompileOptions.mlx());
        errdefer lib.deinit();
        const argmax = try M.Pipeline.init(device, lib, "q4_argmax", false);
        errdefer argmax.deinit();
        const topk = try M.Pipeline.init(device, lib, "q4_topk_part", false);
        errdefer topk.deinit();
        const topk_merge = try M.Pipeline.init(device, lib, "q4_topk_merge", false);
        return .{ .lib = lib, .argmax = argmax, .topk = topk, .topk_merge = topk_merge };
    }
    pub fn deinit(k: *Kernels) void {
        k.topk_merge.deinit();
        k.topk.deinit();
        k.argmax.deinit();
        k.lib.deinit();
        k.* = undefined;
    }
};

const Span = struct {
    rows: []u16,
    tokens: u32,
    gh: u32,
    gw: u32,
    insert_pos: u32,
    hash: u64,
};

const ImageInfo = struct {
    orig_at: u32,
    at: u32,
    rows: u32,
    cols: u32,
    tokens: u32,
    host_rows: []const u16,
};

const Core = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    storage: B,
    e: ?*E = null,
    c: ?*const F.Config = null,
    max_slots: u32 = MAX_SLOTS,
    max_seq_len: u32 = DEFAULT_SEQ_LEN,
    deterministic: bool = false,
    active: []bool = &.{},
    slot_ptrs: []?*E.Slot = &.{},
    streams: []*Stream = &.{},
    drafter_open: []bool = &.{},
    slot_absorb_prompt: []bool = &.{},
    slot_images: []std.ArrayList(ImageInfo) = &.{},
    snapshots: []?Snap = &.{},
    drafter: ?*DFlash = null,
    vision: ?*Vision = null,
    kernels: ?Kernels = null,
    argmax_buf: ?M.Buffer = null,
    topk_ids_buf: ?M.Buffer = null,
    topk_scores_buf: ?M.Buffer = null,
    lse_buf: ?M.Buffer = null,
    topk_part_ids_buf: ?M.Buffer = null,
    topk_part_scores_buf: ?M.Buffer = null,
    lse_part_buf: ?M.Buffer = null,
    gpu_drained: bool = false,
    loaded: bool = false,
    last_error: [512]u8 = @splat(0),
};

threadlocal var g_thread_err: [512]u8 = @splat(0);

fn writeCStr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn asCore(core: ?*abi.SfCore) ?*Core {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn asConstCore(core: ?*const abi.SfCore) ?*const Core {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn failCore(core: *Core, code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(&core.last_error, msg);
    return code;
}

fn failThread(code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(&g_thread_err, msg);
    return code;
}

fn checkHeader(struct_size: u32, abi_version: u32, min_size: usize) abi.SfStatus {
    if (struct_size < min_size) return abi.SF_ERR_INVALID_ARG;
    if (abi_version != 0 and (abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return abi.SF_ERR_ABI_MISMATCH;
    return abi.SF_OK;
}

fn probeCaps(device_index: u32, out_isa: ?*abi.SfIsaCaps, out_dev: ?*abi.SfDeviceCaps) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const isa = out_isa orelse return failThread(abi.SF_ERR_INVALID_ARG, "probe_caps received NULL out_isa");
    const dev = out_dev orelse return failThread(abi.SF_ERR_INVALID_ARG, "probe_caps received NULL out_dev");
    const st_isa = checkHeader(isa.struct_size, isa.abi_version, @sizeOf(abi.SfIsaCaps));
    if (st_isa != abi.SF_OK) return failThread(st_isa, "invalid SfIsaCaps header");
    const st_dev = checkHeader(dev.struct_size, dev.abi_version, @sizeOf(abi.SfDeviceCaps));
    if (st_dev != abi.SF_OK) return failThread(st_dev, "invalid SfDeviceCaps header");
    if (device_index != 0) return failThread(abi.SF_ERR_INVALID_ARG, "Metal core exposes device 0 only");
    const device = M.Device.init() catch return failThread(abi.SF_ERR_BACKEND, "Metal device unavailable");
    defer device.deinit();
    const gen = device.generation();
    const name = std.mem.span(device.name());
    const working = device.maxWorkingSet();
    isa.* = std.mem.zeroes(abi.SfIsaCaps);
    isa.struct_size = @sizeOf(abi.SfIsaCaps);
    isa.abi_version = abi.SF_ABI_VERSION;
    isa.backend_kind = abi.SF_BACKEND_METAL;
    isa.arch_id = gen;
    isa.arch_variant = 0;
    isa.wave_size = 32;
    isa.feature_flags = abi.SF_ISA_FEAT_FP16_MMA | abi.SF_ISA_FEAT_BF16_MMA |
        abi.SF_ISA_FEAT_INT8_WMMA | abi.SF_ISA_FEAT_METAL_TENSOR_UNIT;
    dev.* = std.mem.zeroes(abi.SfDeviceCaps);
    dev.struct_size = @sizeOf(abi.SfDeviceCaps);
    dev.abi_version = abi.SF_ABI_VERSION;
    dev.device_index = 0;
    dev.sm_or_cu_count = if (std.mem.indexOf(u8, name, "Ultra") != null) 64 else if (gen >= 17) 32 else 0;
    dev.os_major = 27;
    dev.os_minor = 3;
    dev.vram_bytes = working;
    dev.uma_carveout_bytes = working;
    dev.l2_bytes = 0;
    dev.mem_bw_gbps_x10 = 0;
    dev.runtime_flags = abi.SF_DEV_FLAG_UNIFIED_MEMORY | abi.SF_DEV_FLAG_METAL4_QUEUES |
        abi.SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED;
    writeCStr(&dev.device_name, name);
    return abi.SF_OK;
}

fn coreCreate(params: ?*const abi.SfCoreCreateParams, out_core: ?*?*abi.SfCore) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const p = params orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_create received NULL params");
    const out = out_core orelse return failThread(abi.SF_ERR_INVALID_ARG, "core_create received NULL out_core");
    if (p.struct_size < @sizeOf(abi.SfCoreCreateParams)) return failThread(abi.SF_ERR_INVALID_ARG, "SfCoreCreateParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failThread(abi.SF_ERR_ABI_MISMATCH, "ABI major version mismatch");
    if (p.device_index != 0) return failThread(abi.SF_ERR_INVALID_ARG, "Metal core exposes device 0 only");
    if ((p.flags & ~abi.SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0) return failThread(abi.SF_ERR_UNSUPPORTED, "unsupported SfCoreCreateParams.flags bit");
    if (p.topology != null) {
        const topo: *const abi.SfTopologyConfig = @ptrCast(p.topology);
        if (topo.struct_size < @sizeOf(abi.SfTopologyConfig)) return failThread(abi.SF_ERR_INVALID_ARG, "SfTopologyConfig.struct_size too small");
        if (topo.tp_size != 1 or topo.pp_size != 1 or topo.ep_size != 1 or topo.world_size != 1)
            return failThread(abi.SF_ERR_UNSUPPORTED, "this core supports tp=1, pp=1, ep=1, world_size=1");
    }
    const gpa = std.heap.c_allocator;
    const core = gpa.create(Core) catch return failThread(abi.SF_ERR_OUT_OF_MEMORY, "out of memory allocating SfCore");
    errdefer gpa.destroy(core);
    const device = M.Device.init() catch return failThread(abi.SF_ERR_BACKEND, "Metal device unavailable");
    errdefer device.deinit();
    const queue = device.queue4() catch device.queue() catch return failThread(abi.SF_ERR_BACKEND, "Metal command queue unavailable");
    errdefer queue.deinit();
    const commands = M.CommandSession.init(gpa, queue);
    const req_slots = p.max_batch_slots;
    const max_slots: u32 = if (req_slots == 0 or req_slots > MAX_SLOTS) MAX_SLOTS else req_slots;
    const req_seq = p.max_seq_len;
    const max_seq: u32 = if (req_seq == 0) DEFAULT_SEQ_LEN else if (req_seq > MAX_SEQ_LEN_CAP) MAX_SEQ_LEN_CAP else req_seq;
    core.* = .{
        .gpa = gpa,
        .io = std.Io.Threaded.global_single_threaded.io(),
        .device = device,
        .queue = queue,
        .commands = commands,
        .storage = .{ .device = device, .queue = queue, .commands = &core.commands },
        .max_slots = max_slots,
        .max_seq_len = max_seq,
        .deterministic = (p.flags & abi.SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0,
    };
    out.* = @ptrCast(core);
    return abi.SF_OK;
}

fn closeLoaded(core: *Core) void {
    if (core.drafter) |d| {
        d.deinit();
        core.drafter = null;
    }
    if (core.vision) |v| {
        v.deinit();
        core.vision = null;
    }
    if (core.e) |e| {
        e.close() catch {};
        core.e = null;
        core.c = null;
    }
    if (core.kernels) |*k| {
        k.deinit();
        core.kernels = null;
    }
    if (core.argmax_buf) |b| {
        b.deinit();
        core.argmax_buf = null;
    }
    if (core.topk_ids_buf) |b| {
        b.deinit();
        core.topk_ids_buf = null;
    }
    if (core.topk_scores_buf) |b| {
        b.deinit();
        core.topk_scores_buf = null;
    }
    if (core.lse_buf) |b| {
        b.deinit();
        core.lse_buf = null;
    }
    if (core.topk_part_ids_buf) |b| {
        b.deinit();
        core.topk_part_ids_buf = null;
    }
    if (core.topk_part_scores_buf) |b| {
        b.deinit();
        core.topk_part_scores_buf = null;
    }
    if (core.lse_part_buf) |b| {
        b.deinit();
        core.lse_part_buf = null;
    }
    if (core.snapshots.len > 0) {
        for (core.snapshots) |*s| if (s.*) |*snap| {
            snap.close() catch {};
            s.* = null;
        };
        core.gpa.free(core.snapshots);
        core.snapshots = &.{};
    }
    if (core.slot_images.len > 0) {
        for (core.slot_images) |*list| {
            for (list.items) |img| core.gpa.free(img.host_rows);
            list.deinit(core.gpa);
        }
        core.gpa.free(core.slot_images);
        core.slot_images = &.{};
    }
    if (core.streams.len > 0) {
        for (core.streams) |s| {
            s.deinit(core.gpa);
            core.gpa.destroy(s);
        }
        core.gpa.free(core.streams);
        core.streams = &.{};
    }
    if (core.slot_ptrs.len > 0) {
        core.gpa.free(core.slot_ptrs);
        core.slot_ptrs = &.{};
    }
    if (core.active.len > 0) {
        core.gpa.free(core.active);
        core.active = &.{};
    }
    if (core.drafter_open.len > 0) {
        core.gpa.free(core.drafter_open);
        core.drafter_open = &.{};
    }
    if (core.slot_absorb_prompt.len > 0) {
        core.gpa.free(core.slot_absorb_prompt);
        core.slot_absorb_prompt = &.{};
    }
    core.loaded = false;
}

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return G.load(a, b, c, p, .hf);
    }
};

fn coreLoadWeights(core_ptr: ?*abi.SfCore, params: ?*const abi.SfWeightLoadParams) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "core_load_weights received NULL params");
    if (p.model_dir == null) return failCore(core, abi.SF_ERR_INVALID_ARG, "core_load_weights received NULL model_dir");
    if (p.struct_size < @sizeOf(abi.SfWeightLoadParams)) return failCore(core, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(core, abi.SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    core.last_error[0] = 0;
    if (core.loaded) closeLoaded(core);
    const dir = std.mem.span(p.model_dir);
    const gpa = core.gpa;
    const io = core.io;
    const ceiling = core.device.maxWorkingSet();
    const budget: u64 = if (ceiling > 0) ceiling -| core.device.allocated() -| (@as(u64, 2) << 30) else std.math.maxInt(u64);
    const prefill: usize = if (budget >= (@as(u64, 48) << 30)) 8192 else 4096;
    const options: F.native_admission.Options = .{
        .capacity = core.max_seq_len,
        .window = 16,
        .streams = core.max_slots,
        .budget = budget,
        .prefill = prefill,
        .all_logits = false,
        .mtp = false,
    };
    var problem: F.Problem = .{};
    const e = E.open(gpa, io, dir, &core.storage, options, &problem, Loader{}) catch |err| {
        var buf: [512]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "Qwen4 Metal load failed: {s} ({s})", .{ if (problem.name().len > 0) problem.name() else "native load", @errorName(err) }) catch "Qwen4 Metal load failed";
        return failCore(core, abi.SF_ERR_WEIGHTS, msg);
    };
    core.e = e;
    core.c = &e.c;
    if (e.c.quant.mode != .exl3) {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_UNSUPPORTED, "this core serves EXL3 Qwen4 checkpoints only");
    }
    core.kernels = Kernels.load(core.device) catch |err| {
        closeLoaded(core);
        var buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "Metal top-k/LSE kernel load failed: {s}", .{@errorName(err)}) catch "Metal kernel load failed";
        return failCore(core, abi.SF_ERR_BACKEND, msg);
    };
    const rows_cap: usize = @max(e.plan.verify, core.max_slots);
    core.argmax_buf = core.device.buffer(rows_cap * 4, M.ResourceOptions.shared) catch |err| {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    };
    core.topk_ids_buf = core.device.buffer(rows_cap * MAX_TOPK * 4, M.ResourceOptions.shared) catch |err| {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    };
    core.topk_scores_buf = core.device.buffer(rows_cap * MAX_TOPK * 4, M.ResourceOptions.shared) catch |err| {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    };
    core.lse_buf = core.device.buffer(rows_cap * 4, M.ResourceOptions.shared) catch |err| {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    };
    const part_entries: usize = rows_cap * MAX_GROUPS * MAX_TOPK;
    core.topk_part_ids_buf = core.device.buffer(part_entries * 4, M.ResourceOptions.shared) catch |err| {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    };
    core.topk_part_scores_buf = core.device.buffer(part_entries * 4, M.ResourceOptions.shared) catch |err| {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    };
    core.lse_part_buf = core.device.buffer(rows_cap * MAX_GROUPS * 4, M.ResourceOptions.shared) catch |err| {
        closeLoaded(core);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    };
    const slots = core.max_slots;
    core.active = gpa.alloc(bool, slots) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM slot table");
    @memset(core.active, false);
    core.slot_ptrs = gpa.alloc(?*E.Slot, slots) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM slot table");
    @memset(core.slot_ptrs, null);
    core.drafter_open = gpa.alloc(bool, slots) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM slot table");
    @memset(core.drafter_open, false);
    core.slot_absorb_prompt = gpa.alloc(bool, slots) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM slot table");
    @memset(core.slot_absorb_prompt, false);
    core.slot_images = gpa.alloc(std.ArrayList(ImageInfo), slots) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM slot table");
    for (core.slot_images) |*list| list.* = .empty;
    core.snapshots = gpa.alloc(?Snap, slots) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM slot table");
    @memset(core.snapshots, null);
    core.streams = gpa.alloc(*Stream, slots) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM slot table");
    for (core.streams, 0..) |*sp, i| {
        const s = gpa.create(Stream) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM stream");
        s.* = Stream.init(gpa, .{ .id = "slot", .prompt = &.{}, .max_new = 1 << 20, .drafts = true }) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM stream");
        _ = i;
        sp.* = s;
    }
    // Vision tower (optional: checkpoints without a tower stay text-only).
    const vo: Api.VisionOpen = .{ .image_tokens = 4096, .max_images = 4, .image_share = .request };
    core.vision = Vision.open(gpa, io, core, dir, vo, e.c.hidden) catch |err| blk: {
        if (err == error.NoVisionTower or err == error.NoConfig) break :blk null;
        closeLoaded(core);
        var buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "Qwen4 vision tower load failed: {s}", .{@errorName(err)}) catch "Qwen4 vision tower load failed";
        return failCore(core, abi.SF_ERR_WEIGHTS, msg);
    };
    core.loaded = true;
    return abi.SF_OK;
}

fn coreDescribe(core_ptr: ?*const abi.SfCore, out_desc: ?*abi.SfModelDesc) callconv(.c) abi.SfStatus {
    const core = asConstCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const desc = out_desc orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkHeader(desc.struct_size, desc.abi_version, @sizeOf(abi.SfModelDesc));
    if (st != abi.SF_OK) return st;
    const e = core.e orelse return failCore(@constCast(core), abi.SF_ERR_INVALID_ARG, "core_describe before core_load_weights");
    desc.* = std.mem.zeroes(abi.SfModelDesc);
    desc.struct_size = @sizeOf(abi.SfModelDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.execution_kind = if (core.vision != null) abi.SF_EXEC_MULTIMODAL_LM else abi.SF_EXEC_CAUSAL_LM;
    desc.weight_format = abi.SF_FMT_EXL3;
    desc.physical_layers = @intCast(e.c.layers);
    desc.execution_steps = @intCast(e.c.layers);
    desc.vocab_size = @intCast(e.c.vocab);
    desc.max_seq_len = core.max_seq_len;
    desc.kv_page_tokens = KV_PAGE_TOKENS;
    desc.max_batch_slots = core.max_slots;
    desc.max_draft_width = MAX_DRAFT_WIDTH;
    desc.vision_placement = if (core.vision != null) abi.SF_VISION_REPLICATED else abi.SF_VISION_NONE;
    desc.state_flags = abi.SF_STATE_PAGED_KV | abi.SF_STATE_RECURRENT_SSM | abi.SF_STATE_RECURRENT_REPLAY |
        abi.SF_STATE_CONV_RING | abi.SF_STATE_AUX_EMBED_CONV;
    var caps: u64 = abi.SF_CORE_CAP_SLOT_COW | abi.SF_CORE_CAP_EXT_DRAFTER | abi.SF_CORE_CAP_LOGITS_TOPK |
        abi.SF_CORE_CAP_BATCHED_PREFILL | abi.SF_CORE_CAP_DETERMINISTIC;
    if (core.vision != null) caps |= abi.SF_CORE_CAP_VISION_ENCODE;
    desc.core_cap_flags = caps;
    desc.weights_bytes = e.plan.weights;
    desc.kv_pool_bytes = e.plan.state * core.max_slots;
    desc.recurrent_pool_bytes = 0;
    desc.scratch_arena_bytes = e.plan.scratch;
    writeCStr(&desc.model_id, "qwen4-35b-a3b-metal");
    return abi.SF_OK;
}

fn coreCapabilitiesJson(core_ptr: ?*const abi.SfCore, buf: ?[*]u8, buf_cap: usize, out_len: ?*usize) callconv(.c) abi.SfStatus {
    _ = asConstCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const len_out = out_len orelse return abi.SF_ERR_INVALID_ARG;
    len_out.* = CAPABILITIES_JSON.len;
    const dst = buf orelse return abi.SF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < CAPABILITIES_JSON.len + 1) return abi.SF_ERR_BUFFER_TOO_SMALL;
    @memcpy(dst[0..CAPABILITIES_JSON.len], CAPABILITIES_JSON);
    dst[CAPABILITIES_JSON.len] = 0;
    return abi.SF_OK;
}

fn coreDestroy(core_ptr: ?*abi.SfCore) callconv(.c) void {
    const core = asCore(core_ptr) orelse return;
    closeLoaded(core);
    core.commands.deinit() catch {};
    core.queue.deinit();
    core.device.deinit();
    const gpa = core.gpa;
    gpa.destroy(core);
}

fn coreLastError(core_ptr: ?*const abi.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstCore(core_ptr)) |core| return @ptrCast(&core.last_error);
    return @ptrCast(&g_thread_err);
}

fn slotAlloc(core_ptr: ?*abi.SfCore, out_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return abi.SF_ERR_INVALID_ARG;
    const e = core.e orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "slot_alloc before core_load_weights");
    var i: u32 = 0;
    while (i < core.max_slots) : (i += 1) {
        if (!core.active[i]) {
            const slot = e.lease() catch |err| {
                var buf: [128]u8 = undefined;
                return failCore(core, abi.SF_ERR_BACKEND, std.fmt.bufPrint(&buf, "slot lease failed: {s}", .{@errorName(err)}) catch "slot lease failed");
            };
            core.slot_ptrs[i] = slot;
            core.active[i] = true;
            core.drafter_open[i] = false;
            core.slot_absorb_prompt[i] = false;
            core.slot_images[i].clearRetainingCapacity();
            out.* = i;
            return abi.SF_OK;
        }
    }
    return failCore(core, abi.SF_ERR_NO_FREE_SLOTS, "no free slots");
}

fn slotFree(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= core.max_slots or !core.active[slot_id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const e = core.e orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "slot_free before load");
    if (core.drafter) |d| {
        if (core.drafter_open[slot_id]) {
            d.drafter().release(core.streams[slot_id]);
            core.drafter_open[slot_id] = false;
        }
    }
    if (core.snapshots[slot_id]) |*snap| {
        snap.close() catch {};
        core.snapshots[slot_id] = null;
    }
    for (core.slot_images[slot_id].items) |img| core.gpa.free(img.host_rows);
    core.slot_images[slot_id].clearRetainingCapacity();
    if (core.slot_ptrs[slot_id]) |slot| e.release(slot) catch {};
    core.slot_ptrs[slot_id] = null;
    core.active[slot_id] = false;
    core.slot_absorb_prompt[slot_id] = false;
    return abi.SF_OK;
}

fn slotReset(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= core.max_slots or !core.active[slot_id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const slot = core.slot_ptrs[slot_id] orelse return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot inactive");
    slot.state.reset() catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
    if (core.drafter) |d| {
        if (core.drafter_open[slot_id]) {
            d.drafter().release(core.streams[slot_id]);
            core.drafter_open[slot_id] = false;
        }
    }
    if (core.snapshots[slot_id]) |*snap| {
        snap.close() catch {};
        core.snapshots[slot_id] = null;
    }
    for (core.slot_images[slot_id].items) |img| core.gpa.free(img.host_rows);
    core.slot_images[slot_id].clearRetainingCapacity();
    core.slot_absorb_prompt[slot_id] = false;
    return abi.SF_OK;
}

fn slotCloneCow(core_ptr: ?*abi.SfCore, src_slot_id: u32, prefix_tokens: u32, out_dst_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    core.gpu_drained = false;
    const out = out_dst_slot_id orelse return abi.SF_ERR_INVALID_ARG;
    if (src_slot_id >= core.max_slots or !core.active[src_slot_id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "source slot inactive");
    const src_slot = core.slot_ptrs[src_slot_id] orelse return failCore(core, abi.SF_ERR_INVALID_SLOT, "source slot inactive");
    const src = &src_slot.state;
    var expanded_prefix: usize = prefix_tokens;
    for (core.slot_images[src_slot_id].items) |img| {
        if (img.orig_at < prefix_tokens and img.tokens > 0) expanded_prefix += img.tokens - 1;
    }
    if (expanded_prefix > src.pos) return failCore(core, abi.SF_ERR_INVALID_ARG, "prefix_tokens exceeds source sequence length");
    if (expanded_prefix < src.pos) return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, "hybrid SSM prefix truncation requires intermediate recurrent checkpoints");
    if (src.phase != .ready or src.gdnDeferred()) return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, "source slot state is not replayable");
    const e = core.e orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "slot_clone_cow before load");
    var dst_id: u32 = core.max_slots;
    var i: u32 = 0;
    while (i < core.max_slots) : (i += 1) {
        if (!core.active[i]) {
            dst_id = i;
            break;
        }
    }
    if (dst_id == core.max_slots) return failCore(core, abi.SF_ERR_NO_FREE_SLOTS, "no free slots for clone");
    const dst_slot = e.lease() catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
    var clone_ok = false;
    defer {
        if (!clone_ok) {
            for (core.slot_images[dst_id].items) |img| core.gpa.free(img.host_rows);
            core.slot_images[dst_id].clearRetainingCapacity();
            e.release(dst_slot) catch {};
        }
    }
    const dst = &dst_slot.state;
    // Direct state copy: only the used KV prefix per layer + current recurrent/conv/ple frame + tokens.
    const kv_bytes = expanded_prefix * src.c.kv_heads * src.c.head_dim * 2;
    const idx_bytes = expanded_prefix * src.c.index_dim * 2;
    const pool_bytes = (expanded_prefix / src.layout.ratio) * src.c.index_dim * 2;
    for (src.layout.layers[0..src.layout.count]) |layer| {
        if (layer.key.bytes == 0) continue;
        if (kv_bytes > 0) {
            dst.backend.copy(dst.buffer, layer.key.offset, src.buffer, layer.key.offset, kv_bytes) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
            dst.backend.copy(dst.buffer, layer.value.offset, src.buffer, layer.value.offset, kv_bytes) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        }
        if (idx_bytes > 0) dst.backend.copy(dst.buffer, layer.index.offset, src.buffer, layer.index.offset, idx_bytes) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        if (pool_bytes > 0) dst.backend.copy(dst.buffer, layer.pooled.offset, src.buffer, layer.pooled.offset, pool_bytes) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
    }
    dst.backend.copy(dst.buffer, dst.layout.kv_bytes, src.buffer, src.baseOffset(), src.layout.state_bytes) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
    @memcpy(dst.tokens[0..expanded_prefix], src.tokens[0..expanded_prefix]);
    dst.pos = expanded_prefix;
    dst.high = expanded_prefix;
    dst.base_pos = expanded_prefix;
    dst.rows = 0;
    dst.phase = .ready;
    dst.base_valid = false;
    dst.base_frame = 0;
    dst.gdn_cur = src.gdn_cur;
    dst.gdn_rec = src.gdn_rec;
    dst.gdn_pending = src.gdn_pending;
    dst.gdn_keep_path = src.gdn_keep_path;
    dst.gdn_keep_nonprefix = src.gdn_keep_nonprefix;
    dst.conv_frame = src.conv_frame;
    dst.conv_base = src.conv_base;
    dst.gdn_replayed = src.gdn_replayed;
    dst.is_tree = false;
    dst.rope = src.rope;
    dst.recorded = @splat(false);
    core.slot_images[dst_id].clearRetainingCapacity();
    for (core.slot_images[src_slot_id].items) |img| {
        const copy = core.gpa.dupe(u16, img.host_rows) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM image rows");
        core.slot_images[dst_id].append(core.gpa, .{ .orig_at = img.orig_at, .at = img.at, .rows = img.rows, .cols = img.cols, .tokens = img.tokens, .host_rows = copy }) catch {
            core.gpa.free(copy);
            return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM image list");
        };
    }
    core.slot_ptrs[dst_id] = dst_slot;
    core.active[dst_id] = true;
    core.drafter_open[dst_id] = false;
    core.slot_absorb_prompt[dst_id] = false;
    out.* = dst_id;
    clone_ok = true;
    return abi.SF_OK;
}

fn slotSnapshot(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    core.gpu_drained = false;
    if (slot_id >= core.max_slots or !core.active[slot_id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const slot = core.slot_ptrs[slot_id] orelse return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot inactive");
    if (core.snapshots[slot_id]) |*old| {
        old.close() catch {};
        core.snapshots[slot_id] = null;
    }
    var key: [32]u8 = @splat(0);
    key[0] = 0x51;
    var snap = Snap.open(core.gpa, &slot.state, key, std.math.maxInt(u64)) catch |err| {
        return failCore(core, if (err == error.Qwen4SnapshotPhase) abi.SF_ERR_STATE_NOT_REPLAYABLE else abi.SF_ERR_BACKEND, @errorName(err));
    };
    snap.capture(&slot.state, key) catch |err| {
        snap.close() catch {};
        return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, @errorName(err));
    };
    core.snapshots[slot_id] = snap;
    return abi.SF_OK;
}

fn slotCommitBatch(core_ptr: ?*abi.SfCore, slot_ids: ?[*]const u32, accepted_tokens: ?[*]const u32, num_slots: u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (num_slots == 0) return abi.SF_OK;
    const ids = slot_ids orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "slot_ids NULL");
    const acc = accepted_tokens orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "accepted_tokens NULL");
    const e = core.e orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "slot_commit_batch before load");
    // Preflight all entries before mutating any slot.
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        if (id >= core.max_slots or !core.active[id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        var j: u32 = 0;
        while (j < i) : (j += 1) if (ids[j] == id) return failCore(core, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
        const slot = core.slot_ptrs[id] orelse return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot inactive");
        if (slot.state.phase != .verified or slot.state.rows == 0) return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending verify");
        if (acc[i] > slot.state.rows) return failCore(core, abi.SF_ERR_INVALID_ARG, "accepted_tokens exceeds verified count");
        if (slot.state.base_pos + acc[i] > core.max_seq_len) return failCore(core, abi.SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
    }
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const slot = core.slot_ptrs[id].?;
        e.keep(slot, acc[i]) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        core.slot_absorb_prompt[id] = false;
    }
    if (!core.gpu_drained) {
        e.backend.drain() catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        core.gpu_drained = true;
    }
    return abi.SF_OK;
}

fn slotRollback(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= core.max_slots or !core.active[slot_id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    const slot = core.slot_ptrs[slot_id] orelse return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot inactive");
    // VERIFY_REPLAY auto-snapshots: roll back the pending verified window to its base.
    if (slot.state.phase == .verified and slot.state.base_valid) {
        slot.state.abort() catch |err| return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, @errorName(err));
        core.slot_absorb_prompt[slot_id] = false;
        return abi.SF_OK;
    }
    const snap = if (core.snapshots[slot_id]) |*s| s else return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, "no snapshot for slot");
    var key: [32]u8 = @splat(0);
    key[0] = 0x51;
    snap.restore(&slot.state, key) catch |err| return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, @errorName(err));
    return abi.SF_OK;
}

fn slotSpill(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    _ = slot_id;
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(core, abi.SF_ERR_UNSUPPORTED, "slot_spill is not enabled");
}

fn slotRestore(core_ptr: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    _ = slot_id;
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(core, abi.SF_ERR_UNSUPPORTED, "slot_restore is not enabled");
}

fn slotStats(core_ptr: ?*const abi.SfCore, out_stats: ?*abi.SfSlotStats) callconv(.c) abi.SfStatus {
    const core = asConstCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const stats = out_stats orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkHeader(stats.struct_size, stats.abi_version, @sizeOf(abi.SfSlotStats));
    if (st != abi.SF_OK) return st;
    var active: u32 = 0;
    var pages_used: u32 = 0;
    var i: u32 = 0;
    while (i < core.max_slots) : (i += 1) {
        if (core.active[i]) {
            active += 1;
            if (core.slot_ptrs[i]) |slot| pages_used +|= @intCast((slot.state.pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
        }
    }
    stats.* = std.mem.zeroes(abi.SfSlotStats);
    stats.struct_size = @sizeOf(abi.SfSlotStats);
    stats.abi_version = abi.SF_ABI_VERSION;
    stats.active_slots = active;
    stats.free_slots = core.max_slots -| active;
    stats.kv_pages_used = pages_used;
    stats.kv_pages_total = core.max_slots * ((core.max_seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
    stats.spilled_slots = 0;
    return abi.SF_OK;
}

// ---------------------------------------------------------------------------
// Step execution
// ---------------------------------------------------------------------------
const PrefillAfter = struct {
    pub const prompt = true;
    last_only: bool = true,
    decode_order: bool = false,
    skip_readout: bool = false,
    skip_last: bool = true,
    argmax: ?ArgmaxOut = null,
    core: *Core,
    row_offset: usize = 0,
    top_k: u32 = 0,
    return_topk: bool = false,
    pub fn encode(self: @This(), gpu: *G, logits: E.Tensor, _: []const E.Segment) !void {
        try encodeLogits(self.core, gpu, logits, self.row_offset, self.top_k, self.return_topk, self.argmax != null);
    }
};

const StepAfter = struct {
    skip_last: bool = true,
    argmax: ?ArgmaxOut = null,
    core: *Core,
    row_offset: usize = 0,
    top_k: u32 = 0,
    return_topk: bool = false,
    pub fn encode(self: @This(), gpu: *G, logits: E.Tensor, _: []const E.Segment) !void {
        try encodeLogits(self.core, gpu, logits, self.row_offset, self.top_k, self.return_topk, self.argmax != null);
    }
};

fn encodeLogits(core: *Core, gpu: *G, logits: E.Tensor, row_offset: usize, top_k: u32, return_topk: bool, argmax_only: bool) !void {
    _ = argmax_only;
    if (logits.kind != .f32) return error.Qwen4LogitKind;
    const rows = logits.rows;
    if (rows == 0) return;
    const vocab = logits.width;
    const enc = try gpu.encoder();
    const groups_usize: usize = @max(1, @min(@as(usize, MAX_GROUPS), 64 / @max(1, rows)));
    const groups: u32 = @intCast(groups_usize);
    const params: TopkParams = .{ .rows = @intCast(rows), .vocab = @intCast(vocab), .k = if (return_topk) top_k else 1, .stride = @intCast(vocab), .groups = groups };
    const k = core.kernels orelse return error.Qwen4KernelsMissing;
    if (return_topk) {
        const ids = core.topk_ids_buf orelse return error.Qwen4KernelsMissing;
        const scores = core.topk_scores_buf orelse return error.Qwen4KernelsMissing;
        const lse = core.lse_buf orelse return error.Qwen4KernelsMissing;
        const part_ids = core.topk_part_ids_buf orelse return error.Qwen4KernelsMissing;
        const part_scores = core.topk_part_scores_buf orelse return error.Qwen4KernelsMissing;
        const lse_part = core.lse_part_buf orelse return error.Qwen4KernelsMissing;
        enc.setPipeline(k.topk);
        enc.setBuffer(logits.buffer, logits.offset, 0);
        enc.setBuffer(part_ids, 0, 1);
        enc.setBuffer(part_scores, 0, 2);
        enc.setBuffer(lse_part, 0, 3);
        enc.setValue(params, 4);
        enc.dispatchThreads(M.Size.of(32, rows, groups_usize), M.Size.of(32, 1, 1));
        enc.barrier();
        const merge_params: TopkParams = .{ .rows = @intCast(rows), .vocab = groups * top_k, .k = top_k, .stride = groups * top_k, .groups = groups };
        enc.setPipeline(k.topk_merge);
        enc.setBuffer(part_ids, 0, 0);
        enc.setBuffer(part_scores, 0, 1);
        enc.setBuffer(ids, row_offset * @as(usize, top_k) * 4, 2);
        enc.setBuffer(scores, row_offset * @as(usize, top_k) * 4, 3);
        enc.setBuffer(lse_part, 0, 4);
        enc.setBuffer(lse, row_offset * 4, 5);
        enc.setValue(merge_params, 6);
        enc.dispatchThreads(M.Size.of(32, rows, 1), M.Size.of(32, 1, 1));
        enc.barrier();
    } else {
        const out = core.argmax_buf orelse return error.Qwen4KernelsMissing;
        enc.setPipeline(k.argmax);
        enc.setBuffer(logits.buffer, logits.offset, 0);
        enc.setBuffer(out, row_offset * 4, 1);
        enc.setValue(params, 2);
        enc.dispatchThreads(M.Size.of(256, rows, 1), M.Size.of(256, 1, 1));
        enc.barrier();
    }
}

fn readArgmax(core: *Core, rows: usize, out: []u32) !void {
    const buf = core.argmax_buf orelse return error.Qwen4KernelsMissing;
    try core.storage.drain();
    const src = buf.slice(u32, rows);
    @memcpy(out[0..rows], src[0..rows]);
}

fn readTopk(core: *Core, rows: usize, k: u32, out_ids: [*]u32, out_logits: [*]f32, out_lse: [*]f32) !void {
    const ids_buf = core.topk_ids_buf orelse return error.Qwen4KernelsMissing;
    const scores_buf = core.topk_scores_buf orelse return error.Qwen4KernelsMissing;
    const lse_buf = core.lse_buf orelse return error.Qwen4KernelsMissing;
    try core.storage.drain();
    const n = rows * @as(usize, k);
    const ids = ids_buf.slice(u32, n);
    const scores = scores_buf.slice(f32, n);
    const lse = lse_buf.slice(f32, rows);
    @memcpy(out_ids[0..n], ids[0..n]);
    @memcpy(out_logits[0..n], scores[0..n]);
    @memcpy(out_lse[0..rows], lse[0..rows]);
}

fn step(core_ptr: ?*abi.SfCore, in_ptr: ?*const abi.SfStepInput, out_ptr: ?*abi.SfStepOutput, opt_tel: ?*abi.SfStepTelemetry) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const inp = in_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "step received NULL input");
    const out = out_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "step received NULL output");
    if (inp.struct_size < @sizeOf(abi.SfStepInput) or out.struct_size < @sizeOf(abi.SfStepOutput))
        return failCore(core, abi.SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR)
        return failCore(core, abi.SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    if (opt_tel) |tel| {
        if (tel.struct_size < @sizeOf(abi.SfStepTelemetry)) return failCore(core, abi.SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        if ((tel.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(core, abi.SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
    }
    const allowed = abi.SF_STEP_FLAG_DETERMINISTIC | abi.SF_STEP_FLAG_RETURN_TOPK | abi.SF_STEP_FLAG_CAPTURE_PHASE |
        abi.SF_STEP_FLAG_ALL_ROW_LOGITS | abi.SF_STEP_FLAG_PREFILL_NO_LOGITS;
    if ((inp.flags & ~allowed) != 0) return failCore(core, abi.SF_ERR_UNSUPPORTED, "unsupported SF_STEP_FLAG_* bit");
    if (inp.mode != abi.SF_STEP_PREFILL and inp.mode != abi.SF_STEP_DECODE and inp.mode != abi.SF_STEP_VERIFY_REPLAY)
        return failCore(core, abi.SF_ERR_UNSUPPORTED, "unsupported SfStepMode");
    if (inp.mode != abi.SF_STEP_PREFILL and (inp.flags & (abi.SF_STEP_FLAG_ALL_ROW_LOGITS | abi.SF_STEP_FLAG_PREFILL_NO_LOGITS)) != 0)
        return failCore(core, abi.SF_ERR_UNSUPPORTED, "PREFILL-only flag on non-PREFILL step");
    if ((inp.flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0 and (inp.mode != abi.SF_STEP_PREFILL or (inp.flags & abi.SF_STEP_FLAG_RETURN_TOPK) == 0))
        return failCore(core, abi.SF_ERR_UNSUPPORTED, "ALL_ROW_LOGITS requires PREFILL|RETURN_TOPK");
    if (inp.num_slots == 0 or inp.total_tokens == 0 or inp.slot_ids == null or inp.pos_offsets == null or
        inp.row_counts == null or inp.token_ids == null)
        return failCore(core, abi.SF_ERR_INVALID_ARG, "invalid step batch arguments");
    const e = core.e orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "step before core_load_weights");
    const slot_ids = inp.slot_ids;
    const pos_offsets = inp.pos_offsets;
    const row_counts = inp.row_counts;
    const token_ids = inp.token_ids;
    const num_slots: usize = inp.num_slots;
    const total_tokens: usize = inp.total_tokens;
    const return_topk = (inp.flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const all_rows = (inp.flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
    const no_logits = (inp.flags & abi.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
    const top_k: u32 = if (return_topk) inp.top_k else 0;
    if (return_topk) {
        if (top_k == 0 or top_k > MAX_TOPK) return failCore(core, abi.SF_ERR_INVALID_ARG, "top_k must be 1..64");
        if (out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null)
            return failCore(core, abi.SF_ERR_INVALID_ARG, "RETURN_TOPK requires top-k output buffers");
    }
    // Preflight slots, positions, row counts, capacities.
    var sum: usize = 0;
    var i: usize = 0;
    while (i < num_slots) : (i += 1) {
        const id = slot_ids[i];
        if (id >= core.max_slots or !core.active[id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        const slot = core.slot_ptrs[id] orelse return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot inactive");
        const rc = row_counts[i];
        const pos = pos_offsets[i];
        if (rc == 0) return failCore(core, abi.SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        if (inp.mode == abi.SF_STEP_DECODE and rc != 1) return failCore(core, abi.SF_ERR_INVALID_ARG, "DECODE requires row_counts[i] == 1");
        if (pos > core.max_seq_len or rc > core.max_seq_len - pos) return failCore(core, abi.SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        if (slot.state.pos != pos and core.slot_images[id].items.len == 0)
            return failCore(core, abi.SF_ERR_INVALID_ARG, "pos_offset does not match slot position");
        if (slot.state.phase != .ready) return failCore(core, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot state is not ready");
        var j: usize = 0;
        while (j < i) : (j += 1) if (slot_ids[j] == id) return failCore(core, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in step");
        sum += rc;
    }
    if (sum != total_tokens) return failCore(core, abi.SF_ERR_INVALID_ARG, "sum(row_counts) != total_tokens");
    if (inp.mode == abi.SF_STEP_DECODE and total_tokens != num_slots) return failCore(core, abi.SF_ERR_INVALID_ARG, "DECODE requires total_tokens == num_slots");
    const rows_cap: usize = @max(e.plan.verify, core.max_slots);
    if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
        if (total_tokens > rows_cap) return failCore(core, abi.SF_ERR_BUFFER_TOO_SMALL, "verify rows exceed core buffer");
        if (total_tokens > ARGMAX_SCRATCH_ROWS) return failCore(core, abi.SF_ERR_BUFFER_TOO_SMALL, "verify rows exceed argmax scratch");
    }
    const required_out: usize = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) total_tokens else if (no_logits) 0 else num_slots;
    if (required_out > 0 and (out.out_tokens == null or out.out_tokens_cap < required_out))
        return failCore(core, abi.SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    if (return_topk) {
        const rows_needed: usize = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY or all_rows) total_tokens else num_slots;
        if (out.out_topk_rows_cap < rows_needed) return failCore(core, abi.SF_ERR_BUFFER_TOO_SMALL, "out_topk_rows_cap too small");
        if (rows_needed > rows_cap) return failCore(core, abi.SF_ERR_BUFFER_TOO_SMALL, "top-k rows exceed core buffer");
    }
    const t0 = nowNs();
    core.gpu_drained = false;
    var problem: F.Problem = .{};
    const out_tokens = out.out_tokens;
    if (inp.mode == abi.SF_STEP_PREFILL) {
        var cursor: usize = 0;
        var row_base: usize = 0;
        var si: usize = 0;
        while (si < num_slots) : (si += 1) {
            const id = slot_ids[si];
            const slot = core.slot_ptrs[id].?;
            const rc: usize = row_counts[si];
            const pos: usize = pos_offsets[si];
            const toks = token_ids[cursor..][0..rc];
            cursor += rc;
            // Vision spans for this slot (if any) and M-RoPE layout.
            const expanded_start: usize = slot.state.pos;
            var images: ?F.image_rows.Rows = null;
            var expanded: ?[]u32 = null;
            var chunk_rows: ?[]u16 = null;
            var spans_list: ?[]F.image_rows.Span = null;
            defer {
                if (expanded) |exp| core.gpa.free(exp);
                if (chunk_rows) |cr| core.gpa.free(cr);
                if (spans_list) |sl| core.gpa.free(sl);
            }
            var forward_len: usize = rc;
            if (inp.vision_span_counts != null) {
                const vcounts = inp.vision_span_counts;
                const vc = vcounts[si];
                if (vc > 0) {
                    if (inp.vision_spans == null) return failCore(core, abi.SF_ERR_INVALID_ARG, "vision_span_counts without vision_spans");
                    const spans_ptr = inp.vision_spans;
                    var offset: usize = 0;
                    var k: usize = 0;
                    while (k < si) : (k += 1) offset += vcounts[k];
                    var expanded_ats: [64]u32 = undefined;
                    if (vc > expanded_ats.len) return failCore(core, abi.SF_ERR_INVALID_ARG, "too many vision spans for slot");
                    var extra: usize = 0;
                    var j: usize = 0;
                    while (j < vc) : (j += 1) {
                        const raw = spans_ptr[offset + j] orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "NULL vision span");
                        const sp: *Span = @ptrCast(@alignCast(raw));
                        if (sp.tokens == 0) return failCore(core, abi.SF_ERR_INVALID_ARG, "vision span tokens must be > 0");
                        if (sp.insert_pos >= pos and sp.insert_pos < pos + rc) extra += sp.tokens - 1;
                    }
                    if (extra > 0) {
                        forward_len = rc + extra;
                        expanded = core.gpa.alloc(u32, forward_len) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM expanded prompt");
                        var src_i: usize = 0;
                        var dst_i: usize = 0;
                        while (src_i < rc) : (src_i += 1) {
                            const global_pos = pos + src_i;
                            expanded.?[dst_i] = toks[src_i];
                            var j2: usize = 0;
                            while (j2 < vc) : (j2 += 1) {
                                const raw2 = spans_ptr[offset + j2].?;
                                const sp2: *Span = @ptrCast(@alignCast(raw2));
                                if (sp2.insert_pos == global_pos) {
                                    expanded_ats[j2] = @intCast(dst_i);
                                    var k2: usize = 1;
                                    while (k2 < sp2.tokens) : (k2 += 1) {
                                        dst_i += 1;
                                        if (dst_i < forward_len) expanded.?[dst_i] = if (core.vision) |v| v.c.image_token else 0;
                                    }
                                }
                            }
                            dst_i += 1;
                        }
                    }
                    var total_img_tokens: usize = 0;
                    j = 0;
                    while (j < vc) : (j += 1) {
                        const raw = spans_ptr[offset + j].?;
                        const sp: *Span = @ptrCast(@alignCast(raw));
                        const expanded_at: u32 = if (sp.insert_pos >= pos and sp.insert_pos < pos + rc)
                            @intCast(expanded_start + expanded_ats[j])
                        else if (sp.insert_pos >= pos)
                            @intCast(expanded_start + (sp.insert_pos - pos))
                        else
                            return failCore(core, abi.SF_ERR_INVALID_ARG, "vision span insert_pos precedes prefill chunk");
                        var known = false;
                        for (core.slot_images[id].items) |img| {
                            if (img.at == expanded_at and img.tokens == sp.tokens) {
                                known = true;
                                break;
                            }
                        }
                        if (!known) {
                            const merge = if (core.vision) |v| v.c.merge else 1;
                            const rows = sp.gh / merge;
                            const cols = sp.gw / merge;
                            const copy = core.gpa.dupe(u16, sp.rows) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM image rows");
                            core.slot_images[id].append(core.gpa, .{ .orig_at = sp.insert_pos, .at = expanded_at, .rows = rows, .cols = cols, .tokens = sp.tokens, .host_rows = copy }) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM image list");
                        }
                        total_img_tokens += sp.tokens;
                    }
                    chunk_rows = core.gpa.alloc(u16, total_img_tokens * e.c.hidden) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM image rows");
                    spans_list = core.gpa.alloc(F.image_rows.Span, vc) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM image spans");
                    var row_at: u32 = 0;
                    var used: usize = 0;
                    var span_count: usize = 0;
                    j = 0;
                    while (j < vc) : (j += 1) {
                        const raw = spans_ptr[offset + j].?;
                        const sp: *Span = @ptrCast(@alignCast(raw));
                        if (sp.insert_pos >= pos and sp.insert_pos < pos + rc) {
                            const expanded_at: u32 = @intCast(expanded_start + expanded_ats[j]);
                            const n = @as(usize, sp.tokens);
                            @memcpy(chunk_rows.?[used..][0 .. n * e.c.hidden], sp.rows[0 .. n * e.c.hidden]);
                            spans_list.?[span_count] = .{ .at = expanded_at, .n = sp.tokens, .row = row_at };
                            row_at += sp.tokens;
                            used += n * e.c.hidden;
                            span_count += 1;
                        }
                    }
                    if (used > 0) {
                        images = .{ .rows = chunk_rows.?[0..used], .spans = spans_list.?[0..span_count] };
                    }
                }
            }
            // Compute M-RoPE layout from the slot's known images.
            if (core.slot_images[id].items.len > 0) {
                var rope: F.rope.Rope = .{};
                var shift: i32 = 0;
                var count: u32 = 0;
                for (core.slot_images[id].items) |img| {
                    if (count >= F.rope.max_images) break;
                    const base: i32 = @as(i32, @intCast(img.at)) + shift;
                    rope.spans[count] = .{ .at = img.at, .rows = img.rows, .cols = img.cols, .base = base };
                    count += 1;
                    shift = base + @as(i32, @intCast(@max(img.rows, img.cols))) - @as(i32, @intCast(img.at + img.rows * img.cols));
                }
                rope.count = count;
                rope.shift = shift;
                slot.state.rope = rope;
            } else {
                slot.state.rope = .{};
            }
            const has_images = images != null;
            const forward_tokens = if (expanded) |exp| exp else toks;
            if (no_logits) {
                const after = E.LastRows{ .decode_order = has_images, .skip_readout = true };
                e.forward(&.{.{ .state = &slot.state, .tokens = forward_tokens, .images = if (images) |*r| r else null }}, after, &problem) catch |err| {
                    return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                };
                e.keep(slot, forward_len) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                core.slot_absorb_prompt[id] = true;
            } else if (all_rows) {
                // Emit top-K/LSE for every row in pieces of at most plan.verify rows.
                const piece_max: usize = @max(1, @min(e.plan.verify, rows_cap));
                var piece_off: usize = 0;
                while (piece_off < forward_len) {
                    const take = @min(piece_max, forward_len - piece_off);
                    const piece = forward_tokens[piece_off..][0..take];
                    const after = PrefillAfter{ .last_only = false, .decode_order = has_images, .skip_readout = false, .skip_last = true, .argmax = null, .core = core, .row_offset = row_base, .top_k = top_k, .return_topk = return_topk };
                    e.forward(&.{.{ .state = &slot.state, .tokens = piece, .images = if (images) |*r| r else null }}, after, &problem) catch |err| {
                        return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                    };
                    e.keep(slot, take) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                    piece_off += take;
                    row_base += take;
                }
                core.slot_absorb_prompt[id] = true;
            } else {
                const after = PrefillAfter{ .last_only = true, .decode_order = has_images, .skip_readout = false, .skip_last = true, .argmax = null, .core = core, .row_offset = si, .top_k = top_k, .return_topk = return_topk };
                e.forward(&.{.{ .state = &slot.state, .tokens = forward_tokens, .images = if (images) |*r| r else null }}, after, &problem) catch |err| {
                    return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                };
                e.keep(slot, forward_len) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                core.slot_absorb_prompt[id] = true;
            }
        }
        // Read back outputs.
        if (!no_logits) {
            if (return_topk) {
                const rows_needed: usize = if (all_rows) total_tokens else num_slots;
                readTopk(core, rows_needed, top_k, out.out_top_ids, out.out_top_logits, out.out_row_lse) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                core.gpu_drained = true;
                if (all_rows) {
                    var row: usize = 0;
                    var si3: usize = 0;
                    while (si3 < num_slots) : (si3 += 1) {
                        row += row_counts[si3];
                        out_tokens[si3] = out.out_top_ids[(row - 1) * top_k];
                    }
                } else {
                    var si3: usize = 0;
                    while (si3 < num_slots) : (si3 += 1) out_tokens[si3] = out.out_top_ids[si3 * top_k];
                }
            } else {
                var tmp: [ARGMAX_SCRATCH_ROWS]u32 = undefined;
                const rows_needed: usize = if (all_rows) total_tokens else num_slots;
                readArgmax(core, rows_needed, tmp[0..rows_needed]) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
                core.gpu_drained = true;
                if (all_rows) {
                    var row: usize = 0;
                    var si3: usize = 0;
                    while (si3 < num_slots) : (si3 += 1) {
                        row += row_counts[si3];
                        out_tokens[si3] = tmp[row - 1];
                    }
                } else {
                    var si3: usize = 0;
                    while (si3 < num_slots) : (si3 += 1) out_tokens[si3] = tmp[si3];
                }
            }
        }
    } else if (inp.mode == abi.SF_STEP_DECODE) {
        var items: [MAX_SLOTS]E.Segment = undefined;
        var toks_buf: [MAX_SLOTS]u32 = undefined;
        var si: usize = 0;
        while (si < num_slots) : (si += 1) {
            const id = slot_ids[si];
            const slot = core.slot_ptrs[id].?;
            toks_buf[si] = token_ids[si];
            items[si] = .{ .state = &slot.state, .tokens = toks_buf[si..][0..1] };
        }
        const use_head_screen = !return_topk and e.gpu.canHeadScreen(num_slots);
        const after = StepAfter{
            .skip_last = true,
            .argmax = if (use_head_screen) ArgmaxOut{ .buffer = core.argmax_buf.?, .offset = 0 } else null,
            .core = core,
            .row_offset = 0,
            .top_k = top_k,
            .return_topk = return_topk,
        };
        e.forward(items[0..num_slots], after, &problem) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        si = 0;
        while (si < num_slots) : (si += 1) {
            const id = slot_ids[si];
            const slot = core.slot_ptrs[id].?;
            e.keep(slot, 1) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
            core.slot_absorb_prompt[id] = false;
        }
        if (return_topk) {
            readTopk(core, num_slots, top_k, out.out_top_ids, out.out_top_logits, out.out_row_lse) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
            core.gpu_drained = true;
            si = 0;
            while (si < num_slots) : (si += 1) out_tokens[si] = out.out_top_ids[si * top_k];
        } else {
            var tmp: [MAX_SLOTS]u32 = undefined;
            readArgmax(core, num_slots, tmp[0..num_slots]) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
            core.gpu_drained = true;
            si = 0;
            while (si < num_slots) : (si += 1) out_tokens[si] = tmp[si];
        }
    } else { // VERIFY_REPLAY
        var items: [MAX_SLOTS]E.Segment = undefined;
        var cursor: usize = 0;
        var si: usize = 0;
        while (si < num_slots) : (si += 1) {
            const id = slot_ids[si];
            const slot = core.slot_ptrs[id].?;
            const rc: usize = row_counts[si];
            items[si] = .{ .state = &slot.state, .tokens = token_ids[cursor..][0..rc] };
            cursor += rc;
        }
        const after = StepAfter{
            .skip_last = true,
            .argmax = null,
            .core = core,
            .row_offset = 0,
            .top_k = top_k,
            .return_topk = return_topk,
        };
        e.forward(items[0..num_slots], after, &problem) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        if (return_topk) {
            readTopk(core, total_tokens, top_k, out.out_top_ids, out.out_top_logits, out.out_row_lse) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
            core.gpu_drained = true;
            var r: usize = 0;
            while (r < total_tokens) : (r += 1) out_tokens[r] = out.out_top_ids[r * top_k];
        } else {
            var tmp: [ARGMAX_SCRATCH_ROWS]u32 = undefined;
            readArgmax(core, total_tokens, tmp[0..total_tokens]) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
            core.gpu_drained = true;
            var r: usize = 0;
            while (r < total_tokens) : (r += 1) out_tokens[r] = tmp[r];
        }
    }
    if (opt_tel) |tel| {
        const elapsed: u64 = @intCast(@max(0, nowNs() - t0));
        tel.graphs_replayed = 1;
        tel.total_launches = 0;
        tel.kv_pages_used = 0;
        tel.core_host_ns = elapsed;
        tel.gpu_step_ns = 0;
        if ((inp.flags & abi.SF_STEP_FLAG_CAPTURE_PHASE) != 0 and tel.phases != null and tel.phases_cap > 0) {
            tel.phases[0].phase_id = 0;
            tel.phases[0].launches = 0;
            tel.phases[0].duration_ns = elapsed;
            writeCStr(&tel.phases[0].name, "metal-step");
            tel.phases_written = 1;
        } else {
            tel.phases_written = 0;
        }
    }
    return abi.SF_OK;
}

// ---------------------------------------------------------------------------
// External drafter (DFlash2)
// ---------------------------------------------------------------------------
fn ensureDrafterOpen(core: *Core, slot_id: u32) !void {
    if (core.drafter_open[slot_id]) return;
    const d = core.drafter orelse return;
    try d.drafter().open(core.streams[slot_id]);
    core.drafter_open[slot_id] = true;
}

fn draftLoad(core_ptr: ?*abi.SfCore, params: ?*const abi.SfDraftLoadParams, out_drafter: ?*?*abi.SfDrafter, out_desc: ?*abi.SfDrafterDesc) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_load received NULL params");
    const out = out_drafter orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_load received NULL out_drafter");
    const desc = out_desc orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_load received NULL out_desc");
    if (p.struct_size < @sizeOf(abi.SfDraftLoadParams)) return failCore(core, abi.SF_ERR_INVALID_ARG, "SfDraftLoadParams.struct_size too small");
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(core, abi.SF_ERR_ABI_MISMATCH, "SfDraftLoadParams ABI major mismatch");
    if (p.drafter_dir == null) return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_load received NULL drafter_dir");
    if (desc.struct_size < @sizeOf(abi.SfDrafterDesc)) return failCore(core, abi.SF_ERR_INVALID_ARG, "SfDrafterDesc.struct_size too small");
    const e = core.e orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_load before core_load_weights");
    if (core.drafter != null) {
        core.drafter.?.deinit();
        core.drafter = null;
        for (core.drafter_open) |*b| b.* = false;
    }
    const dir = std.mem.span(p.drafter_dir);
    const d = DFlash.init(core.gpa, core.io, core.device, core.queue, e, dir, 4) catch |err| {
        var buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "DFlash2 drafter load failed: {s}", .{@errorName(err)}) catch "DFlash2 drafter load failed";
        return failCore(core, abi.SF_ERR_WEIGHTS, msg);
    };
    d.can_tree = false; // SubFrame draft_propose is a chain; force chain proposals.
    const taps = d.drafter().taps();
    e.prepareTaps(taps) catch |err| {
        d.deinit();
        return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
    };
    var w: [WindowCosts.widths]lanes.config.Cost = undefined;
    WindowCosts.time(e, lanes.config.Cost, &w) catch |err| {
        d.deinit();
        return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
    };
    var w_ms: [WindowCosts.widths]f64 = undefined;
    for (&w_ms, w) |*v, cost| v.* = cost.ms;
    d.seedDepthCosts(&w_ms);
    core.drafter = d;
    desc.* = std.mem.zeroes(abi.SfDrafterDesc);
    desc.struct_size = @sizeOf(abi.SfDrafterDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.max_draft_width = MAX_DRAFT_WIDTH;
    desc.step1_width = MAX_DRAFT_WIDTH;
    desc.est_draft_us = @intFromFloat(@max(0.0, d.step_ms * 7.0 * 1000.0));
    desc.drafter_flags = abi.SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB;
    out.* = @ptrCast(d);
    return abi.SF_OK;
}

fn draftDestroy(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter) callconv(.c) void {
    const core = asCore(core_ptr) orelse return;
    const raw = drafter_ptr orelse return;
    const d: *DFlash = @ptrCast(@alignCast(raw));
    if (core.drafter == d) {
        d.deinit();
        core.drafter = null;
        for (core.drafter_open) |*b| b.* = false;
        if (core.e) |e| if (e.taps.active()) e.taps.deinit(core.gpa, &core.storage);
    }
}

fn draftResetSlot(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, slot_id: u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    _ = drafter_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_reset_slot NULL drafter");
    if (slot_id >= core.max_slots or !core.active[slot_id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    if (core.drafter) |d| {
        if (core.drafter_open[slot_id]) {
            d.drafter().release(core.streams[slot_id]);
            core.drafter_open[slot_id] = false;
        }
    }
    core.slot_absorb_prompt[slot_id] = false;
    return abi.SF_OK;
}

fn draftCloneSlot(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, src_slot_id: u32, dst_slot_id: u32, prefix_tokens: u32) callconv(.c) abi.SfStatus {
    _ = src_slot_id;
    _ = dst_slot_id;
    _ = prefix_tokens;
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    _ = drafter_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_clone_slot NULL drafter");
    return failCore(core, abi.SF_ERR_UNSUPPORTED, "draft_clone_slot is not supported");
}

fn draftAbsorb(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, slot_ids: ?[*]const u32, accepted_counts: ?[*]const u32, num_slots: u32) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    _ = drafter_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_absorb NULL drafter");
    if (num_slots == 0) return abi.SF_OK;
    if (num_slots > core.max_slots) return failCore(core, abi.SF_ERR_INVALID_ARG, "num_slots exceeds max_slots");
    const ids = slot_ids orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "slot_ids NULL");
    const acc = accepted_counts orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "accepted_counts NULL");
    const d = core.drafter orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_absorb without loaded drafter");
    const e = core.e orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_absorb before load");
    if (!e.taps.active()) return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_absorb without prepared taps");
    var i: u32 = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        if (id >= core.max_slots or !core.active[id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        var j: u32 = 0;
        while (j < i) : (j += 1) if (ids[j] == id) return failCore(core, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in draft_absorb");
        const slot = core.slot_ptrs[id] orelse return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot inactive");
        const n = acc[i];
        if (n == 0) continue;
        const idx = e.slotIndex(slot);
        if (idx >= e.taps.buffers.len) return failCore(core, abi.SF_ERR_INVALID_ARG, "tap slot index out of range");
        if (n > e.taps.counts[idx]) return failCore(core, abi.SF_ERR_INVALID_ARG, "accepted count exceeds held taps");
    }
    if (!core.gpu_drained) {
        e.backend.drain() catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        core.gpu_drained = true;
    }
    var items: [MAX_SLOTS]Absorb = undefined;
    var count: usize = 0;
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const n = acc[i];
        if (n == 0) continue;
        const slot = core.slot_ptrs[id].?;
        const idx = e.slotIndex(slot);
        ensureDrafterOpen(core, id) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        const buf = e.taps.buffers[idx];
        const feat: Features = .{
            .buffer = @intFromPtr(buf.contents()),
            .offset = 0,
            .rows = n,
            .row_bytes = @intCast(e.taps.rowBytes()),
            .space = .host,
            .dtype = .bf16,
            .ready = .none,
        };
        items[count] = .{
            .stream = core.streams[id],
            .features = feat,
            .start = e.taps.starts[idx],
            .follow = &.{},
            .rows = null,
            .prompt = core.slot_absorb_prompt[id],
            .propose = true,
            .offered = 0,
        };
        count += 1;
    }
    if (count > 0) {
        d.drafter().absorb(items[0..count]) catch |err| {
            var buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&buf, "DFlash2 absorb failed: {s}", .{@errorName(err)}) catch "DFlash2 absorb failed";
            return failCore(core, abi.SF_ERR_BACKEND, msg);
        };
    }
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        if (id < core.max_slots) core.slot_absorb_prompt[id] = false;
    }
    return abi.SF_OK;
}

fn draftProposeImpl(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, in_ptr: ?*const abi.SfDraftProposeInput, slot_sampling: ?*const abi.SfSlotSamplingParamsV1, out_ptr: ?*abi.SfDraftProposeOutput) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    _ = drafter_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_propose NULL drafter");
    const inp = in_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_propose NULL input");
    const out = out_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_propose NULL output");
    if (inp.struct_size < @sizeOf(abi.SfDraftProposeInput) or out.struct_size < @sizeOf(abi.SfDraftProposeOutput))
        return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_propose struct_size too small");
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR)
        return failCore(core, abi.SF_ERR_ABI_MISMATCH, "draft_propose ABI major mismatch");
    if (inp.num_slots == 0 or inp.slot_ids == null or inp.pos_offsets == null or inp.anchor_tokens == null or inp.target_widths == null)
        return failCore(core, abi.SF_ERR_INVALID_ARG, "invalid draft_propose arguments");
    if (inp.num_slots > core.max_slots) return failCore(core, abi.SF_ERR_INVALID_ARG, "num_slots exceeds max_slots");
    if (out.out_draft_tokens == null or out.out_widths == null) return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_propose output buffers NULL");
    const d = core.drafter orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_propose without loaded drafter");
    const ids = inp.slot_ids;
    const pos = inp.pos_offsets;
    const anchors = inp.anchor_tokens;
    const widths = inp.target_widths;
    const n: usize = inp.num_slots;
    var holds: [MAX_SLOTS]Hold = undefined;
    var hold_count: usize = 0;
    var total_cap: usize = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const id = ids[i];
        if (id >= core.max_slots or !core.active[id]) return failCore(core, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        var j: usize = 0;
        while (j < i) : (j += 1) if (ids[j] == id) return failCore(core, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in draft_propose");
    }
    i = 0;
    while (i < n) : (i += 1) {
        const id = ids[i];
        const w = @min(widths[i], MAX_DRAFT_WIDTH);
        total_cap += w;
        if (w == 0) continue;
        ensureDrafterOpen(core, id) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
        holds[hold_count] = .{
            .stream = core.streams[id],
            .pending = anchors[i],
            .position = @as(u64, pos[i]) + 1,
            .depth = w,
            .plan = null,
            .lanes = null,
            .tokens = &.{},
            .sampling = null,
        };
        if (slot_sampling) |ptr| {
            const ss: [*]const abi.SfSlotSamplingParamsV1 = @ptrCast(ptr);
            const sp = ss[i];
            if (sp.temperature > 0.0) {
                holds[hold_count].sampling = .{
                    .seed = sp.seed,
                    .temperature = @as(f64, sp.temperature),
                    .top_k = sp.top_k,
                    .top_p = @as(f64, sp.top_p),
                    .min_p = @as(f64, sp.min_p),
                };
            }
        }
        hold_count += 1;
    }
    if (out.out_tokens_cap < total_cap) return failCore(core, abi.SF_ERR_BUFFER_TOO_SMALL, "out_draft_tokens capacity too small");
    if (hold_count > 0) {
        d.drafter().hold(holds[0..hold_count]) catch |err| {
            var buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&buf, "DFlash2 hold failed: {s}", .{@errorName(err)}) catch "DFlash2 hold failed";
            return failCore(core, abi.SF_ERR_BACKEND, msg);
        };
    }
    var cursor: usize = 0;
    i = 0;
    while (i < n) : (i += 1) {
        const id = ids[i];
        const w = @min(widths[i], MAX_DRAFT_WIDTH);
        if (w == 0) {
            out.out_widths[i] = 0;
            continue;
        }
        const l = d.lanes.getPtr(core.streams[id]) orelse return failCore(core, abi.SF_ERR_BACKEND, "drafter stream not open");
        const count: u32 = @intCast(@min(@as(usize, l.count), @as(usize, w)));
        out.out_widths[i] = count;
        if (count > 0) {
            const slice = out.out_draft_tokens[cursor..][0..count];
            d.drafter().held(&.{core.streams[id]}, &.{slice}) catch |err| return failCore(core, abi.SF_ERR_BACKEND, @errorName(err));
            if (out.out_confidences != null) {
                const conf = out.out_confidences;
                var j: usize = 0;
                while (j < count) : (j += 1) conf[cursor + j] = 1.0;
            }
            cursor += count;
        }
    }
    return abi.SF_OK;
}

fn draftPropose(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, in_ptr: ?*const abi.SfDraftProposeInput, out_ptr: ?*abi.SfDraftProposeOutput) callconv(.c) abi.SfStatus {
    return draftProposeImpl(core_ptr, drafter_ptr, in_ptr, null, out_ptr);
}

fn draftProposeSampled(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, in_ptr: ?*const abi.SfDraftProposeInput, slot_sampling: ?*const abi.SfSlotSamplingParamsV1, out_ptr: ?*abi.SfDraftProposeOutput) callconv(.c) abi.SfStatus {
    return draftProposeImpl(core_ptr, drafter_ptr, in_ptr, slot_sampling, out_ptr);
}

fn draftSpill(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, slot_id: u32) callconv(.c) abi.SfStatus {
    _ = slot_id;
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    _ = drafter_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_spill NULL drafter");
    return failCore(core, abi.SF_ERR_UNSUPPORTED, "draft_spill is not enabled");
}

fn draftRestore(core_ptr: ?*abi.SfCore, drafter_ptr: ?*abi.SfDrafter, slot_id: u32) callconv(.c) abi.SfStatus {
    _ = slot_id;
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    _ = drafter_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "draft_restore NULL drafter");
    return failCore(core, abi.SF_ERR_UNSUPPORTED, "draft_restore is not enabled");
}

// ---------------------------------------------------------------------------
// Vision hooks
// ---------------------------------------------------------------------------
fn visionEncode(core_ptr: ?*abi.SfCore, in_ptr: ?*const abi.SfVisionInput, out_span: ?*?*abi.SfVisionSpan) callconv(.c) abi.SfStatus {
    const core = asCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    core.gpu_drained = false;
    const inp = in_ptr orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "vision_encode NULL input");
    const out = out_span orelse return failCore(core, abi.SF_ERR_INVALID_ARG, "vision_encode NULL out_span");
    if (inp.struct_size < @sizeOf(abi.SfVisionInput)) return failCore(core, abi.SF_ERR_INVALID_ARG, "SfVisionInput.struct_size too small");
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return failCore(core, abi.SF_ERR_ABI_MISMATCH, "SfVisionInput ABI major mismatch");
    const v = core.vision orelse return failCore(core, abi.SF_ERR_UNSUPPORTED, "vision tower is not loaded");
    if (inp.data == null or inp.data_bytes == 0) return failCore(core, abi.SF_ERR_INVALID_ARG, "vision_encode NULL data");
    if (inp.dtype != abi.SF_DTYPE_U8)
        return failCore(core, abi.SF_ERR_UNSUPPORTED, "vision_encode supports U8 encoded image bytes only");
    const src_bytes: [*]const u8 = @ptrCast(inp.data.?);
    const encoded = src_bytes[0..@intCast(inp.data_bytes)];
    const prepared = tf.qwen_vl.geometry.prepare(core.io, core.gpa, encoded, v.c, v.capacity) catch |err| {
        var buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "vision prepare failed: {s}", .{tf.qwen_vl.geometry.problem(err) orelse @errorName(err)}) catch "vision prepare failed";
        return failCore(core, abi.SF_ERR_INVALID_ARG, msg);
    };
    defer core.gpa.free(prepared.pixels);
    const hidden = v.c.out_hidden;
    const bytes = @as(usize, prepared.tokens) * hidden * 2;
    const rows_buf = core.device.buffer(bytes, M.ResourceOptions.shared) catch |err| return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, @errorName(err));
    defer rows_buf.deinit();
    v.tower.image(v.queue, prepared.pixels, prepared.gh, prepared.gw, .{ .buf = rows_buf, .off = 0 }) catch |err| {
        var buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "vision tower failed: {s}", .{@errorName(err)}) catch "vision tower failed";
        return failCore(core, abi.SF_ERR_BACKEND, msg);
    };
    const host = core.gpa.alloc(u16, @as(usize, prepared.tokens) * hidden) catch return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM vision rows");
    const raw = rows_buf.contents();
    @memcpy(std.mem.sliceAsBytes(host), raw[0..bytes]);
    const sp = core.gpa.create(Span) catch {
        core.gpa.free(host);
        return failCore(core, abi.SF_ERR_OUT_OF_MEMORY, "OOM vision span");
    };
    sp.* = .{
        .rows = host,
        .tokens = prepared.tokens,
        .gh = prepared.gh,
        .gw = prepared.gw,
        .insert_pos = inp.insert_token_pos,
        .hash = prepared.hash,
    };
    out.* = @ptrCast(sp);
    return abi.SF_OK;
}

fn visionSpanFree(core_ptr: ?*abi.SfCore, span_ptr: ?*abi.SfVisionSpan) callconv(.c) void {
    const core = asCore(core_ptr) orelse return;
    const raw = span_ptr orelse return;
    const sp: *Span = @ptrCast(@alignCast(raw));
    core.gpa.free(sp.rows);
    core.gpa.destroy(sp);
}

// ---------------------------------------------------------------------------
// Extensions
// ---------------------------------------------------------------------------
fn coreQueryLimits(core_ptr: ?*const abi.SfCore, out_limits: ?*abi.SfCoreLimitsV1) callconv(.c) abi.SfStatus {
    const core = asConstCore(core_ptr) orelse return abi.SF_ERR_INVALID_ARG;
    const lim = out_limits orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkHeader(lim.struct_size, lim.abi_version, @sizeOf(abi.SfCoreLimitsV1));
    if (st != abi.SF_OK) return st;
    lim.* = std.mem.zeroes(abi.SfCoreLimitsV1);
    lim.struct_size = @sizeOf(abi.SfCoreLimitsV1);
    lim.abi_version = abi.SF_ABI_VERSION;
    lim.max_verify_tokens = core.max_slots * (MAX_DRAFT_WIDTH + 1);
    lim.max_logit_rows = 0;
    lim.max_prefill_tokens = 8192 * core.max_slots;
    lim.flags = 0;
    return abi.SF_OK;
}

const g_sampled_draft_ext: abi.SfDraftProposeSampledExtV1 = .{
    .header = .{ .struct_size = @sizeOf(abi.SfDraftProposeSampledExtV1), .abi_version = abi.SF_ABI_VERSION },
    .draft_propose_sampled = draftProposeSampled,
};

const g_limits_ext: abi.SfCoreLimitsExtV1 = .{
    .header = .{ .struct_size = @sizeOf(abi.SfCoreLimitsExtV1), .abi_version = abi.SF_ABI_VERSION },
    .core_query_limits = coreQueryLimits,
};

export fn sf_core_query_extension_v1(ext_id: ?[*:0]const u8) callconv(.c) ?*const anyopaque {
    const id = ext_id orelse return null;
    const name = std.mem.span(id);
    if (std.mem.eql(u8, name, abi.SF_EXT_SAMPLED_DRAFT_V1)) return @ptrCast(&g_sampled_draft_ext);
    if (std.mem.eql(u8, name, abi.SF_EXT_CORE_LIMITS_V1)) return @ptrCast(&g_limits_ext);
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
