//! KnowLine-4B forward pass: slots, KV/GDN state, chunked prefill, decode, verify.
const std = @import("std");
const metal = @import("metal.zig");
const model = @import("model.zig");
const kernels = @import("kernels.zig");

pub const max_top_k: usize = 1024;
pub const max_verify_rows: usize = 16;
pub const chunk_cap: usize = 2048;

pub fn roundUp(x: usize, a: usize) usize {
    return ((x + a - 1) / a) * a;
}

pub fn bf16ToF32(bits: u16) f32 {
    const u: u32 = @as(u32, bits) << 16;
    return @bitCast(u);
}

pub const TopEntry = struct { logit: f32, id: u32 };

pub const Slot = struct {
    active: bool = false,
    seq_len: u32 = 0,
    pending_verify_rows: u32 = 0,
    verify_pos: u32 = 0,
    verify_tokens: [max_verify_rows]u32 = @splat(0),
    kv: metal.Buffer = undefined,
    conv: metal.Buffer = undefined,
    gdn: metal.Buffer = undefined,
    backup: ?metal.Buffer = null,
    snapshot: ?metal.Buffer = null,
    snapshot_len: u32 = 0,
    last_logits: ?metal.Buffer = null,
    last_lse: f32 = 0.0,
};

pub const ChunkOut = struct {
    emit_all_rows: bool = false,
    write_row_tokens: bool = false,
    top_k: usize = 0,
    row_base: usize = 0,
    out_tokens: ?[*]u32 = null,
    out_top_ids: ?[*]u32 = null,
    out_top_logits: ?[*]f32 = null,
    out_row_lse: ?[*]f32 = null,
    slot_token_index: ?usize = null,
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    device: metal.Device,
    queue: metal.Queue,
    weights: model.Weights,
    kernels: kernels.Kernels,
    max_seq_len: usize,
    max_seq_padded: usize,
    chunk_rows: usize,
    max_slots: usize,
    slots: []Slot,

    kv_elems_per_head: usize,
    kv_layer_stride: usize,
    kv_bytes: usize,
    conv_layer_elems: usize,
    conv_bytes: usize,
    gdn_layer_elems: usize,
    gdn_bytes: usize,

    // scratch
    ids: metal.Buffer,
    positions: metal.Buffer,
    h: metal.Buffer,
    x: metal.Buffer,
    proj: metal.Buffer,
    qkv: metal.Buffer,
    conv_out: metal.Buffer,
    qn: metal.Buffer,
    kn: metal.Buffer,
    v: metal.Buffer,
    g: metal.Buffer,
    beta: metal.Buffer,
    gdn_y: metal.Buffer,
    z: metal.Buffer,
    gdn_out: metal.Buffer,
    a_out: metal.Buffer,
    b_out: metal.Buffer,
    attn_q: metal.Buffer,
    attn_gate: metal.Buffer,
    k_raw: metal.Buffer,
    v_raw: metal.Buffer,
    attn_out: metal.Buffer,
    mlp_gate: metal.Buffer,
    mlp_up: metal.Buffer,
    mlp_act: metal.Buffer,
    lm_in: metal.Buffer,
    lm_logits: metal.Buffer,
    attn_A: metal.Buffer,
    attn_G: metal.Buffer,
    attn_scores: metal.Buffer,
    attn_P: metal.Buffer,
    attn_f32: metal.Buffer,

    heap_logits: [max_top_k]f32 = @splat(0),
    heap_ids: [max_top_k]u32 = @splat(0),
    sort_buf: [max_top_k]TopEntry = undefined,

    pub fn init(allocator: std.mem.Allocator, device: metal.Device, queue: metal.Queue, weights: model.Weights, max_seq_len: usize, max_slots: usize) !Engine {
        const max_seq_padded = roundUp(max_seq_len, 64);
        const chunk_rows: usize = @min(chunk_cap, max_seq_padded);
        const kv_elems_per_head = max_seq_padded * model.head_dim;
        const kv_layer_stride = 2 * model.kv_heads * kv_elems_per_head;
        const kv_bytes = model.full_layers * kv_layer_stride * 2;
        const conv_layer_elems = 3 * model.conv_dim;
        const conv_bytes = model.linear_layers * conv_layer_elems * 2;
        const gdn_layer_elems = model.linear_heads_v * model.linear_dim * model.linear_dim;
        const gdn_bytes = model.linear_layers * gdn_layer_elems * 4;
        const k = try kernels.Kernels.load(device);
        errdefer {
            var kk = k;
            kk.deinit();
        }
        const slots = try allocator.alloc(Slot, max_slots);
        errdefer allocator.free(slots);
        for (slots) |*s| s.* = .{};
        const shared = metal.ResourceOptions.shared;
        var eng = Engine{
            .allocator = allocator,
            .device = device,
            .queue = queue,
            .weights = weights,
            .kernels = k,
            .max_seq_len = max_seq_len,
            .max_seq_padded = max_seq_padded,
            .chunk_rows = chunk_rows,
            .max_slots = max_slots,
            .slots = slots,
            .kv_elems_per_head = kv_elems_per_head,
            .kv_layer_stride = kv_layer_stride,
            .kv_bytes = kv_bytes,
            .conv_layer_elems = conv_layer_elems,
            .conv_bytes = conv_bytes,
            .gdn_layer_elems = gdn_layer_elems,
            .gdn_bytes = gdn_bytes,
            .ids = try device.buffer(chunk_rows * 4, shared),
            .positions = try device.buffer(chunk_rows * 4, shared),
            .h = try device.buffer(chunk_rows * model.hidden * 2, shared),
            .x = try device.buffer(chunk_rows * model.hidden * 2, shared),
            .proj = try device.buffer(chunk_rows * model.hidden * 2, shared),
            .qkv = try device.buffer(chunk_rows * model.conv_dim * 2, shared),
            .conv_out = try device.buffer(chunk_rows * model.conv_dim * 2, shared),
            .qn = try device.buffer(chunk_rows * 2048 * 2, shared),
            .kn = try device.buffer(chunk_rows * 2048 * 2, shared),
            .v = try device.buffer(chunk_rows * 4096 * 2, shared),
            .g = try device.buffer(chunk_rows * 32 * 4, shared),
            .beta = try device.buffer(chunk_rows * 32 * 4, shared),
            .gdn_y = try device.buffer(chunk_rows * 4096 * 2, shared),
            .z = try device.buffer(chunk_rows * 4096 * 2, shared),
            .gdn_out = try device.buffer(chunk_rows * 4096 * 2, shared),
            .a_out = try device.buffer(chunk_rows * 64 * 2, shared),
            .b_out = try device.buffer(chunk_rows * 64 * 2, shared),
            .attn_q = try device.buffer(chunk_rows * 4096 * 2, shared),
            .attn_gate = try device.buffer(chunk_rows * 4096 * 2, shared),
            .k_raw = try device.buffer(chunk_rows * 1024 * 2, shared),
            .v_raw = try device.buffer(chunk_rows * 1024 * 2, shared),
            .attn_out = try device.buffer(chunk_rows * 4096 * 2, shared),
            .mlp_gate = try device.buffer(chunk_rows * model.intermediate * 2, shared),
            .mlp_up = try device.buffer(chunk_rows * model.intermediate * 2, shared),
            .mlp_act = try device.buffer(chunk_rows * model.intermediate * 2, shared),
            .lm_in = try device.buffer(64 * model.hidden * 2, shared),
            .lm_logits = try device.buffer(64 * model.vocab * 2, shared),
            .attn_A = try device.buffer(1024 * 256 * 2, shared),
            .attn_G = try device.buffer(1024 * 256 * 2, shared),
            .attn_scores = try device.buffer(1024 * max_seq_padded * 4, shared),
            .attn_P = try device.buffer(1024 * max_seq_padded * 4, shared),
            .attn_f32 = try device.buffer(1024 * 256 * 4, shared),
        };
        errdefer eng.deinitScratch();
        return eng;
    }

    fn deinitScratch(self: *Engine) void {
        inline for ([_][]const u8{
            "ids",     "positions", "h",         "x",      "proj",   "qkv",         "conv_out",  "qn",       "kn",    "v",        "g",        "beta",
            "gdn_y",   "z",         "gdn_out",   "a_out",  "b_out",  "attn_q",      "attn_gate", "k_raw",    "v_raw", "attn_out", "mlp_gate", "mlp_up",
            "mlp_act", "lm_in",     "lm_logits", "attn_A", "attn_G", "attn_scores", "attn_P",    "attn_f32",
        }) |name| {
            @field(self, name).deinit();
        }
    }

    pub fn scratchBytes(self: *const Engine) usize {
        var total: usize = 0;
        inline for ([_][]const u8{
            "ids",     "positions", "h",         "x",      "proj",   "qkv",         "conv_out",  "qn",       "kn",    "v",        "g",        "beta",
            "gdn_y",   "z",         "gdn_out",   "a_out",  "b_out",  "attn_q",      "attn_gate", "k_raw",    "v_raw", "attn_out", "mlp_gate", "mlp_up",
            "mlp_act", "lm_in",     "lm_logits", "attn_A", "attn_G", "attn_scores", "attn_P",    "attn_f32",
        }) |name| total += @field(self, name).length();
        return total;
    }

    pub fn deinit(self: *Engine) void {
        for (self.slots) |*s| if (s.active) self.slotFree(s);
        self.deinitScratch();
        self.kernels.deinit();
        self.allocator.free(self.slots);
    }

    fn zeroBuffer(self: *Engine, buf: metal.Buffer, bytes: usize) !void {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = self.queue.commandBuffer();
        const bl = cb.blit();
        bl.fill(buf, 0, bytes, 0);
        bl.endEncoding();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("zero buffer failed: {s}", .{msg});
            return error.GpuFailed;
        }
    }

    pub fn slotAlloc(self: *Engine, out_id: *u32) !void {
        for (self.slots, 0..) |*s, i| {
            if (!s.active) {
                s.* = .{ .active = true };
                s.kv = try self.device.buffer(self.kv_bytes, metal.ResourceOptions.shared);
                errdefer s.kv.deinit();
                s.conv = try self.device.buffer(self.conv_bytes, metal.ResourceOptions.shared);
                errdefer s.conv.deinit();
                s.gdn = try self.device.buffer(self.gdn_bytes, metal.ResourceOptions.shared);
                errdefer s.gdn.deinit();
                try self.zeroBuffer(s.kv, self.kv_bytes);
                try self.zeroBuffer(s.conv, self.conv_bytes);
                try self.zeroBuffer(s.gdn, self.gdn_bytes);
                out_id.* = @intCast(i);
                return;
            }
        }
        return error.NoFreeSlots;
    }

    pub fn slotFree(self: *Engine, s: *Slot) void {
        _ = self;
        if (!s.active) return;
        s.kv.deinit();
        s.conv.deinit();
        s.gdn.deinit();
        if (s.backup) |b| b.deinit();
        if (s.snapshot) |b| b.deinit();
        if (s.last_logits) |b| b.deinit();
        s.* = .{};
    }

    pub fn slotReset(self: *Engine, s: *Slot) !void {
        s.seq_len = 0;
        s.pending_verify_rows = 0;
        s.verify_pos = 0;
        s.snapshot_len = 0;
        try self.zeroBuffer(s.kv, self.kv_bytes);
        try self.zeroBuffer(s.conv, self.conv_bytes);
        try self.zeroBuffer(s.gdn, self.gdn_bytes);
    }

    fn copyGpu(self: *Engine, from: metal.Buffer, from_off: usize, to: metal.Buffer, to_off: usize, bytes: usize) !void {
        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = self.queue.commandBuffer();
        const bl = cb.blit();
        bl.copy(from, from_off, to, to_off, bytes);
        bl.endEncoding();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("copy failed: {s}", .{msg});
            return error.GpuFailed;
        }
    }

    pub fn ensureBackup(self: *Engine, s: *Slot) !void {
        if (s.backup == null) {
            s.backup = try self.device.buffer(self.conv_bytes + self.gdn_bytes, metal.ResourceOptions.shared);
        }
    }

    pub fn saveBackup(self: *Engine, s: *Slot) !void {
        try self.ensureBackup(s);
        const b = s.backup.?;
        try self.copyGpu(s.conv, 0, b, 0, self.conv_bytes);
        try self.copyGpu(s.gdn, 0, b, self.conv_bytes, self.gdn_bytes);
    }

    pub fn restoreBackup(self: *Engine, s: *Slot) !void {
        const b = s.backup.?;
        try self.copyGpu(b, 0, s.conv, 0, self.conv_bytes);
        try self.copyGpu(b, self.conv_bytes, s.gdn, 0, self.gdn_bytes);
    }

    pub fn slotSnapshot(self: *Engine, s: *Slot) !void {
        const len: usize = s.seq_len;
        const kv_prefix_bytes = model.full_layers * 2 * model.kv_heads * len * model.head_dim * 2;
        const need = kv_prefix_bytes + self.conv_bytes + self.gdn_bytes;
        if (s.snapshot == null or s.snapshot.?.length() < need) {
            if (s.snapshot) |old| old.deinit();
            s.snapshot = try self.device.buffer(@max(need, 16), metal.ResourceOptions.shared);
        }
        const snap = s.snapshot.?;
        // Copy KV prefix per layer/head into compact snapshot.
        var at: usize = 0;
        const head_bytes = len * model.head_dim * 2;
        for (0..model.full_layers) |fl| {
            for (0..2) |is_v| {
                for (0..model.kv_heads) |kh| {
                    const elem_off = (fl * 2 + is_v) * model.kv_heads * self.kv_elems_per_head + kh * self.kv_elems_per_head;
                    const byte_off = elem_off * 2;
                    if (head_bytes > 0) {
                        try self.copyGpu(s.kv, byte_off, snap, at, head_bytes);
                        at += head_bytes;
                    }
                }
            }
        }
        try self.copyGpu(s.conv, 0, snap, at, self.conv_bytes);
        at += self.conv_bytes;
        try self.copyGpu(s.gdn, 0, snap, at, self.gdn_bytes);
        s.snapshot_len = s.seq_len;
    }

    pub fn slotRollback(self: *Engine, s: *Slot) !void {
        const snap = s.snapshot orelse return error.NoSnapshot;
        const len: usize = s.snapshot_len;
        var at: usize = 0;
        const head_bytes = len * model.head_dim * 2;
        for (0..model.full_layers) |fl| {
            for (0..2) |is_v| {
                for (0..model.kv_heads) |kh| {
                    const elem_off = (fl * 2 + is_v) * model.kv_heads * self.kv_elems_per_head + kh * self.kv_elems_per_head;
                    const byte_off = elem_off * 2;
                    if (head_bytes > 0) {
                        try self.copyGpu(snap, at, s.kv, byte_off, head_bytes);
                        at += head_bytes;
                    }
                }
            }
        }
        try self.copyGpu(snap, at, s.conv, 0, self.conv_bytes);
        at += self.conv_bytes;
        try self.copyGpu(snap, at, s.gdn, 0, self.gdn_bytes);
        s.seq_len = s.snapshot_len;
        s.pending_verify_rows = 0;
    }

    fn storeLastLogits(self: *Engine, s: *Slot, row: []const u16) !void {
        if (s.last_logits == null) {
            s.last_logits = try self.device.buffer(model.vocab * 2, metal.ResourceOptions.shared);
        }
        const dst = s.last_logits.?.slice(u16, model.vocab);
        @memcpy(dst, row[0..model.vocab]);
    }

    /// Compute argmax, lse and optional top-k for one bf16 logits row.
    pub fn computeRow(self: *Engine, row: []const u16, top_k: usize, out_ids: ?[*]u32, out_logits: ?[*]f32, out_lse: ?*f32) u32 {
        const V = model.vocab;
        var max_v: f32 = -std.math.inf(f32);
        var argmax: u32 = 0;
        for (0..V) |i| {
            const v = bf16ToF32(row[i]);
            if (v > max_v) {
                max_v = v;
                argmax = @intCast(i);
            }
        }
        if (out_lse != null or top_k > 0) {
            var sum: f64 = 0.0;
            const max64: f64 = @floatCast(max_v);
            for (0..V) |i| {
                const v: f64 = @floatCast(bf16ToF32(row[i]));
                sum += @exp(v - max64);
            }
            const lse: f32 = @floatCast(max64 + @log(sum));
            if (out_lse) |p| p.* = lse;
        }
        if (top_k > 0) {
            const k = @min(top_k, V);
            var size: usize = 0;
            for (0..V) |i| {
                const v = bf16ToF32(row[i]);
                const id: u32 = @intCast(i);
                if (size < k) {
                    // insert at size, sift up (min-heap by worse-first)
                    var idx = size;
                    self.heap_logits[idx] = v;
                    self.heap_ids[idx] = id;
                    size += 1;
                    while (idx > 0) {
                        const parent = (idx - 1) / 2;
                        if (worse(self.heap_logits[idx], self.heap_ids[idx], self.heap_logits[parent], self.heap_ids[parent])) {
                            swap(self, idx, parent);
                            idx = parent;
                        } else break;
                    }
                } else if (better(v, id, self.heap_logits[0], self.heap_ids[0])) {
                    self.heap_logits[0] = v;
                    self.heap_ids[0] = id;
                    var idx: usize = 0;
                    while (true) {
                        const l = idx * 2 + 1;
                        const r = l + 1;
                        var worst = idx;
                        if (l < size and worse(self.heap_logits[l], self.heap_ids[l], self.heap_logits[worst], self.heap_ids[worst])) worst = l;
                        if (r < size and worse(self.heap_logits[r], self.heap_ids[r], self.heap_logits[worst], self.heap_ids[worst])) worst = r;
                        if (worst == idx) break;
                        swap(self, idx, worst);
                        idx = worst;
                    }
                }
            }
            for (0..size) |i| {
                self.sort_buf[i] = .{ .logit = self.heap_logits[i], .id = self.heap_ids[i] };
            }
            std.mem.sort(TopEntry, self.sort_buf[0..size], {}, lessEntry);
            if (out_ids) |p| {
                for (0..size) |i| p[i] = self.sort_buf[i].id;
            }
            if (out_logits) |p| {
                for (0..size) |i| p[i] = self.sort_buf[i].logit;
            }
        }
        return argmax;
    }

    fn swap(self: *Engine, a: usize, b: usize) void {
        const tl = self.heap_logits[a];
        const ti = self.heap_ids[a];
        self.heap_logits[a] = self.heap_logits[b];
        self.heap_ids[a] = self.heap_ids[b];
        self.heap_logits[b] = tl;
        self.heap_ids[b] = ti;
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

    fn emitLogitsRows(self: *Engine, s: *Slot, logits_buf: []const u16, sub: usize, count: usize, rows: usize, out: ChunkOut) !u32 {
        var last_am: u32 = 0;
        for (0..count) |j| {
            const row = logits_buf[j * model.vocab ..][0..model.vocab];
            const global_row = out.row_base + sub + j;
            var ids_ptr: ?[*]u32 = null;
            var logits_ptr: ?[*]f32 = null;
            var lse_ptr: ?*f32 = null;
            if (out.top_k > 0) {
                ids_ptr = out.out_top_ids.? + global_row * out.top_k;
                logits_ptr = out.out_top_logits.? + global_row * out.top_k;
                lse_ptr = &out.out_row_lse.?[global_row];
            }
            const am = self.computeRow(row, out.top_k, ids_ptr, logits_ptr, lse_ptr);
            if (out.write_row_tokens) {
                out.out_tokens.?[global_row] = am;
            }
            if (sub + j == rows - 1) {
                last_am = am;
                try self.storeLastLogits(s, row);
                if (out.top_k > 0) s.last_lse = out.out_row_lse.?[global_row];
            }
        }
        return last_am;
    }

    /// Run one forward chunk for a slot. Returns the argmax of the last row (0 if no logits).
    pub fn runChunk(self: *Engine, s: *Slot, tokens: []const u32, pos_offset: u32, rows: usize, need_logits: bool, out: ChunkOut) !u32 {
        const rows_pad = roundUp(rows, 64);
        const ids = self.ids.slice(u32, rows);
        @memcpy(ids, tokens);
        const positions = self.positions.slice(u32, rows);
        for (0..rows) |r| positions[r] = pos_offset + @as(u32, @intCast(r));

        const pool = metal.Pool.push();
        defer pool.pop();
        const cb = self.queue.commandBuffer();
        const e = cb.compute(.serial);
        const w = &self.weights;
        const kn = &self.kernels;

        kernels.embed(e, kn.embed, self.ids, w.embed.buffer, w.embed.offset, self.h, rows);
        kernels.rmsnorm(e, kn.rmsnorm, self.h, 0, w.blocks[0].input_norm.buffer, w.blocks[0].input_norm.offset, self.x, 0, model.eps, model.hidden, rows);

        for (0..model.layers) |i| {
            const block = &w.blocks[i];
            switch (block.mixer) {
                .delta => |d| {
                    const ll = i - i / 4;
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, d.in_proj_qkv.buffer, d.in_proj_qkv.offset, self.qkv, 0, rows_pad, model.conv_dim, model.hidden);
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, d.in_proj_z.buffer, d.in_proj_z.offset, self.z, 0, rows_pad, 4096, model.hidden);
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, d.in_proj_a.buffer, d.in_proj_a.offset, self.a_out, 0, rows_pad, 64, model.hidden);
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, d.in_proj_b.buffer, d.in_proj_b.offset, self.b_out, 0, rows_pad, 64, model.hidden);
                    const conv_off = ll * self.conv_layer_elems * 2;
                    kernels.convSilu(e, kn.conv_silu, self.qkv, s.conv, conv_off, d.conv.buffer, d.conv.offset, self.conv_out, rows);
                    kernels.convUpdate(e, kn.conv_update, self.qkv, s.conv, conv_off, rows);
                    kernels.gdnSplitNorm(e, kn.gdn_split_norm, self.conv_out, self.qn, self.kn, rows);
                    kernels.gdnVCopy(e, kn.gdn_v_copy, self.conv_out, self.v, rows);
                    kernels.gdnGate(e, kn.gdn_gate, self.a_out, self.b_out, d.dt_bias.buffer, d.dt_bias.offset, d.a_log.buffer, d.a_log.offset, self.g, self.beta, rows);
                    const gdn_off = ll * self.gdn_layer_elems * 4;
                    kernels.gdnChain(e, kn.gdn_chain, self.qn, self.kn, self.v, self.g, self.beta, s.gdn, gdn_off, self.gdn_y, rows);
                    kernels.gdnNormGate(e, kn.gdn_norm_gate, self.gdn_y, self.z, d.norm.buffer, d.norm.offset, self.gdn_out, rows);
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.gdn_out, 0, d.out_proj.buffer, d.out_proj.offset, self.proj, 0, rows_pad, model.hidden, 4096);
                },
                .attention => |a| {
                    const fl = i / 4;
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, a.q_proj.buffer, a.q_proj.offset, self.qkv, 0, rows_pad, 2 * model.query_heads * model.head_dim, model.hidden);
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, a.k_proj.buffer, a.k_proj.offset, self.k_raw, 0, rows_pad, model.kv_heads * model.head_dim, model.hidden);
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, a.v_proj.buffer, a.v_proj.offset, self.v_raw, 0, rows_pad, model.kv_heads * model.head_dim, model.hidden);
                    kernels.attnPrepQ(e, kn.attn_prep_q, self.qkv, a.q_norm.buffer, a.q_norm.offset, self.positions, self.attn_q, self.attn_gate, rows);
                    const k_base = fl * self.kv_layer_stride;
                    const v_base = fl * self.kv_layer_stride + model.kv_heads * self.kv_elems_per_head;
                    kernels.attnPrepKv(e, kn.attn_prep_kv, self.k_raw, self.v_raw, a.k_norm.buffer, a.k_norm.offset, self.positions, s.kv, rows, self.max_seq_padded, k_base, v_base);
                    if (rows <= 8) {
                        kernels.attnDecode(e, kn.attn_decode, self.attn_q, self.attn_gate, s.kv, self.positions, self.attn_out, rows, self.max_seq_padded, k_base, v_base);
                    } else {
                        var r0: usize = 0;
                        while (r0 < rows) : (r0 += 256) {
                            const sub_rows = @min(256, rows - r0);
                            const sub_pad = roundUp(sub_rows, 16);
                            const m_rows = 4 * sub_pad;
                            const pos0: usize = @as(usize, pos_offset) + r0;
                            const maxpos = roundUp(pos0 + sub_rows, 64);
                            for (0..model.kv_heads) |kh| {
                                kernels.gatherQSub(e, kn.gather_q_sub, self.attn_q, self.attn_gate, self.attn_A, self.attn_G, r0, sub_rows, m_rows, kh);
                                const k_head_bytes = (k_base + kh * self.kv_elems_per_head) * 2;
                                kernels.gemmNT(e, kn.gemm_nt_f32, self.attn_A, 0, s.kv, k_head_bytes, self.attn_scores, 0, m_rows, maxpos, 256);
                                kernels.attnSoftmax(e, kn.attn_softmax, self.attn_scores, self.attn_P, pos0, sub_rows, m_rows, maxpos);
                                const v_head_bytes = (v_base + kh * self.kv_elems_per_head) * 2;
                                kernels.gemmNN(e, kn.gemm_nn_f32, self.attn_P, 0, s.kv, v_head_bytes, self.attn_f32, 0, m_rows, 256, maxpos);
                                kernels.attnGateOut(e, kn.attn_gate_out, self.attn_f32, self.attn_G, self.attn_out, r0, sub_rows, m_rows, kh);
                            }
                        }
                    }
                    kernels.gemmNT(e, kn.gemm_nt_bf16, self.attn_out, 0, a.o_proj.buffer, a.o_proj.offset, self.proj, 0, rows_pad, model.hidden, 4096);
                },
            }
            if (i == model.layers - 1 and !need_logits) break;
            kernels.rmsnormAdd(e, kn.rmsnorm_add, self.h, 0, self.proj, 0, block.post_norm.buffer, block.post_norm.offset, self.x, 0, model.eps, model.hidden, rows);
            kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, block.gate_proj.buffer, block.gate_proj.offset, self.mlp_gate, 0, rows_pad, model.intermediate, model.hidden);
            kernels.gemmNT(e, kn.gemm_nt_bf16, self.x, 0, block.up_proj.buffer, block.up_proj.offset, self.mlp_up, 0, rows_pad, model.intermediate, model.hidden);
            kernels.siluMul(e, kn.silu_mul, self.mlp_gate, self.mlp_up, self.mlp_act, rows * model.intermediate);
            kernels.gemmNT(e, kn.gemm_nt_bf16, self.mlp_act, 0, block.down_proj.buffer, block.down_proj.offset, self.proj, 0, rows_pad, model.hidden, model.intermediate);
            if (i + 1 < model.layers) {
                const next_norm = &w.blocks[i + 1].input_norm;
                kernels.rmsnormAdd(e, kn.rmsnorm_add, self.h, 0, self.proj, 0, next_norm.buffer, next_norm.offset, self.x, 0, model.eps, model.hidden, rows);
            } else {
                kernels.rmsnormAdd(e, kn.rmsnorm_add, self.h, 0, self.proj, 0, w.norm.buffer, w.norm.offset, self.x, 0, model.eps, model.hidden, rows);
            }
        }

        var last_argmax: u32 = 0;
        if (need_logits) {
            const logits_buf = self.lm_logits.slice(u16, 64 * model.vocab);
            if (out.emit_all_rows) {
                // First sub-chunk rides the main encoder; finish it now.
                const count0 = @min(64, rows);
                kernels.copyRows(e, kn.copy_rows, self.x, self.lm_in, 0, count0, model.hidden);
                kernels.gemmNT(e, kn.gemm_nt_bf16, self.lm_in, 0, w.embed.buffer, w.embed.offset, self.lm_logits, 0, 64, model.vocab, model.hidden);
                e.endEncoding();
                cb.commit();
                cb.wait();
                if (cb.failure()) |msg| {
                    std.log.err("forward chunk failed: {s}", .{msg});
                    return error.GpuFailed;
                }
                last_argmax = try self.emitLogitsRows(s, logits_buf, 0, count0, rows, out);
                var sub: usize = 64;
                while (sub < rows) : (sub += 64) {
                    const count = @min(64, rows - sub);
                    const pool2 = metal.Pool.push();
                    defer pool2.pop();
                    const cb2 = self.queue.commandBuffer();
                    const e2 = cb2.compute(.serial);
                    kernels.copyRows(e2, kn.copy_rows, self.x, self.lm_in, sub, count, model.hidden);
                    kernels.gemmNT(e2, kn.gemm_nt_bf16, self.lm_in, 0, w.embed.buffer, w.embed.offset, self.lm_logits, 0, 64, model.vocab, model.hidden);
                    e2.endEncoding();
                    cb2.commit();
                    cb2.wait();
                    if (cb2.failure()) |msg| {
                        std.log.err("forward chunk logits failed: {s}", .{msg});
                        return error.GpuFailed;
                    }
                    const am = try self.emitLogitsRows(s, logits_buf, sub, count, rows, out);
                    if (sub + count == rows) last_argmax = am;
                }
            } else {
                kernels.copyRows(e, kn.copy_rows, self.x, self.lm_in, rows - 1, 1, model.hidden);
                kernels.gemmNT(e, kn.gemm_nt_bf16, self.lm_in, 0, w.embed.buffer, w.embed.offset, self.lm_logits, 0, 64, model.vocab, model.hidden);
                e.endEncoding();
                cb.commit();
                cb.wait();
                if (cb.failure()) |msg| {
                    std.log.err("forward chunk failed: {s}", .{msg});
                    return error.GpuFailed;
                }
                const row = logits_buf[0..model.vocab];
                var ids_ptr: ?[*]u32 = null;
                var logits_ptr: ?[*]f32 = null;
                var lse_ptr: ?*f32 = null;
                if (out.top_k > 0) {
                    ids_ptr = out.out_top_ids.? + out.row_base * out.top_k;
                    logits_ptr = out.out_top_logits.? + out.row_base * out.top_k;
                    lse_ptr = &out.out_row_lse.?[out.row_base];
                }
                last_argmax = self.computeRow(row, out.top_k, ids_ptr, logits_ptr, lse_ptr);
                if (out.slot_token_index) |idx| {
                    if (out.out_tokens) |p| p[idx] = last_argmax;
                }
                try self.storeLastLogits(s, row);
                if (out.top_k > 0) s.last_lse = out.out_row_lse.?[out.row_base];
            }
        } else {
            e.endEncoding();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("forward chunk failed: {s}", .{msg});
                return error.GpuFailed;
            }
        }
        return last_argmax;
    }
};
