//! The worker-side contract every compiled-in engine implements, and the table of engines in this binary.
//! `needs` prices the current pack and request without starting a worker.

const std = @import("std");
const tool = @import("../tool/tool.zig");
const request = @import("../tool/request.zig");
const Request = request.Request;
pub const Capability = request.Capability;
const config = @import("../config.zig");
const ToolConfig = config.ToolConfig;
const size_grid = @import("../tool/size.zig");

/// Width and height a tool accepts. `GET /v1/tools` lists it for image and video tools. `multiple` is the grid
/// (16 for Qwen-Image, 32 for MiniMax H3 and a ComfyUI tool that sets `size_multiple`). `max_pixels` is absent when
/// the tool has no pixel cap.
pub const SizeLimits = size_grid.Limits;

pub const Needs = tool.Needs;
pub const Job = tool.Job;
pub const Sink = tool.Sink;
pub const Output = tool.Output;

/// Raised by engines for a request they refuse (wrong size for the model, missing reference): the API's 400.
pub const Refused = error{Refused};

pub const Engine = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        load: *const fn (ptr: *anyopaque) anyerror!u64,
        generate: *const fn (ptr: *anyopaque, job: *const Job, sink: Sink, arena: std.mem.Allocator) anyerror!Output,
        unload: *const fn (ptr: *anyopaque) void,
        port: ?*const fn (ptr: *anyopaque) u16 = null, // an engine that runs its own HTTP server: its loopback port
    };

    /// Loads weights and kernels; returns the resident bytes it now holds.
    pub fn load(e: Engine) anyerror!u64 {
        return e.vtable.load(e.ptr);
    }
    /// Runs one request into `job.dir`; result strings live in `arena`.
    pub fn generate(e: Engine, job: *const Job, sink: Sink, arena: std.mem.Allocator) anyerror!Output {
        return e.vtable.generate(e.ptr, job, sink, arena);
    }
    /// The loopback port of the engine's own HTTP server (named in the load reply), 0 for none.
    pub fn port(e: Engine) u16 {
        return if (e.vtable.port) |f| f(e.ptr) else 0;
    }
    /// Frees everything `load` took and the engine itself.
    pub fn unload(e: Engine) void {
        e.vtable.unload(e.ptr);
    }
};

/// What an engine needs at run time besides its config.
pub const Env = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    environ: ?*const std.process.Environ.Map = null, // the worker's environment (LOCALROUTER_GPU_LOCK, ...)
};

pub const Entry = struct {
    name: []const u8,
    capabilities: []const Capability, // what the engine can do; a tool's `kind` picks its share
    /// Whether a capability the engine declares works with this tool's weights (an optional pack that may be absent).
    /// Called once per tool when the daemon starts (`resolve`), never per request.
    available: ?*const fn (io: std.Io, cfg: *const ToolConfig, cap: Capability) bool = null,
    needs: *const fn (cfg: *const ToolConfig, req: *const Request) Needs,
    create: *const fn (env: Env, cfg: *const ToolConfig) anyerror!Engine,
    /// Refuses a request this model cannot serve (a step count its schedule lacks, a size past its buffers) before it
    /// is queued or loaded, writing why to `why`. Pure and cheap, like `needs`. Null: whatever `request.validate` passes.
    check: ?*const fn (cfg: *const ToolConfig, req: *const Request, why: *std.Io.Writer) bool = null,
    /// Fills what the request left to the model (a video's size, 0 x 0) with this model's own choice. See `fill`.
    defaults: ?*const fn (cfg: *const ToolConfig, req: *Request) void = null,
    /// Refuses a tool config the engine cannot serve (options out of range, limits whose memory exceeds `budget`; 0:
    /// unknown) when the daemon starts, writing why to `why`. Null: every config is taken.
    validate: ?*const fn (cfg: *const ToolConfig, budget: u64, why: *std.Io.Writer) bool = null,
    /// The licence of the weights this engine runs, for a tool whose config names none. Null: unknown.
    license: ?config.License = null,
    /// The sizes this engine accepts. Null: `sizesFromOptions` (a `cmd` tool's `size_multiple`, `min_side`, `max_side`,
    /// `max_width`, `max_height` and `max_pixels`, else the API's 16-pixel grid from 256 to 2048).
    sizes: ?*const fn (cfg: *const ToolConfig) SizeLimits = null,
};

/// The tool's licence: its config's, else its engine's; null when neither states one.
pub fn license(cfg: *const ToolConfig) ?config.License {
    if (cfg.license) |l| return l;
    return if (find(cfg.engine)) |e| e.license else null;
}

/// The size a video request without one gets when its engine has no `defaults` and its options name none.
pub const default_video_size = [2]u32{ 1344, 768 };
/// The length and frame rate a video request without them gets, within the tool's limits.
pub const default_video_seconds = 5;
pub const default_video_fps = 24;

/// Fills what `req` left to the model, before validation: the engine's `defaults`, then a `cmd` video tool's own size,
/// length, frame rate and audio (`videoLimits`), else `default_video_size`; for a 3D asset the tool's declared `default_gaussians` (a splat model), `default_steps` and `default_guidance`, so the job,
/// its booking and its manifest say what runs.
pub fn fill(cfg: *const ToolConfig, req: *Request) void {
    if (find(cfg.engine)) |e| if (e.defaults) |f| f(cfg, req);
    switch (req.*) {
        .video => |*v| {
            const l = videoLimits(cfg);
            if (v.width == 0 and v.height == 0) {
                const d = if (l) |x| x.default_size else default_video_size;
                v.width = d[0];
                v.height = d[1];
            }
            if (v.seconds == 0) v.seconds = if (l) |x| x.default_seconds else @intCast(@min(default_video_seconds, @max(optionInt(cfg, "max_seconds", default_video_seconds), 1)));
            if (v.fps == 0) v.fps = if (l) |x| x.default_fps else default_video_fps;
            if (v.audio == null and l != null) v.audio = optionBool(cfg, "audio", true);
        },
        .asset3d => |*v| {
            if (v.num_gaussians == null and gaussianRange(cfg) != null) v.num_gaussians = std.math.cast(u32, optionInt(cfg, "default_gaussians", 0));
            if (v.num_gaussians == 0) v.num_gaussians = null;
            if (v.steps == null) v.steps = std.math.cast(u32, optionInt(cfg, "default_steps", 0));
            if (v.steps == 0) v.steps = null;
            if (v.guidance == null and hasOption(cfg, "default_guidance")) v.guidance = optionFloat(cfg, "default_guidance", 0);
        },
        .image, .speech, .transcription, .chat, .decision => {},
    }
}

/// Image and video tools only. The engine's `sizes` when it has one, else the tool's size options.
pub fn sizeLimits(cfg: *const ToolConfig) ?SizeLimits {
    switch (cfg.kind) {
        .image, .video => {},
        else => return null,
    }
    if (find(cfg.engine)) |e| if (e.sizes) |f| return f(cfg);
    return sizesFromOptions(cfg);
}

/// A `cmd` tool's size options, and the default grid when an engine does not name its own. `size_multiple` defaults
/// to 16, which is what `request.validate` already requires.
pub fn sizesFromOptions(cfg: *const ToolConfig) SizeLimits {
    const multiple: u32 = @intCast(@max(@min(optionInt(cfg, "size_multiple", 16), std.math.maxInt(u32)), 1));
    const min_side: u32 = @intCast(@min(optionInt(cfg, "min_side", 256), std.math.maxInt(u32)));
    const max_side = optionInt(cfg, "max_side", 0);
    const max_w_raw: u32 = @intCast(@min(optionInt(cfg, "max_width", if (max_side > 0) max_side else 2048), std.math.maxInt(u32)));
    const max_h_raw: u32 = @intCast(@min(optionInt(cfg, "max_height", if (max_side > 0) max_side else 2048), std.math.maxInt(u32)));
    const min = size_grid.alignUp(min_side, multiple);
    var max_w = size_grid.alignDown(max_w_raw, multiple);
    var max_h = size_grid.alignDown(max_h_raw, multiple);
    if (max_w < min) max_w = min;
    if (max_h < min) max_h = min;
    const px = optionInt(cfg, "max_pixels", 0);
    return .{
        .min_width = min,
        .max_width = max_w,
        .min_height = min,
        .max_height = max_h,
        .multiple = multiple,
        .max_pixels = if (px > 0) px else null,
    };
}

/// When the caller set `size_snap`, replace width and height with the nearest size this model accepts. A 0 x 0
/// request is the model's own size and is left for `fill` and the model.
pub fn snapRequest(cfg: *const ToolConfig, req: *Request) void {
    const lim = sizeLimits(cfg) orelse return;
    switch (req.*) {
        .image => |*v| {
            const s = size_grid.snap(v.width, v.height, lim);
            v.width = s[0];
            v.height = s[1];
        },
        .video => |*v| {
            const s = size_grid.snap(v.width, v.height, lim);
            v.width = s[0];
            v.height = s[1];
        },
        else => {},
    }
}

/// Whether the tool's `options` name `key`.
fn hasOption(cfg: *const ToolConfig, key: []const u8) bool {
    const opts = cfg.options orelse return false;
    return opts == .object and opts.object.get(key) != null;
}

/// An image_to_3d tool's own limits, from its options, checked before it loads: `formats` (the asset formats it writes;
/// absent: ply), `input_modes` (absent: both), `max_steps` and `max_guidance`, and for a Gaussian-splat model `min_gaussians`, `max_gaussians` and
/// `gaussian_multiple`. A tool without `max_gaussians` makes no splats, so a `num_gaussians` is refused rather than
/// ignored. With `working_bytes_by_gaussians` (measured peaks by count), a count past its largest bucket is refused:
/// it was never measured, so it cannot be booked.
pub fn checkAsset3d(cfg: *const ToolConfig, v: request.Asset3d, why: *std.Io.Writer) bool {
    const fmt = @tagName(v.format);
    if (if (optionList(cfg, "formats")) |l| !listed(l, fmt) else v.format != .ply) {
        why.print("model '{s}' does not write {s}; its formats: ", .{ cfg.id, fmt }) catch {};
        if (optionList(cfg, "formats")) |l| printList(l, why) else why.writeAll("ply") catch {};
        return false;
    }
    if (optionList(cfg, "input_modes")) |l| if (!listed(l, @tagName(v.input_mode))) {
        why.print("model '{s}' does not take input_mode '{s}'; its input modes: ", .{ cfg.id, @tagName(v.input_mode) }) catch {};
        printList(l, why);
        return false;
    };
    if (v.steps) |n| if (hasOption(cfg, "max_steps") and n > optionInt(cfg, "max_steps", 0)) {
        why.print("model '{s}' takes at most {d} steps", .{ cfg.id, optionInt(cfg, "max_steps", 0) }) catch {};
        return false;
    };
    if (v.guidance) |x| if (hasOption(cfg, "max_guidance") and x > optionFloat(cfg, "max_guidance", 0)) {
        why.print("model '{s}' takes guidance 0 to {d}", .{ cfg.id, optionFloat(cfg, "max_guidance", 0) }) catch {};
        return false;
    };
    const n = v.num_gaussians orelse return true;
    const g = gaussianRange(cfg) orelse {
        why.print("model '{s}' makes no Gaussian splats: leave num_gaussians unset", .{cfg.id}) catch {};
        return false;
    };
    if (n < g.min or n > g.max or n % g.multiple != 0) {
        why.print("model '{s}' takes num_gaussians {d} to {d} in multiples of {d}", .{ cfg.id, g.min, g.max, g.multiple }) catch {};
        return false;
    }
    if (hasOption(cfg, "working_bytes_by_gaussians") and asset3dWorking(cfg, v) == null) {
        why.print("model '{s}' has no measured booking for {d} Gaussians", .{ cfg.id, n }) catch {};
        return false;
    }
    return true;
}

/// A video tool's limits when no engine checks them (a `cmd` worker): its options within the API's (`request.Limits`),
/// so what `fill` gives a request that omits size, seconds or fps, what `check` takes and what the listings say are the
/// same rules. `max_pixels` (a frame's area), `max_side` (the long side; the API's 2048 at most), `size_multiple` (the
/// grid, made a multiple of the API's 16), `max_seconds` (the API's 20 at most), `fps` (the frame rates it makes; absent:
/// any the API takes) and `default_size` (`WIDTHxHEIGHT`, or `default_width` and `default_height`; else 1344x768 where taken, else the largest landscape frame
/// near 16:9). A request without seconds gets 5 or `max_seconds` if shorter; without fps, 24 or the first listed.
pub const VideoLimits = struct {
    min_side: u32,
    max_side: u32,
    max_pixels: ?u64 = null,
    size_multiple: u32,
    max_seconds: u32,
    fps: ?[]const std.json.Value = null,
    default_size: [2]u32,
    default_seconds: u32,
    default_fps: u32,

    pub fn takes(l: VideoLimits, w: u64, h: u64) bool {
        if (w % l.size_multiple != 0 or h % l.size_multiple != 0) return false;
        if (@min(w, h) < l.min_side or @max(w, h) > l.max_side) return false;
        if (l.max_pixels) |m| if (w * h > m) return false;
        return true;
    }

    pub fn takesFps(l: VideoLimits, fps: u64) bool {
        const list = l.fps orelse return fps >= 1 and fps <= api_limits.max_fps;
        for (list) |x| if (x == .integer and x.integer == fps) return true;
        return false;
    }

    /// The largest landscape frame near 16:9 within the limits; the smallest square where none is.
    fn widest(l: VideoLimits) [2]u32 {
        var w = l.max_side;
        while (w >= l.min_side) : (w -= l.size_multiple) {
            const h = @max(l.min_side, w * 9 / 16 / l.size_multiple * l.size_multiple);
            if (h <= w and l.takes(w, h)) return .{ w, h };
        }
        return .{ l.min_side, l.min_side };
    }
};

const api_limits: request.Limits = .{};

/// A video tool's declared default size: `default_size` (`WIDTHxHEIGHT`), else `default_width` and `default_height`
/// (both set); null when it declares none or `default_size` is malformed.
fn declaredSize(cfg: *const ToolConfig) ?[2]u32 {
    const ds = optionString(cfg, "default_size", "");
    if (ds.len > 0) return request.parseSize(ds);
    const w = std.math.cast(u32, optionInt(cfg, "default_width", 0)) orelse 0;
    const h = std.math.cast(u32, optionInt(cfg, "default_height", 0)) orelse 0;
    return if (w > 0 and h > 0) .{ w, h } else null;
}

/// A tool's effective video limits (`VideoLimits`); null for another kind, or a tool whose engine checks its own.
pub fn videoLimits(cfg: *const ToolConfig) ?VideoLimits {
    if (cfg.kind != .video) return null;
    if (find(cfg.engine)) |e| if (e.check != null) return null;
    const grid: u32 = @intCast(std.math.lcm(@min(@max(optionInt(cfg, "size_multiple", 16), 1), api_limits.max_side), 16));
    const side: u64 = @min(optionInt(cfg, "max_side", api_limits.max_side), api_limits.max_side);
    const pixels = optionInt(cfg, "max_pixels", 0);
    const seconds: u32 = @intCast(@min(@max(optionInt(cfg, "max_seconds", api_limits.max_seconds), 1), api_limits.max_seconds));
    var l: VideoLimits = .{
        .min_side = (api_limits.min_side + grid - 1) / grid * grid,
        .max_side = @intCast(side / grid * grid),
        .max_pixels = if (pixels > 0) pixels else null,
        .size_multiple = grid,
        .max_seconds = seconds,
        .fps = optionList(cfg, "fps"),
        .default_size = undefined,
        .default_seconds = @min(default_video_seconds, seconds),
        .default_fps = default_video_fps,
    };
    l.default_size = for ([_]?[2]u32{ declaredSize(cfg), default_video_size }) |d| {
        if (d) |x| if (l.takes(x[0], x[1])) break x;
    } else l.widest();
    if (!l.takesFps(default_video_fps)) if (l.fps) |list| for (list) |x| if (x == .integer and x.integer >= 1 and x.integer <= api_limits.max_fps) {
        l.default_fps = @intCast(x.integer);
        break;
    };
    return l;
}

/// A video tool's own limits (`videoLimits`) and its `audio` option (false: it makes no audio, so `audio: true` is
/// refused rather than dropped), checked before it loads. A tool whose engine checks its own keeps its audio rules.
pub fn checkVideo(cfg: *const ToolConfig, v: request.Video, why: *std.Io.Writer) bool {
    const l = videoLimits(cfg) orelse return true;
    if ((v.audio orelse false) and !optionBool(cfg, "audio", true)) {
        why.print("model '{s}' makes no audio: omit audio or send false", .{cfg.id}) catch {};
        return false;
    }
    if (!l.takes(v.width, v.height)) {
        why.print("model '{s}' takes sizes in multiples of {d}, {d} to {d} a side", .{ cfg.id, l.size_multiple, l.min_side, l.max_side }) catch {};
        if (l.max_pixels) |m| why.print(", up to {d} pixels", .{m}) catch {};
        why.print(" (omit size for {d}x{d})", .{ l.default_size[0], l.default_size[1] }) catch {};
        return false;
    }
    if (v.seconds > l.max_seconds) {
        why.print("model '{s}' takes clips up to {d} seconds", .{ cfg.id, l.max_seconds }) catch {};
        return false;
    }
    if (!l.takesFps(v.fps)) {
        why.print("model '{s}' takes fps ", .{cfg.id}) catch {};
        var first = true;
        if (l.fps) |list| for (list) |x| if (x == .integer) {
            why.print("{s}{d}", .{ if (first) "" else ", ", x.integer }) catch {};
            first = false;
        };
        return false;
    }
    return true;
}

/// A splat model's Gaussian counts: `min_gaussians` (default 1) to `max_gaussians`, in multiples of
/// `gaussian_multiple` (default 1), and its `default_gaussians`; null for a tool that declares no `max_gaussians`.
pub const Gaussians = struct { min: u64, max: u64, multiple: u64, default: ?u64 = null };

pub fn gaussianRange(cfg: *const ToolConfig) ?Gaussians {
    const max = optionInt(cfg, "max_gaussians", 0);
    if (max == 0) return null;
    const d = optionInt(cfg, "default_gaussians", 0);
    return .{ .min = @max(optionInt(cfg, "min_gaussians", 1), 1), .max = max, .multiple = @max(optionInt(cfg, "gaussian_multiple", 1), 1), .default = if (d > 0) d else null };
}

/// The measured working bytes of a 3D job from the tool's `working_bytes_by_gaussians` (`{"<count>": bytes, ...}`):
/// the smallest bucket at least as large as the job's count (the largest bucket when it names none); null when the
/// option is absent or no bucket covers the count. Never interpolated: a job is booked at a peak that was measured.
pub fn asset3dWorking(cfg: *const ToolConfig, v: request.Asset3d) ?u64 {
    const opts = cfg.options orelse return null;
    if (opts != .object) return null;
    const table = opts.object.get("working_bytes_by_gaussians") orelse return null;
    if (table != .object) return null;
    const want: ?u64 = if (v.num_gaussians) |n| n else null;
    var best_count: ?u64 = null;
    var best: u64 = 0;
    var it = table.object.iterator();
    while (it.next()) |e| {
        const count = std.fmt.parseInt(u64, e.key_ptr.*, 10) catch continue;
        const bytes: u64 = switch (e.value_ptr.*) {
            .integer => |i| if (i >= 0) @intCast(i) else continue,
            else => continue,
        };
        if (want) |w| if (count < w) continue;
        const better = if (best_count) |b| (if (want != null) count < b else count > b) else true;
        if (better) {
            best_count = count;
            best = bytes;
        }
    }
    return if (best_count != null) best else null;
}

/// The CUDA engines are built on Linux only (build.zig); elsewhere a tool naming one finds no engine (`find`).
pub const entries = [_]Entry{
    @import("../engines/testpattern.zig").entry,
} ++ (if (@import("build_config").cuda_engines) [_]Entry{
    @import("../engines/qwen_image_tool.zig").entry,
    @import("../engines/qwen_image_tool.zig").turbo_entry,
    @import("../engines/minimax_h3_tool.zig").entry,
    @import("../engines/kandinsky6_tool.zig").entry,
} else [_]Entry{}) ++ [_]Entry{
    @import("../engines/openai_server.zig").entry,
    @import("../engines/subframe.zig").entry,
};

/// Whether the tool can serve `cap`: its configured capabilities, else its engine's, else its kind's plain one (text to
/// image, text to video, text to speech, speech to text, chat completion, typed decision, image to 3D); always within
/// the tool's kind.
pub fn supports(cfg: *const ToolConfig, cap: Capability) bool {
    if (cap.kind() != cfg.kind) return false;
    const base: []const Capability = if (cfg.capabilities.len > 0) cfg.capabilities else if (find(cfg.engine)) |e| e.capabilities else &.{ .text_to_image, .text_to_video, .text_to_speech, .speech_to_text, .chat_completion, .typed_decision, .image_to_3d };
    return std.mem.indexOfScalar(Capability, base, cap) != null;
}

/// The tool's capabilities (see `supports`), allocated in `a`.
pub fn capabilityList(a: std.mem.Allocator, cfg: *const ToolConfig) ![]const Capability {
    var list: std.ArrayList(Capability) = .empty;
    for (std.enums.values(Capability)) |c| if (supports(cfg, c)) try list.append(a, c);
    return list.items;
}

/// Narrows each tool's capabilities to what its weights can do (the engine's `available`), once at start: an engine
/// capability whose optional weights are missing or stale is dropped, even when the config lists it, so `/v1/models`,
/// `/v1/capabilities` and the request checks never offer it.
pub fn resolve(io: std.Io, a: std.mem.Allocator, tools: []ToolConfig) !void {
    for (tools) |*t| {
        const e = find(t.engine) orelse continue;
        const f = e.available orelse continue;
        const declared = try capabilityList(a, t);
        var kept: std.ArrayList(Capability) = .empty;
        for (declared) |c| if (f(io, t, c)) try kept.append(a, c) else std.log.info("tool '{s}': {s} is not available with its weights (see its engine's docs)", .{ t.id, @tagName(c) });
        t.capabilities = kept.items;
    }
}

/// Whether each tool's engine takes its config (`Entry.validate`) within `budget`, the bytes the daemon may book (0:
/// unknown); the first refusal is written to `why`.
pub fn validate(tools: []const ToolConfig, budget: u64, why: *std.Io.Writer) bool {
    for (tools) |*t| {
        const e = find(t.engine) orelse continue;
        const f = e.validate orelse continue;
        if (!f(t, budget, why)) return false;
    }
    return true;
}

/// Whether the tool takes `req`: for speech its options (`checkSpeech`), then its engine's `Entry.check`, then the
/// size grid (`checkSize`). A `cmd` tool has no engine check; `checkSize` still refuses an off-grid size before the
/// worker loads, using the tool's own `size_multiple` and limits rather than the generic multiple of 16.
pub fn check(cfg: *const ToolConfig, req: *const Request, why: *std.Io.Writer) bool {
    if (req.* == .video and !checkVideo(cfg, req.video, why)) return false;
    if (req.* == .speech and !checkSpeech(cfg, req.speech, why)) return false;
    if (req.* == .transcription and !checkTranscription(cfg, req.transcription, why)) return false;
    if (req.* == .asset3d and !checkAsset3d(cfg, req.asset3d, why)) return false;
    if (find(cfg.engine)) |e| if (e.check) |f| if (!f(cfg, req, why)) return false;
    return checkSize(cfg, req, why);
}

/// The tool's own width and height (`sizeLimits`), refused before a load. 0 x 0 is an edit or a video whose size the
/// model still chooses. An engine check that already refused (MiniMax H3's own message) is not replaced.
pub fn checkSize(cfg: *const ToolConfig, req: *const Request, why: *std.Io.Writer) bool {
    const lim = sizeLimits(cfg) orelse return true;
    const wh: ?[2]u32 = switch (req.*) {
        .image => |v| if (v.width == 0 and v.height == 0) null else .{ v.width, v.height },
        .video => |v| if (v.width == 0 and v.height == 0) null else .{ v.width, v.height },
        else => null,
    };
    const w, const h = wh orelse return true;
    const m: u32 = if (lim.multiple == 0) 1 else lim.multiple;
    const off = w < lim.min_width or h < lim.min_height or w > lim.max_width or h > lim.max_height or w % m != 0 or h % m != 0;
    const px = lim.max_pixels orelse 0;
    const too_many = px > 0 and @as(u64, w) * h > px;
    if (!off and !too_many) return true;
    if (too_many and !off) {
        why.print("model '{s}' takes at most {d} pixels (width x height), not {d}x{d}", .{ cfg.id, px, w, h }) catch {};
        return false;
    }
    why.print("model '{s}' takes sizes from {d}x{d} to {d}x{d} in multiples of {d}, not {d}x{d}", .{ cfg.id, lim.min_width, lim.min_height, lim.max_width, lim.max_height, m, w, h }) catch {};
    return false;
}

/// A transcription tool's own limits, from its options: `languages` (the ISO-639-1 codes it hears; absent: any), so a
/// language it does not know is refused before it loads, not heard as another. An empty language (detect it) is taken.
pub fn checkTranscription(cfg: *const ToolConfig, v: request.Transcription, why: *std.Io.Writer) bool {
    if (v.language.len == 0) return true;
    const list = optionList(cfg, "languages") orelse return true;
    if (listed(list, v.language)) return true;
    why.print("model '{s}' does not hear language '{s}'; its languages: ", .{ cfg.id, v.language }) catch {};
    printList(list, why);
    return false;
}

/// A speech tool's own limits, from its options, checked before it loads (so nothing is resampled or ignored quietly):
/// `max_input_chars` (at most 4096), `min_speed` and `max_speed` (1 and 1 for a model without a speed control),
/// `voices` (the ids it has; `default_voice` fills an empty voice, see `speechDefaults`), `presets` (the model-native
/// styles a request's `preset` may name; none listed: no preset is taken), and `stream` and `references` (true: the
/// tool streams its audio as it writes it, and takes voice references; absent: it does not).
pub fn checkSpeech(cfg: *const ToolConfig, v: request.Speech, why: *std.Io.Writer) bool {
    const max_chars = optionInt(cfg, "max_input_chars", 4096);
    if ((std.unicode.utf8CountCodepoints(v.input) catch v.input.len) > max_chars) {
        why.print("model '{s}' takes at most {d} characters of input", .{ cfg.id, max_chars }) catch {};
        return false;
    }
    const lo = optionFloat(cfg, "min_speed", 0.25);
    const hi = optionFloat(cfg, "max_speed", 4);
    if (!(v.speed >= lo and v.speed <= hi)) {
        if (lo == hi) why.print("model '{s}' takes only speed {d}", .{ cfg.id, lo }) catch {} else why.print("model '{s}' takes speed {d} to {d}", .{ cfg.id, lo, hi }) catch {};
        return false;
    }
    if (v.voice_references.len > 0 and !supports(cfg, .voice_clone)) {
        why.print("model '{s}' has no cloned voices", .{cfg.id}) catch {};
        return false;
    }
    if (v.voice.len > 0 and v.voice_references.len == 0) if (voices(cfg)) |list| if (!listed(list, v.voice)) {
        why.print("model '{s}' has no voice '{s}'; its voices: ", .{ cfg.id, v.voice }) catch {};
        printList(list, why);
        return false;
    };
    if (v.preset.len > 0) {
        const list = optionList(cfg, "presets") orelse &.{};
        if (!listed(list, v.preset)) {
            why.print("model '{s}' has no preset '{s}'; its presets: ", .{ cfg.id, v.preset }) catch {};
            if (list.len == 0) why.writeAll("none") catch {} else printList(list, why);
            return false;
        }
    }
    if (v.stream and !optionBool(cfg, "stream", false)) {
        why.print("model '{s}' does not stream its audio: leave stream unset for the whole reply", .{cfg.id}) catch {};
        return false;
    }
    if (v.references.len > 0 and !optionBool(cfg, "references", false)) {
        why.print("model '{s}' takes no voice references", .{cfg.id}) catch {};
        return false;
    }
    return true;
}

/// What a speech, transcription or 3D tool takes, for the model lists (`/v1/models`, MCP list_models); null fields
/// are not shown.
pub const AudioInfo = struct {
    voices: ?[]const std.json.Value = null,
    default_voice: ?[]const u8 = null,
    presets: ?[]const std.json.Value = null,
    speed: ?[2]f32 = null,
    max_input_chars: ?u64 = null,
    stream: ?bool = null,
    references: ?bool = null,
    instructions: ?bool = null,
    max_audio_s: ?u64 = null,
    languages: ?[]const std.json.Value = null,
    formats: ?[]const std.json.Value = null, // a 3D tool's asset formats
    input_modes: ?[]const std.json.Value = null,
    gaussians: ?Gaussians = null, // a splat model's counts
    audio: ?bool = null, // a video tool: whether it makes an audio track
    video: ?VideoLimits = null, // a video tool's declared limits, when no engine checks them
};

const ply_only = [_]std.json.Value{.{ .string = "ply" }};
const both_modes = [_]std.json.Value{ .{ .string = "synthetic" }, .{ .string = "real" } };

pub fn audioInfo(cfg: *const ToolConfig) AudioInfo {
    return switch (cfg.kind) {
        .speech => .{
            .voices = voices(cfg),
            .default_voice = if (optionString(cfg, "default_voice", "").len > 0) optionString(cfg, "default_voice", "") else null,
            .presets = optionList(cfg, "presets") orelse &.{},
            .speed = .{ optionFloat(cfg, "min_speed", 0.25), optionFloat(cfg, "max_speed", 4) },
            .max_input_chars = optionInt(cfg, "max_input_chars", 4096),
            .stream = optionBool(cfg, "stream", false),
            .references = optionBool(cfg, "references", false),
            .instructions = optionString(cfg, "instructions", "").len > 0,
        },
        .transcription => .{ .max_audio_s = @min(optionInt(cfg, "max_audio_s", 30 * 60), 30 * 60), .languages = optionList(cfg, "languages") },
        .video => if (videoLimits(cfg)) |l| .{ .audio = optionBool(cfg, "audio", true), .video = l } else .{},
        .asset3d => .{ .formats = optionList(cfg, "formats") orelse &ply_only, .input_modes = optionList(cfg, "input_modes") orelse &both_modes, .gaussians = gaussianRange(cfg) },
        else => .{},
    };
}

/// `v` with the tool's `default_voice` for an empty voice: the worker always gets the voice it will use.
pub fn speechDefaults(cfg: *const ToolConfig, v: request.Speech) request.Speech {
    var out = v;
    if (out.voice.len == 0 and out.clone.len == 0) out.voice = optionString(cfg, "default_voice", "");
    return out;
}

/// The longest `instructions` a speech request may carry, in characters.
pub const max_instructions_chars = 500;

/// `input` with a speech request's `instructions` (trimmed; blank: `input` as is) written in, in `a`, as the tool's
/// `instructions` option says: a template whose one `{s}` is the instructions, such as Drama 3's `"[{s}] "` (a
/// bracketed direction before the line). It goes after the input's leading white space and `<|...|>` tags (a speaker
/// tag stays first). Null with `why` written when the tool takes none, the instructions are longer than
/// `max_instructions_chars`, hold a control character, `<|` or a character of the template (which would end the
/// direction early), or the text with them is longer than `max_input_chars`.
pub fn speechInstructions(a: std.mem.Allocator, cfg: *const ToolConfig, input: []const u8, instructions: []const u8, why: *std.Io.Writer) ?[]const u8 {
    const said = std.mem.trim(u8, instructions, " \t\r\n");
    if (said.len == 0) return input;
    const template = optionString(cfg, "instructions", "");
    const hole = std.mem.indexOf(u8, template, "{s}") orelse {
        why.print("model '{s}' does not take instructions; send the text to speak as input", .{cfg.id}) catch {};
        return null;
    };
    if ((std.unicode.utf8CountCodepoints(said) catch said.len) > max_instructions_chars) {
        why.print("instructions take at most {d} characters", .{max_instructions_chars}) catch {};
        return null;
    }
    for (said) |c| if (c < 0x20 or c == 0x7f) {
        why.writeAll("instructions may not hold a line break or control character") catch {};
        return null;
    };
    if (std.mem.indexOf(u8, said, "<|") != null) {
        why.writeAll("instructions may not hold '<|' (the model's tag syntax)") catch {};
        return null;
    }
    const outside = [_][]const u8{ template[0..hole], template[hole + 3 ..] };
    for (outside) |part| for (part) |c| if (c != ' ' and std.mem.indexOfScalar(u8, said, c) != null) {
        why.print("instructions may not hold '{c}': model '{s}' writes them into the text as {s}", .{ c, cfg.id, template }) catch {};
        return null;
    };
    var at = input.len - std.mem.trimStart(u8, input, " \t\r\n").len;
    while (std.mem.startsWith(u8, input[at..], "<|")) {
        const end = std.mem.indexOfPos(u8, input, at + 2, "|>") orelse break;
        at = end + 2;
    }
    const out = std.mem.concat(a, u8, &.{ input[0..at], outside[0], said, outside[1], input[at..] }) catch {
        why.writeAll("out of memory") catch {};
        return null;
    };
    const max_chars = optionInt(cfg, "max_input_chars", 4096);
    if ((std.unicode.utf8CountCodepoints(out) catch out.len) > max_chars) {
        why.print("model '{s}' takes at most {d} characters of input, the instructions written in included", .{ cfg.id, max_chars }) catch {};
        return null;
    }
    return out;
}

fn listed(list: []const std.json.Value, s: []const u8) bool {
    for (list) |x| if (x == .string and std.mem.eql(u8, x.string, s)) return true;
    return false;
}

fn printList(list: []const std.json.Value, why: *std.Io.Writer) void {
    var first = true;
    for (list) |x| if (x == .string) {
        why.print("{s}{s}", .{ if (first) "" else ", ", x.string }) catch {};
        first = false;
    };
}

/// Whether a video tool's limits leave it something to serve, naming the first option that does not.
fn checkVideoLimits(t: *const ToolConfig, l: VideoLimits, why: *std.Io.Writer) bool {
    if (hasOption(t, "max_seconds") and optionInt(t, "max_seconds", 0) == 0) {
        why.print("tool '{s}': max_seconds must be a whole number of seconds, at least 1", .{t.id}) catch {};
        return false;
    }
    if (l.max_side < l.min_side) {
        why.print("tool '{s}': max_side {d} leaves no side from {d} in multiples of {d} (size_multiple)", .{ t.id, optionInt(t, "max_side", 0), l.min_side, l.size_multiple }) catch {};
        return false;
    }
    if (!l.takes(l.min_side, l.min_side)) {
        why.print("tool '{s}': max_pixels {d} is below its smallest frame, {d}x{d}", .{ t.id, l.max_pixels.?, l.min_side, l.min_side }) catch {};
        return false;
    }
    if (l.fps) |list| {
        if (list.len == 0) {
            why.print("tool '{s}': fps lists no frame rate; leave it out for any from 1 to {d}", .{ t.id, api_limits.max_fps }) catch {};
            return false;
        }
        for (list) |x| if (x != .integer or x.integer < 1 or x.integer > api_limits.max_fps) {
            why.print("tool '{s}': fps lists frame rates, whole numbers from 1 to {d}", .{ t.id, api_limits.max_fps }) catch {};
            return false;
        };
    }
    const ds = optionString(t, "default_size", "");
    const wh = declaredSize(t);
    if (ds.len == 0 and wh == null) return true;
    if (wh) |d| if (d[0] == l.default_size[0] and d[1] == l.default_size[1]) return true;
    if (ds.len > 0) {
        why.print("tool '{s}': default_size '{s}' is not a size it takes", .{ t.id, ds }) catch {};
    } else why.print("tool '{s}': default_width x default_height {d}x{d} is not a size it takes", .{ t.id, wh.?[0], wh.?[1] }) catch {};
    return false;
}

/// Whether each configured default (`Config.defaults`) names a tool that has its capability; the first that does not
/// is written to `why`.
pub fn checkDefaults(c: *const config.Config, why: *std.Io.Writer) bool {
    for (c.tools) |*t| if (t.kind == .asset3d) if (gaussianRange(t)) |g| {
        if (g.min > g.max or (g.default != null and (g.default.? < g.min or g.default.? > g.max or g.default.? % g.multiple != 0))) {
            why.print("tool '{s}': min_gaussians must be at most max_gaussians, and default_gaussians within them", .{t.id}) catch {};
            return false;
        }
        if (hasOption(t, "working_bytes_by_gaussians") and asset3dWorking(t, .{ .image = "", .num_gaussians = std.math.cast(u32, g.max) orelse std.math.maxInt(u32) }) == null) {
            why.print("tool '{s}': max_gaussians {d} is past its largest measured working_bytes_by_gaussians bucket; offer only what was measured", .{ t.id, g.max }) catch {};
            return false;
        }
    };
    for (c.tools) |*t| {
        if (t.kind != .speech) continue;
        const dv = optionString(t, "default_voice", "");
        if (dv.len > 0) if (voices(t)) |list| if (!listed(list, dv)) {
            why.print("tool '{s}': default_voice '{s}' is not one of its voices", .{ t.id, dv }) catch {};
            return false;
        };
        if (optionInt(t, "max_input_chars", 4096) > 4096 or optionFloat(t, "min_speed", 0.25) > optionFloat(t, "max_speed", 4)) {
            why.print("tool '{s}': max_input_chars must be at most 4096 and min_speed at most max_speed", .{t.id}) catch {};
            return false;
        }
        const given = if (t.options) |o| (if (o == .object) o.object.get("instructions") else null) else null;
        if (given) |g| if (g != .string or std.mem.count(u8, g.string, "{s}") != 1) {
            why.print("tool '{s}': instructions must be a template with one {{s}}, such as \"[{{s}}] \"", .{t.id}) catch {};
            return false;
        };
    }
    for (c.tools) |*t| if (videoLimits(t)) |l| if (!checkVideoLimits(t, l, why)) return false;
    for (std.enums.values(Capability)) |cap| {
        const id = c.defaults.get(cap) orelse continue;
        const t = c.tool(id) orelse {
            why.print("defaults.{s} names '{s}', which is not a configured tool", .{ @tagName(cap), id }) catch {};
            return false;
        };
        if (!supports(t, cap)) {
            why.print("defaults.{s} names '{s}', which cannot do {s}", .{ @tagName(cap), id, @tagName(cap) }) catch {};
            return false;
        }
    }
    return true;
}

test "defaults must name a tool that has the capability" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const tools =
        \\"tools": [{"id": "img", "kind": "image", "engine": "testpattern", "capabilities": ["text_to_image"]},
        \\          {"id": "vid", "kind": "video", "engine": "testpattern"}]
    ;
    var buf: [256]u8 = undefined;
    var why: std.Io.Writer = .fixed(&buf);
    try std.testing.expect(checkDefaults(&try config.parse(arena.allocator(), "{\"defaults\": {\"text_to_image\": \"img\", \"image_to_video\": \"vid\"}," ++ tools ++ "}"), &why));
    try std.testing.expect(!checkDefaults(&try config.parse(arena.allocator(), "{\"defaults\": {\"image_edit\": \"img\"}," ++ tools ++ "}"), &why));
    try std.testing.expectEqualStrings("defaults.image_edit names 'img', which cannot do image_edit", why.buffered());
    why = .fixed(&buf);
    try std.testing.expect(!checkDefaults(&try config.parse(arena.allocator(), "{\"defaults\": {\"text_to_image\": \"vid\"}," ++ tools ++ "}"), &why));
    why = .fixed(&buf);
    try std.testing.expect(!checkDefaults(&try config.parse(arena.allocator(), "{\"defaults\": {\"text_to_image\": \"nope\"}," ++ tools ++ "}"), &why));
    try std.testing.expectEqualStrings("defaults.text_to_image names 'nope', which is not a configured tool", why.buffered());
}

pub fn find(name: []const u8) ?*const Entry {
    for (&entries) |*e| if (std.mem.eql(u8, e.name, name)) return e;
    return null;
}

/// A u64 option from the tool's `options` object, else `default`.
pub fn optionInt(cfg: *const ToolConfig, key: []const u8, default: u64) u64 {
    const opts = cfg.options orelse return default;
    if (opts != .object) return default;
    const v = opts.object.get(key) orelse return default;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default,
        else => default,
    };
}

/// A speech tool's `voices` option (voice ids), else null.
pub fn voices(cfg: *const ToolConfig) ?[]const std.json.Value {
    return optionList(cfg, "voices");
}

/// Whether the tool lists `voice` among its `voices`. A tool that lists none takes any voice, but is never chosen by one.
pub fn hasVoice(cfg: *const ToolConfig, voice: []const u8) bool {
    return listed(voices(cfg) orelse return false, voice);
}

/// An array option from the tool's `options` object, else null.
pub fn optionList(cfg: *const ToolConfig, key: []const u8) ?[]const std.json.Value {
    const opts = cfg.options orelse return null;
    if (opts != .object) return null;
    const v = opts.object.get(key) orelse return null;
    return if (v == .array) v.array.items else null;
}

/// A number option from the tool's `options` object, else `default`.
pub fn optionFloat(cfg: *const ToolConfig, key: []const u8, default: f32) f32 {
    const opts = cfg.options orelse return default;
    if (opts != .object) return default;
    const v = opts.object.get(key) orelse return default;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => default,
    };
}

test "a speech tool's voices are checked before it loads; cmd tools get their kind's plain capability" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "tts", "kind": "speech", "cmd": ["x"], "options": {"voices": ["a", "b"]}},
        \\           {"id": "stt", "kind": "transcription", "cmd": ["y"]}]}
    );
    const tts = c.tool("tts").?;
    try std.testing.expect(supports(tts, .text_to_speech));
    try std.testing.expect(!supports(tts, .speech_to_text));
    try std.testing.expect(supports(c.tool("stt").?, .speech_to_text));
    try std.testing.expect(!supports(c.tool("stt").?, .text_to_image));
    var buf: [256]u8 = undefined;
    var why: std.Io.Writer = .fixed(&buf);
    try std.testing.expect(check(tts, &.{ .speech = .{ .input = "hi", .voice = "b" } }, &why));
    try std.testing.expect(check(tts, &.{ .speech = .{ .input = "hi" } }, &why));
    try std.testing.expect(!check(tts, &.{ .speech = .{ .input = "hi", .voice = "c" } }, &why));
    try std.testing.expectEqualStrings("model 'tts' has no voice 'c'; its voices: a, b", why.buffered());
    try std.testing.expect(hasVoice(tts, "a") and !hasVoice(tts, "c") and !hasVoice(c.tool("stt").?, "a"));

    const k = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "kitten", "kind": "speech", "cmd": ["x"], "options": {"voices": ["Bruno", "Rosie"], "default_voice": "Bruno",
        \\  "max_input_chars": 10, "min_speed": 1, "max_speed": 1, "presets": ["stable", "expressive"]}}]}
    );
    const kt = k.tool("kitten").?;
    const refusals = [_]struct { v: request.Speech, msg: []const u8 }{
        .{ .v = .{ .input = "eleven char" }, .msg = "model 'kitten' takes at most 10 characters of input" },
        .{ .v = .{ .input = "hi", .speed = 1.5 }, .msg = "model 'kitten' takes only speed 1" },
        .{ .v = .{ .input = "hi", .preset = "whisper" }, .msg = "model 'kitten' has no preset 'whisper'; its presets: stable, expressive" },
    };
    for (refusals) |r| {
        why = .fixed(&buf);
        try std.testing.expect(!check(kt, &.{ .speech = r.v }, &why));
        try std.testing.expectEqualStrings(r.msg, why.buffered());
    }
    try std.testing.expect(check(kt, &.{ .speech = .{ .input = "ten chars!", .preset = "expressive" } }, &why));
    try std.testing.expectEqualStrings("Bruno", speechDefaults(kt, .{ .input = "hi" }).voice);
    try std.testing.expectEqualStrings("Rosie", speechDefaults(kt, .{ .input = "hi", .voice = "Rosie" }).voice);
    why = .fixed(&buf);
    try std.testing.expect(!check(tts, &.{ .speech = .{ .input = "hi", .preset = "stable" } }, &why));
    try std.testing.expectEqualStrings("model 'tts' has no preset 'stable'; its presets: none", why.buffered());
    why = .fixed(&buf);
    try std.testing.expect(checkDefaults(&k, &why));
    const bad = try config.parse(arena.allocator(), "{\"tools\": [{\"id\": \"t\", \"kind\": \"speech\", \"cmd\": [\"x\"], \"options\": {\"voices\": [\"a\"], \"default_voice\": \"b\"}}]}");
    try std.testing.expect(!checkDefaults(&bad, &why));
    try std.testing.expectEqualStrings("tool 't': default_voice 'b' is not one of its voices", why.buffered());
}

test "a cmd video tool whose limits leave nothing to serve is refused at startup, naming the option" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var buf: [256]u8 = undefined;
    const cases = [_][2][]const u8{
        .{ "\"max_side\": 256, \"size_multiple\": 24", "tool 'v': max_side 256 leaves no side from 288 in multiples of 48 (size_multiple)" },
        .{ "\"max_pixels\": 1000", "tool 'v': max_pixels 1000 is below its smallest frame, 256x256" },
        .{ "\"max_seconds\": 0", "tool 'v': max_seconds must be a whole number of seconds, at least 1" },
        .{ "\"fps\": []", "tool 'v': fps lists no frame rate; leave it out for any from 1 to 30" },
        .{ "\"fps\": [24, 0]", "tool 'v': fps lists frame rates, whole numbers from 1 to 30" },
        .{ "\"max_side\": 1280, \"default_size\": \"2048x1152\"", "tool 'v': default_size '2048x1152' is not a size it takes" },
        .{ "\"max_side\": 1280, \"default_width\": 2048, \"default_height\": 1152", "tool 'v': default_width x default_height 2048x1152 is not a size it takes" },
    };
    for (cases) |case| {
        const text = try std.fmt.allocPrint(arena.allocator(), "{{\"tools\": [{{\"id\": \"v\", \"kind\": \"video\", \"cmd\": [\"x\"], \"options\": {{{s}}}}}]}}", .{case[0]});
        var why: std.Io.Writer = .fixed(&buf);
        try std.testing.expect(!checkDefaults(&try config.parse(arena.allocator(), text), &why));
        try std.testing.expectEqualStrings(case[1], why.buffered());
    }
    var why: std.Io.Writer = .fixed(&buf);
    try std.testing.expect(checkDefaults(&try config.parse(arena.allocator(), "{\"tools\": [{\"id\": \"v\", \"kind\": \"video\", \"cmd\": [\"x\"], \"options\": {\"max_pixels\": 901120, \"max_side\": 1280, \"size_multiple\": 32, \"default_size\": \"1280x704\", \"fps\": [24]}}]}"), &why));
}

test "a cmd video tool's declared limits and audio: filled, listed and refused before it loads" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "wan", "kind": "video", "cmd": ["x"], "options": {"max_pixels": 901120, "max_side": 1280, "size_multiple": 32,
        \\  "default_size": "1280x704", "max_seconds": 5, "fps": [24], "audio": false}},
        \\           {"id": "any", "kind": "video", "cmd": ["y"]}]}
    );
    const wan = c.tool("wan").?;
    var r: Request = .{ .video = .{ .prompt = "a" } };
    fill(wan, &r);
    try std.testing.expectEqual(@as(u32, 1280), r.video.width);
    try std.testing.expectEqual(@as(u32, 704), r.video.height);
    try std.testing.expectEqual(false, r.video.audio.?);
    var buf: [256]u8 = undefined;
    var why: std.Io.Writer = .fixed(&buf);
    try std.testing.expect(check(wan, &r, &why));
    try std.testing.expect(check(wan, &.{ .video = .{ .prompt = "a", .width = 704, .height = 1280, .seconds = 5, .fps = 24, .audio = false } }, &why));
    const refusals = [_]struct { v: request.Video, msg: []const u8 }{
        .{ .v = .{ .prompt = "a", .width = 1344, .height = 768 }, .msg = "model 'wan' takes sizes in multiples of 32, 256 to 1280 a side, up to 901120 pixels (omit size for 1280x704)" },
        .{ .v = .{ .prompt = "a", .width = 1280, .height = 704, .seconds = 8 }, .msg = "model 'wan' takes clips up to 5 seconds" },
        .{ .v = .{ .prompt = "a", .width = 1280, .height = 704, .fps = 16 }, .msg = "model 'wan' takes fps 24" },
        .{ .v = .{ .prompt = "a", .width = 1280, .height = 704, .audio = true }, .msg = "model 'wan' makes no audio: omit audio or send false" },
    };
    for (refusals) |x| {
        why = .fixed(&buf);
        try std.testing.expect(!check(wan, &.{ .video = x.v }, &why));
        try std.testing.expectEqualStrings(x.msg, why.buffered());
    }
    try std.testing.expectEqual(false, audioInfo(wan).audio.?);
    try std.testing.expectEqual(@as(u32, 5), audioInfo(wan).video.?.max_seconds);

    const any = c.tool("any").?;
    var d: Request = .{ .video = .{ .prompt = "a" } };
    fill(any, &d);
    try std.testing.expectEqual(default_video_size[0], d.video.width);
    try std.testing.expectEqual(true, d.video.audio.?);
    try std.testing.expect(check(any, &.{ .video = .{ .prompt = "a", .width = 1920, .height = 1088, .seconds = 20, .fps = 30, .audio = true } }, &why));
}

test "a cmd video tool's defaults are what its limits and the API take; the listing says the same" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "small", "kind": "video", "cmd": ["x"], "options": {"max_side": 320}},
        \\           {"id": "short", "kind": "video", "cmd": ["x"], "options": {"max_seconds": 3, "fps": [16]}},
        \\           {"id": "grid", "kind": "video", "cmd": ["x"], "options": {"size_multiple": 24, "max_side": 1000}},
        \\           {"id": "far", "kind": "video", "cmd": ["x"], "options": {"max_side": 4096, "max_seconds": 60, "default_size": "2080x256"}}]}
    );
    const Case = struct { id: []const u8, size: [2]u32, seconds: u32, fps: u32, grid: u32 };
    for ([_]Case{
        .{ .id = "small", .size = .{ 320, 256 }, .seconds = 5, .fps = 24, .grid = 16 },
        .{ .id = "short", .size = .{ 1344, 768 }, .seconds = 3, .fps = 16, .grid = 16 },
        .{ .id = "grid", .size = .{ 960, 528 }, .seconds = 5, .fps = 24, .grid = 48 },
        .{ .id = "far", .size = .{ 1344, 768 }, .seconds = 5, .fps = 24, .grid = 16 },
    }) |k| {
        const cfg = c.tool(k.id).?;
        var r: Request = .{ .video = .{ .prompt = "a" } };
        fill(cfg, &r);
        std.testing.expectEqual(k.size, [2]u32{ r.video.width, r.video.height }) catch |err| {
            std.debug.print("{s}: {d}x{d}\n", .{ k.id, r.video.width, r.video.height });
            return err;
        };
        try std.testing.expectEqual(k.seconds, r.video.seconds);
        try std.testing.expectEqual(k.fps, r.video.fps);
        var why_api: []const u8 = "";
        try request.validate(r, .{}, &why_api);
        var buf: [256]u8 = undefined;
        var why: std.Io.Writer = .fixed(&buf);
        try std.testing.expect(check(cfg, &r, &why));
        const l = audioInfo(cfg).video.?;
        try std.testing.expectEqual(k.grid, l.size_multiple);
        try std.testing.expectEqual(k.size, l.default_size);
        try std.testing.expect(l.max_side <= 2048 and l.max_seconds <= 20);
    }
    var buf: [256]u8 = undefined;
    var why: std.Io.Writer = .fixed(&buf);
    try std.testing.expect(!check(c.tool("grid").?, &.{ .video = .{ .prompt = "a", .width = 720, .height = 504, .seconds = 1, .fps = 24 } }, &why)); // on the 24 grid, off the API's 16
}

test "a compiled-in engine keeps its own audio: the generic audio option is for cmd workers" {
    if (find("minimax_h3") == null) return error.SkipZigTest; // Linux-only CUDA engine
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "h3", "kind": "video", "engine": "minimax_h3", "options": {"audio": false}}]}
    );
    const h3 = c.tool("h3").?;
    var r: Request = .{ .video = .{ .prompt = "a" } };
    fill(h3, &r);
    try std.testing.expect(r.video.audio orelse true);
    r.video.audio = true;
    var buf: [256]u8 = undefined;
    var why: std.Io.Writer = .fixed(&buf);
    try std.testing.expect(check(h3, &r, &why));
    try std.testing.expectEqual(@as(?bool, null), audioInfo(h3).audio);
}

test "a transcription model's declared languages: listed, and a language outside them refused before it loads" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "ears", "kind": "transcription", "cmd": ["x"], "options": {"languages": ["en", "de"]}},
        \\           {"id": "any", "kind": "transcription", "cmd": ["x"]}]}
    );
    const ears = c.tool("ears").?;
    try std.testing.expectEqual(@as(usize, 2), audioInfo(ears).languages.?.len);
    try std.testing.expect(audioInfo(c.tool("any").?).languages == null);
    var buf: [256]u8 = undefined;
    var why: std.Io.Writer = .fixed(&buf);
    for ([_][]const u8{ "", "en", "de" }) |l| try std.testing.expect(check(ears, &.{ .transcription = .{ .audio = "a.wav", .language = l } }, &why));
    try std.testing.expect(check(c.tool("any").?, &.{ .transcription = .{ .audio = "a.wav", .language = "ja" } }, &why));
    try std.testing.expect(!check(ears, &.{ .transcription = .{ .audio = "a.wav", .language = "ja" } }, &why));
    try std.testing.expectEqualStrings("model 'ears' does not hear language 'ja'; its languages: en, de", why.buffered());
}

/// A boolean option from the tool's `options` object, else `default`.
pub fn optionBool(cfg: *const ToolConfig, key: []const u8, default: bool) bool {
    const opts = cfg.options orelse return default;
    if (opts != .object) return default;
    const v = opts.object.get(key) orelse return default;
    return if (v == .bool) v.bool else default;
}

/// Why a tool gated by a `qualification` file may not run on this machine, written in `buf`; null when it may (no gate,
/// or the file holds `"qualified": true`). The file is the verdict of the model's qualify script on this host's GPU.
pub fn unqualified(io: std.Io, a: std.mem.Allocator, cfg: *const ToolConfig, buf: []u8) ?[]const u8 {
    const path = cfg.qualification;
    if (path.len == 0) return null;
    const problem: []const u8 = if (std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20))) |text| blk: {
        const Verdict = struct { qualified: bool = false };
        const v = std.json.parseFromSliceLeaky(Verdict, a, text, .{ .ignore_unknown_fields = true }) catch break :blk "does not say \"qualified\": true";
        if (v.qualified) return null;
        break :blk "does not say \"qualified\": true";
    } else |_| "does not exist";
    return std.fmt.bufPrint(buf, "model '{s}' is not GPU-qualified on this host: {s} {s}; an operator runs the model's qualify script on this machine first", .{ cfg.id, path, problem }) catch "the model is not GPU-qualified on this host";
}

/// Why the last `load` or `generate` in this worker failed, in words (an engine sets it with `explain`; the worker
/// sends it in its failure reply and clears it). Workers are single-threaded.
var explained_buf: [512]u8 = undefined;
var explained_len: usize = 0;

pub fn explain(comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(&explained_buf, fmt, args) catch {
        explained_len = explained_buf.len; // cut at the buffer's end
        return;
    };
    explained_len = s.len;
}

/// The reason `explain` recorded ("" for none), cleared for the next call.
pub fn explained() []const u8 {
    defer explained_len = 0;
    return explained_buf[0..explained_len];
}

/// A string option from the tool's `options` object, else `default`.
pub fn optionString(cfg: *const ToolConfig, key: []const u8, default: []const u8) []const u8 {
    const opts = cfg.options orelse return default;
    if (opts != .object) return default;
    const v = opts.object.get(key) orelse return default;
    return if (v == .string) v.string else default;
}

test "a qualification file gates a tool until it says qualified" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const path = "/tmp/localrouter-unit-qualification-chat.json";
    const c = try config.parse(a,
        \\{"gpu_lock": "/var/lock/gpu.lock", "tools": [
        \\  {"id": "gated", "kind": "chat", "engine": "openai_server", "qualification": "/tmp/localrouter-unit-qualification-chat.json"},
        \\  {"id": "plain", "kind": "chat", "cmd": ["y"]}]}
    );
    try std.testing.expectEqualStrings("/var/lock/gpu.lock", c.gpu_lock);
    const gated = c.tool("gated").?;
    var buf: [512]u8 = undefined;
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    try std.testing.expectEqualStrings("model 'gated' is not GPU-qualified on this host: " ++ path ++ " does not exist; an operator runs the model's qualify script on this machine first", unqualified(io, a, gated, &buf).?);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "{\"qualified\": false}" });
    try std.testing.expect(std.mem.indexOf(u8, unqualified(io, a, gated, &buf).?, path ++ " does not say \"qualified\": true") != null);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "not json" });
    try std.testing.expect(unqualified(io, a, gated, &buf) != null);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "{\"qualified\": true, \"host\": \"gb10\"}" });
    try std.testing.expect(unqualified(io, a, gated, &buf) == null);
    try std.testing.expect(unqualified(io, a, c.tool("plain").?, &buf) == null);
    try std.testing.expect(supports(gated, .chat_completion));
    try std.testing.expect(supports(c.tool("plain").?, .chat_completion)); // a `cmd` chat tool: its kind's capability
    try std.testing.expect(!supports(gated, .text_to_image));
    explain("the GPU lock {s} is held by another job", .{"/x"});
    try std.testing.expectEqualStrings("the GPU lock /x is held by another job", explained());
    try std.testing.expectEqualStrings("", explained());
}

test "stream and references need the speech tool to offer them" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "gated", "kind": "speech", "cmd": ["x"], "options": {"stream": true}},
        \\           {"id": "plain", "kind": "speech", "cmd": ["y"]}]}
    );
    const gated = c.tool("gated").?;
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expect(check(gated, &.{ .speech = .{ .input = "hi", .stream = true } }, &w));
    try std.testing.expect(!check(c.tool("plain").?, &.{ .speech = .{ .input = "hi", .stream = true } }, &w));
    try std.testing.expectEqualStrings("model 'plain' does not stream its audio: leave stream unset for the whole reply", w.buffered());
    w = .fixed(&buf);
    try std.testing.expect(!check(gated, &.{ .speech = .{ .input = "hi", .references = "references.json" } }, &w));
    try std.testing.expectEqualStrings("model 'gated' takes no voice references", w.buffered());
    try std.testing.expectEqual(@as(?bool, true), audioInfo(gated).stream);
    try std.testing.expectEqual(@as(?bool, false), audioInfo(c.tool("plain").?).references);
}

test "a video request without a size gets the tool's default_width x default_height, else the shared default" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "own", "kind": "video", "cmd": ["x"], "options": {"default_width": 512, "default_height": 288}},
        \\           {"id": "half", "kind": "video", "cmd": ["x"], "options": {"default_width": 512}},
        \\           {"id": "plain", "kind": "video", "cmd": ["y"]}]}
    );
    var r: Request = .{ .video = .{ .prompt = "waves" } };
    fill(c.tool("own").?, &r);
    try std.testing.expectEqual([2]u32{ 512, 288 }, [2]u32{ r.video.width, r.video.height });
    r = .{ .video = .{ .prompt = "waves" } };
    fill(c.tool("half").?, &r);
    try std.testing.expectEqual(default_video_size, [2]u32{ r.video.width, r.video.height });
    r = .{ .video = .{ .prompt = "waves", .width = 768, .height = 448 } };
    fill(c.tool("own").?, &r);
    try std.testing.expectEqual([2]u32{ 768, 448 }, [2]u32{ r.video.width, r.video.height });
    r = .{ .video = .{ .prompt = "waves" } };
    fill(c.tool("plain").?, &r);
    try std.testing.expectEqual(default_video_size, [2]u32{ r.video.width, r.video.height });
}

test "size limits come from the tool's options, and size_snap lands on that grid" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [
        \\ {"id": "img", "kind": "image", "cmd": ["x"], "options": {"size_multiple": 32, "min_side": 256, "max_side": 2048}},
        \\ {"id": "say", "kind": "speech", "cmd": ["y"]}
        \\]}
    );
    const lim = sizeLimits(c.tool("img").?).?;
    try std.testing.expectEqual(@as(u32, 32), lim.multiple);
    try std.testing.expectEqual(@as(u32, 256), lim.min_width);
    try std.testing.expectEqual(@as(u32, 2048), lim.max_width);
    try std.testing.expect(sizeLimits(c.tool("say").?) == null);
    var r: Request = .{ .image = .{ .prompt = "a fox", .width = 1280, .height = 720 } };
    snapRequest(c.tool("img").?, &r);
    try std.testing.expectEqual([2]u32{ 1280, 704 }, [2]u32{ r.image.width, r.image.height });
    // a speech request is not a size; snapping it changes nothing
    var say: Request = .{ .speech = .{ .input = "hi" } };
    snapRequest(c.tool("say").?, &say);
    try std.testing.expectEqualStrings("hi", say.speech.input);
    var msg: [256]u8 = undefined;
    var why: std.Io.Writer = .fixed(&msg);
    const off: Request = .{ .image = .{ .prompt = "a fox", .width = 1280, .height = 720 } };
    try std.testing.expect(!check(c.tool("img").?, &off, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.buffered(), "multiples of 32") != null);
    try std.testing.expect(std.mem.indexOf(u8, why.buffered(), "not 1280x720") != null);
    try std.testing.expect(std.mem.indexOf(u8, why.buffered(), "multiples of 16") == null);
    why = .fixed(&msg);
    const on: Request = .{ .image = .{ .prompt = "a fox", .width = 1280, .height = 704 } };
    try std.testing.expect(check(c.tool("img").?, &on, &why));
    // Not a multiple of 16 either: still the tool's 32, not the generic rule.
    why = .fixed(&msg);
    const odd: Request = .{ .image = .{ .prompt = "a fox", .width = 1000, .height = 720 } };
    try std.testing.expect(!check(c.tool("img").?, &odd, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.buffered(), "multiples of 32") != null);
    try std.testing.expect(std.mem.indexOf(u8, why.buffered(), "multiples of 16") == null);
}

test "instructions are written into the text by a tool's template, after a leading tag; refused without one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try config.parse(a,
        \\{"tools": [{"id": "styled", "kind": "speech", "cmd": ["x"], "options": {"instructions": "[{s}] ", "max_input_chars": 26}},
        \\           {"id": "plain", "kind": "speech", "cmd": ["y"]}]}
    );
    const styled = c.tool("styled").?;
    const plain = c.tool("plain").?;
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expectEqualStrings("[calmly] Hello.", speechInstructions(a, styled, "Hello.", " calmly\n", &w).?);
    try std.testing.expectEqualStrings(" <|speaker:1|>[calmly] Hi.", speechInstructions(a, styled, " <|speaker:1|>Hi.", "calmly", &w).?);
    try std.testing.expectEqualStrings("Hi.", speechInstructions(a, plain, "Hi.", "  ", &w).?);
    try std.testing.expectEqual(@as(?bool, true), audioInfo(styled).instructions);
    try std.testing.expectEqual(@as(?bool, false), audioInfo(plain).instructions);
    const long: [max_instructions_chars + 1]u8 = @splat('x');
    const refusals = [_]struct { tool: *const ToolConfig, said: []const u8, msg: []const u8 }{
        .{ .tool = plain, .said = "calmly", .msg = "model 'plain' does not take instructions; send the text to speak as input" },
        .{ .tool = styled, .said = "calm] loud", .msg = "instructions may not hold ']': model 'styled' writes them into the text as [{s}] " },
        .{ .tool = styled, .said = "calm\nloud", .msg = "instructions may not hold a line break or control character" },
        .{ .tool = styled, .said = "a <|speaker:2|>", .msg = "instructions may not hold '<|' (the model's tag syntax)" },
        .{ .tool = styled, .said = &long, .msg = "instructions take at most 500 characters" },
        .{ .tool = styled, .said = "very very very slowly", .msg = "model 'styled' takes at most 26 characters of input, the instructions written in included" },
    };
    for (refusals) |r| {
        w = .fixed(&buf);
        try std.testing.expect(speechInstructions(a, r.tool, "Hello.", r.said, &w) == null);
        try std.testing.expectEqualStrings(r.msg, w.buffered());
    }
    w = .fixed(&buf);
    try std.testing.expect(checkDefaults(&c, &w));
    const bad = try config.parse(a, "{\"tools\": [{\"id\": \"t\", \"kind\": \"speech\", \"cmd\": [\"x\"], \"options\": {\"instructions\": \"[style] \"}}]}");
    try std.testing.expect(!checkDefaults(&bad, &w));
    try std.testing.expectEqualStrings("tool 't': instructions must be a template with one {s}, such as \"[{s}] \"", w.buffered());
}

test "a tool's licence is its config's, else its engine's, else none" {
    if (!@import("build_config").cuda_engines) return error.SkipZigTest; // the engines it names are Linux-only
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(),
        \\{"tools": [{"id": "own", "kind": "video", "engine": "minimax_h3", "license": {"name": "Custom", "commercial": false}},
        \\           {"id": "h3", "kind": "video", "engine": "minimax_h3"},
        \\           {"id": "turbo", "kind": "image", "engine": "qwen_image_turbo"},
        \\           {"id": "cmd", "kind": "speech", "cmd": ["x"]}]}
    );
    const own = license(c.tool("own").?).?;
    try std.testing.expectEqualStrings("Custom", own.name);
    try std.testing.expectEqual(@as(?bool, false), own.commercial);
    try std.testing.expectEqual(@as(usize, 0), own.excluded_regions.len);
    const h3 = license(c.tool("h3").?).?;
    try std.testing.expectEqualStrings("MiniMax H3 Community License Agreement", h3.name);
    try std.testing.expectEqual(@as(usize, 4), h3.excluded_regions.len);
    try std.testing.expect(h3.notice.len > 0);
    try std.testing.expectEqualStrings("Qwen Research License Agreement", license(c.tool("turbo").?).?.name);
    try std.testing.expect(license(c.tool("cmd").?) == null);
}

test "without the CUDA engines (macOS) the table has none of them, and a tool naming one finds no engine" {
    if (@import("build_config").cuda_engines) return error.SkipZigTest;
    for ([_][]const u8{ "qwen_image", "qwen_image_turbo", "minimax_h3", "kandinsky6" }) |name| try std.testing.expect(find(name) == null);
    try std.testing.expect(find("testpattern") != null and find("openai_server") != null);
}

test "resolve drops an engine capability its weights lack, even when the config lists it" {
    if (!@import("build_config").cuda_engines) return error.SkipZigTest; // qwen_image is Linux-only
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var tools = [_]ToolConfig{.{ .id = "edit-test", .kind = .image, .engine = "qwen_image", .weights = "/nonexistent/localrouter-edit-test", .capabilities = &.{ .text_to_image, .image_edit } }};
    try resolve(std.testing.io, arena.allocator(), &tools);
    try std.testing.expect(supports(&tools[0], .text_to_image));
    try std.testing.expect(!supports(&tools[0], .image_edit));
}
