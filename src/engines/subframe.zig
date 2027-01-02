//! `subframe`: a worker that runs a per-model SubFrame recipe (`subframe serve --manifest <subframe.toml>`) on loopback
//! and supervises it; the daemon proxies OpenAI chat requests to it (`ProcessTool`). Each tool names its own manifest,
//! binary, profile, spill directory and port, so recipes never share KV state or collide on a port. Load waits for
//! SubFrame's `/health` to answer 200; unload polls `/v1/load` until no request is active (drain), then sends SIGTERM
//! and waits `stop_timeout_s` before SIGKILL. Memory is the config's `resident_bytes` and `working_bytes`: SubFrame
//! books the model's measured figures, never guesses them here. Vision content parts and KV-cache/prefix-cache fields
//! pass through unchanged (SubFrame's HTTP ingress decides what it accepts; its prefix cache is per recipe). As a rank
//! of a tensor-parallel group, rank 0 runs `subframe serve` and ranks past 0 run `subframe worker`, with `{rank}`,
//! `{world}` and `{master}` substituted in `options.args`, `options.env` and `options.rank_env`.

const std = @import("std");
const engine = @import("../engine/engine.zig");
const upstream = @import("../tool/upstream.zig");
const server_proc = @import("server_proc.zig");
const ToolConfig = @import("../config.zig").ToolConfig;
const Request = @import("../tool/request.zig").Request;

pub const entry: engine.Entry = .{
    .name = "subframe",
    .capabilities = &.{.chat_completion},
    .needs = needs,
    .create = create,
    .validate = validate,
};

fn needs(cfg: *const ToolConfig, _: *const Request) engine.Needs {
    return .{ .resident = cfg.resident_bytes, .working = cfg.working_bytes };
}

/// Refuses a SubFrame tool that cannot be booked or launched: it needs a manifest and its measured resident bytes.
fn validate(cfg: *const ToolConfig, budget: u64, why: *std.Io.Writer) bool {
    if (engine.optionString(cfg, "manifest", "").len == 0) {
        why.print("tool '{s}': engine subframe needs options.manifest (the path to its subframe.toml)", .{cfg.id}) catch {};
        return false;
    }
    if (engine.optionString(cfg, "bin", "subframe").len == 0) {
        why.print("tool '{s}': engine subframe needs options.bin (the subframe binary), or leave it unset to use PATH", .{cfg.id}) catch {};
        return false;
    }
    if (cfg.resident_bytes == 0) {
        why.print("tool '{s}': engine subframe needs resident_bytes (the model's measured resident memory)", .{cfg.id}) catch {};
        return false;
    }
    if (budget > 0 and cfg.resident_bytes > budget) {
        why.print("tool '{s}': resident_bytes {d} MiB is more than the {d} MiB budget", .{ cfg.id, cfg.resident_bytes >> 20, budget >> 20 }) catch {};
        return false;
    }
    return true;
}

fn self(ptr: *anyopaque) *server_proc.Server {
    return @ptrCast(@alignCast(ptr));
}

/// Appends `--flag value` when the tool's options name `key` as a non-empty string.
fn appendString(list: *std.ArrayList([]const u8), a: std.mem.Allocator, cfg: *const ToolConfig, key: []const u8, flag: []const u8, port_text: []const u8, vars: [3][]const u8) !void {
    const v = engine.optionString(cfg, key, "");
    if (v.len == 0) return;
    try list.append(a, flag);
    try list.append(a, try server_proc.substituteIn(a, v, port_text, cfg, vars));
}

/// Appends `--flag value` when the tool's options name `key` as a positive integer.
fn appendInt(list: *std.ArrayList([]const u8), a: std.mem.Allocator, cfg: *const ToolConfig, key: []const u8, flag: []const u8) !void {
    const v = engine.optionInt(cfg, key, 0);
    if (v == 0) return;
    try list.append(a, flag);
    try list.append(a, try std.fmt.allocPrint(a, "{d}", .{v}));
}

/// Appends a boolean flag when the tool's options name `key` as true.
fn appendBool(list: *std.ArrayList([]const u8), a: std.mem.Allocator, cfg: *const ToolConfig, key: []const u8, flag: []const u8) !void {
    if (!engine.optionBool(cfg, key, false)) return;
    try list.append(a, flag);
}

/// The SubFrame command line for one tool: `serve` (rank 0 or no rank) or `worker` (rank past 0), with the manifest
/// and every recipe option the tool overrides. `port_text` is the loopback port `serve` listens on.
fn buildArgv(a: std.mem.Allocator, cfg: *const ToolConfig, port_text: []const u8, rank: ?u64, world: u64, master: []const u8) ![]const []const u8 {
    const manifest = engine.optionString(cfg, "manifest", "");
    if (manifest.len == 0) {
        engine.explain("options.manifest is required: the path to the model's subframe.toml", .{});
        return error.NoManifest;
    }
    const bin = engine.optionString(cfg, "bin", "subframe");
    if (bin.len == 0) {
        engine.explain("options.bin must not be empty", .{});
        return error.NoBinary;
    }
    const rank_text = if (rank) |r| try std.fmt.allocPrint(a, "{d}", .{r}) else "";
    const world_text = try std.fmt.allocPrint(a, "{d}", .{world});
    const vars = [3][]const u8{ rank_text, world_text, master };
    const worker = rank != null and rank.? > 0;
    var list: std.ArrayList([]const u8) = .empty;
    try list.append(a, bin);
    try list.append(a, if (worker) "worker" else "serve");
    try list.append(a, "--manifest");
    try list.append(a, manifest);
    if (worker) {
        const tp = if (engine.optionInt(cfg, "tp", 0) > 0) engine.optionInt(cfg, "tp", 0) else world;
        try list.append(a, "--tp");
        try list.append(a, try std.fmt.allocPrint(a, "{d}", .{tp}));
        try list.append(a, "--rank");
        try list.append(a, rank_text);
        var rendezvous = engine.optionString(cfg, "rendezvous", "");
        if (rendezvous.len == 0 and master.len > 0) rendezvous = "{master}:29500";
        if (rendezvous.len == 0) {
            engine.explain("options.rendezvous (or LOCALROUTER_MASTER) is required for rank {d}", .{rank.?});
            return error.NoRendezvous;
        }
        try list.append(a, "--rendezvous");
        try list.append(a, try server_proc.substituteIn(a, rendezvous, port_text, cfg, vars));
    } else {
        try list.append(a, "--host");
        try list.append(a, "127.0.0.1");
        try list.append(a, "--port");
        try list.append(a, port_text);
        try list.append(a, "--model-name");
        try list.append(a, cfg.id);
        const tp = engine.optionInt(cfg, "tp", 0);
        if (tp > 0) {
            try list.append(a, "--tp");
            try list.append(a, try std.fmt.allocPrint(a, "{d}", .{tp}));
        } else if (world > 1) {
            try list.append(a, "--tp");
            try list.append(a, world_text);
        }
        if (world > 1 and engine.optionBool(cfg, "external_workers", false)) {
            try list.append(a, "--external-workers");
            var rendezvous = engine.optionString(cfg, "rendezvous", "");
            if (rendezvous.len == 0 and master.len > 0) rendezvous = "0.0.0.0:29500";
            if (rendezvous.len > 0) {
                try list.append(a, "--rendezvous");
                try list.append(a, try server_proc.substituteIn(a, rendezvous, port_text, cfg, vars));
            }
        }
    }
    for ([_]struct { key: []const u8, flag: []const u8 }{
        .{ .key = "profile", .flag = "--profile" },
        .{ .key = "core", .flag = "--core" },
        .{ .key = "model", .flag = "--model" },
        .{ .key = "tokenizer", .flag = "--tokenizer" },
        .{ .key = "think_tags", .flag = "--think-tags" },
        .{ .key = "aux_dir", .flag = "--aux-dir" },
        .{ .key = "spill_dir", .flag = "--spill-dir" },
        .{ .key = "core_options_json", .flag = "--core-options-json" },
        .{ .key = "drafter", .flag = "--drafter" },
        .{ .key = "spec_mode", .flag = "--spec-mode" },
        .{ .key = "comm_transport", .flag = "--comm-transport" },
    }) |o| try appendString(&list, a, cfg, o.key, o.flag, port_text, vars);
    for ([_]struct { key: []const u8, flag: []const u8 }{
        .{ .key = "max_batch_size", .flag = "--max-batch-size" },
        .{ .key = "max_context_tokens", .flag = "--max-context-tokens" },
        .{ .key = "device", .flag = "--device" },
        .{ .key = "pp", .flag = "--pp" },
        .{ .key = "ep", .flag = "--ep" },
    }) |o| try appendInt(&list, a, cfg, o.key, o.flag);
    if (engine.optionList(cfg, "devices")) |devices| {
        var joined: std.ArrayList(u8) = .empty;
        for (devices, 0..) |v, i| {
            if (v != .integer or v.integer < 0) {
                engine.explain("options.devices must be a list of device indices", .{});
                return error.BadDevices;
            }
            if (i > 0) try joined.append(a, ',');
            try joined.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{v.integer}));
        }
        try list.append(a, "--devices");
        try list.append(a, joined.items);
    }
    for ([_]struct { key: []const u8, flag: []const u8 }{
        .{ .key = "deterministic", .flag = "--deterministic" },
        .{ .key = "allow_reload", .flag = "--allow-reload" },
        .{ .key = "allow_teacher_force", .flag = "--allow-teacher-force" },
    }) |o| try appendBool(&list, a, cfg, o.key, o.flag);
    if (!engine.optionBool(cfg, "prefix_cache", true)) try list.append(a, "--no-prefix-cache");
    if (engine.optionList(cfg, "args")) |extra| {
        for (extra) |v| {
            if (v != .string) {
                engine.explain("options.args must be a list of strings", .{});
                return error.BadArgs;
            }
            try list.append(a, try server_proc.substituteIn(a, v.string, port_text, cfg, vars));
        }
    }
    return list.items;
}

/// The drain path: `subframe worker` (rank past 0) serves no HTTP, so it has none to poll.
fn loadPath(cfg: *const ToolConfig, rank: ?u64) []const u8 {
    if (rank != null and rank.? > 0) return "";
    return engine.optionString(cfg, "load_path", "/v1/load");
}

fn load(ptr: *anyopaque) anyerror!u64 {
    const s = self(ptr);
    var arena: std.heap.ArenaAllocator = .init(s.env.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const manifest = engine.optionString(s.cfg, "manifest", "");
    if (manifest.len == 0) {
        engine.explain("options.manifest is required: the path to the model's subframe.toml", .{});
        return error.NoManifest;
    }
    std.Io.Dir.cwd().access(s.env.io, manifest, .{}) catch {
        engine.explain("subframe manifest not found: {s}", .{manifest});
        return error.ManifestNotFound;
    };
    const fixed = engine.optionInt(s.cfg, "port", 0);
    s.listen_port = if (fixed > 0 and fixed < 65536) @intCast(fixed) else try upstream.freePort();
    const port_text = try std.fmt.allocPrint(a, "{d}", .{s.listen_port});
    const rank = server_proc.rankOf(s.env.environ);
    const world = if (s.env.environ) |e| if (e.get("LOCALROUTER_WORLD")) |v| std.fmt.parseInt(u64, v, 10) catch 1 else 1 else 1;
    const master = if (s.env.environ) |e| e.get("LOCALROUTER_MASTER") orelse "" else "";
    const argv = try buildArgv(a, s.cfg, port_text, rank, world, master);
    var env = std.process.Environ.Map.init(a);
    if (s.env.environ) |parent| {
        var it = parent.iterator();
        while (it.next()) |kv| try env.put(kv.key_ptr.*, kv.value_ptr.*);
    }
    const rank_text = if (rank) |r| try std.fmt.allocPrint(a, "{d}", .{r}) else "";
    const world_text = try std.fmt.allocPrint(a, "{d}", .{world});
    const vars = [3][]const u8{ rank_text, world_text, master };
    for ([_][]const u8{ "env", "rank_env" }) |key| {
        if (std.mem.eql(u8, key, "rank_env") and rank == null) break; // not a rank: no rank variables
        const extra = s.cfg.options.?.object.get(key) orelse continue;
        if (extra != .object) continue;
        var it = extra.object.iterator();
        while (it.next()) |kv| if (kv.value_ptr.* == .string) try env.put(kv.key_ptr.*, try server_proc.substituteIn(a, kv.value_ptr.string, port_text, s.cfg, vars));
    }
    try s.start(argv, &env, .{
        .health_path = engine.optionString(s.cfg, "health", "/health"),
        .load_path = loadPath(s.cfg, rank),
        .drain_timeout_s = @intCast(engine.optionInt(s.cfg, "drain_timeout_s", 10)),
        .stop_timeout_s = @intCast(engine.optionInt(s.cfg, "stop_timeout_s", 30)),
        .rank = rank,
        .rank_start_ms = engine.optionInt(s.cfg, "rank_start_ms", 1000),
    });
    return 0; // the scheduler keeps the config's resident_bytes, the measured figure
}

fn generate(_: *anyopaque, _: *const engine.Job, _: engine.Sink, _: std.mem.Allocator) anyerror!engine.Output {
    engine.explain("requests go to the SubFrame server through the daemon, not the worker protocol", .{});
    return error.NotProxied;
}

fn port(ptr: *anyopaque) u16 {
    return self(ptr).listen_port;
}

fn unload(ptr: *anyopaque) void {
    const s = self(ptr);
    s.stop();
    s.destroy();
}

fn create(env: engine.Env, cfg: *const ToolConfig) anyerror!engine.Engine {
    const s = try server_proc.Server.init(env, cfg);
    return .{ .ptr = s, .vtable = &.{ .load = load, .generate = generate, .unload = unload, .port = port } };
}

test "the SubFrame command line names its manifest, port, model and recipe options" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const opts = try std.json.parseFromSlice(std.json.Value, a,
        \\{"manifest": "/recipes/qwen4/subframe.toml", "bin": "/opt/subframe", "profile": "/hw/m5.toml",
        \\ "spill_dir": "/kv/qwen4", "max_context_tokens": 32768, "prefix_cache": false,
        \\ "args": ["--allow-reload", "--extra={id}@{port}"]}
    , .{});
    const cfg: ToolConfig = .{ .id = "qwen4", .kind = .chat, .weights = "/models/q", .resident_bytes = 1 << 30, .options = opts.value };
    const argv = try buildArgv(a, &cfg, "8123", null, 1, "");
    const expected = [_][]const u8{
        "/opt/subframe",     "serve",          "--manifest",           "/recipes/qwen4/subframe.toml",
        "--host",            "127.0.0.1",      "--port",               "8123",
        "--model-name",      "qwen4",          "--profile",            "/hw/m5.toml",
        "--spill-dir",       "/kv/qwen4",      "--max-context-tokens", "32768",
        "--no-prefix-cache", "--allow-reload", "--extra=qwen4@8123",
    };
    try std.testing.expectEqual(expected.len, argv.len);
    for (expected, argv) |want, got| try std.testing.expectEqualStrings(want, got);
}

test "a rank past 0 runs subframe worker; rank 0 with external workers runs serve" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const opts = try std.json.parseFromSlice(std.json.Value, a, "{\"manifest\": \"/recipes/q/subframe.toml\"}", .{});
    const cfg: ToolConfig = .{ .id = "q", .kind = .chat, .resident_bytes = 1 << 30, .options = opts.value };
    const worker = try buildArgv(a, &cfg, "0", 1, 2, "203.0.113.10");
    const want_worker = [_][]const u8{ "subframe", "worker", "--manifest", "/recipes/q/subframe.toml", "--tp", "2", "--rank", "1", "--rendezvous", "203.0.113.10:29500" };
    try std.testing.expectEqual(want_worker.len, worker.len);
    for (want_worker, worker) |want, got| try std.testing.expectEqualStrings(want, got);
    const opts2 = try std.json.parseFromSlice(std.json.Value, a, "{\"manifest\": \"/recipes/q/subframe.toml\", \"external_workers\": true}", .{});
    const cfg2: ToolConfig = .{ .id = "q", .kind = .chat, .resident_bytes = 1 << 30, .options = opts2.value };
    const serve = try buildArgv(a, &cfg2, "19110", 0, 2, "203.0.113.10");
    const want_serve = [_][]const u8{ "subframe", "serve", "--manifest", "/recipes/q/subframe.toml", "--host", "127.0.0.1", "--port", "19110", "--model-name", "q", "--tp", "2", "--external-workers", "--rendezvous", "0.0.0.0:29500" };
    try std.testing.expectEqual(want_serve.len, serve.len);
    for (want_serve, serve) |want, got| try std.testing.expectEqualStrings(want, got);
}

test "validate refuses a SubFrame tool without a manifest or resident bytes" {
    var buf: [512]u8 = undefined;
    var why: std.Io.Writer = .fixed(&buf);
    const no_manifest: ToolConfig = .{ .id = "q", .kind = .chat, .resident_bytes = 1 << 30 };
    try std.testing.expect(!validate(&no_manifest, 0, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.buffered(), "options.manifest") != null);
    why = .fixed(&buf);
    const opts = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"manifest\": \"/recipes/q/subframe.toml\"}", .{});
    defer opts.deinit();
    const no_bytes: ToolConfig = .{ .id = "q", .kind = .chat, .options = opts.value };
    try std.testing.expect(!validate(&no_bytes, 0, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.buffered(), "resident_bytes") != null);
    why = .fixed(&buf);
    const ok: ToolConfig = .{ .id = "q", .kind = .chat, .resident_bytes = 1 << 30, .options = opts.value };
    try std.testing.expect(validate(&ok, 2 << 30, &why));
    try std.testing.expect(!validate(&ok, 1 << 20, &why));
    try std.testing.expectEqual(@as(u64, 1 << 30), needs(&ok, &.{ .chat = .{ .body = "{}" } }).resident);
}

test "a worker rank has no HTTP load path to drain" {
    const opts = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"manifest\": \"/recipes/q/subframe.toml\"}", .{});
    defer opts.deinit();
    const cfg: ToolConfig = .{ .id = "q", .kind = .chat, .resident_bytes = 1 << 30, .options = opts.value };
    try std.testing.expectEqualStrings("", loadPath(&cfg, 1));
    try std.testing.expectEqualStrings("/v1/load", loadPath(&cfg, 0));
    try std.testing.expectEqualStrings("/v1/load", loadPath(&cfg, null));
    const opts2 = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"manifest\": \"/recipes/q/subframe.toml\", \"load_path\": \"/custom/load\"}", .{});
    defer opts2.deinit();
    const cfg2: ToolConfig = .{ .id = "q", .kind = .chat, .resident_bytes = 1 << 30, .options = opts2.value };
    try std.testing.expectEqualStrings("/custom/load", loadPath(&cfg2, 0));
    try std.testing.expectEqualStrings("", loadPath(&cfg2, 2));
}
