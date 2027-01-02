//! `openai_server`: a worker that runs a model's own OpenAI-compatible HTTP server (TensorFold's `serve`, a llama.cpp
//! server, ...) on loopback and supervises it; the daemon proxies each request to it (`ProcessTool`). Load starts
//! `options.server` (`{port}`, `{id}` and `{weights}` substituted) in the worker's process group with its output in the
//! tool's log, and waits until `options.health` (default /health) answers 200; the load reply names the port. It takes
//! no GPU lock: the scheduler holds the host's for every LocalRouter model and admits by memory alone. Unload stops the
//! server (SIGTERM, then SIGKILL after `stop_timeout_s`). If the daemon dies, the worker takes the server with it.
//! Memory is the config's `resident_bytes` and `working_bytes`: the model's measured figures, not guessed here.
//! As a rank of a tensor-parallel group (the daemon sets LOCALROUTER_RANK, LOCALROUTER_WORLD and LOCALROUTER_MASTER,
//! `topology.zig`), `{rank}`, `{world}` and `{master}` are substituted too, in the command line, `options.env` and
//! `options.rank_env` (which only a rank gets: how the server is told its rank, e.g. TensorFold's
//! `{"TF_GLM_RANK": "{rank}", "TF_GLM_WORLD": "{world}", "NCCL_COMM_ID": "{master}:29583"}`). Rank 0 is ready when its
//! health path answers, which means every rank has joined; any other rank serves no HTTP, so it is ready once its server
//! has run `options.rank_start_ms` (default 1000) without exiting.

const std = @import("std");
const engine = @import("../engine/engine.zig");
const upstream = @import("../tool/upstream.zig");
const server_proc = @import("server_proc.zig");
const ToolConfig = @import("../config.zig").ToolConfig;
const Request = @import("../tool/request.zig").Request;

pub const entry: engine.Entry = .{ .name = "openai_server", .capabilities = &.{ .chat_completion, .typed_decision }, .needs = needs, .create = create };

fn needs(cfg: *const ToolConfig, _: *const Request) engine.Needs {
    return .{ .resident = cfg.resident_bytes, .working = cfg.working_bytes };
}

fn self(ptr: *anyopaque) *server_proc.Server {
    return @ptrCast(@alignCast(ptr));
}

fn load(ptr: *anyopaque) anyerror!u64 {
    const s = self(ptr);
    var arena: std.heap.ArenaAllocator = .init(s.env.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const template = engine.optionList(s.cfg, "server") orelse {
        engine.explain("options.server is required: the command line of the model's server", .{});
        return error.NoServerCommand;
    };
    const fixed = engine.optionInt(s.cfg, "port", 0);
    s.listen_port = if (fixed > 0 and fixed < 65536) @intCast(fixed) else try upstream.freePort();
    const port_text = try std.fmt.allocPrint(a, "{d}", .{s.listen_port});
    const argv = try a.alloc([]const u8, template.len);
    for (argv, template) |*d, v| {
        if (v != .string) {
            engine.explain("options.server must be a list of strings", .{});
            return error.BadServerCommand;
        }
        d.* = try substitute(a, v.string, port_text, s.cfg);
    }
    const rank = server_proc.rankOf(s.env.environ);
    var env = std.process.Environ.Map.init(a);
    if (s.env.environ) |parent| {
        var it = parent.iterator();
        while (it.next()) |kv| try env.put(kv.key_ptr.*, kv.value_ptr.*);
    }
    for ([_][]const u8{ "env", "rank_env" }) |key| {
        if (std.mem.eql(u8, key, "rank_env") and rank == null) break; // not a rank: no rank variables
        const extra = s.cfg.options.?.object.get(key) orelse continue;
        if (extra != .object) continue;
        var it = extra.object.iterator();
        while (it.next()) |kv| if (kv.value_ptr.* == .string) try env.put(kv.key_ptr.*, try substitute(a, kv.value_ptr.string, port_text, s.cfg));
    }
    try s.start(argv, &env, .{
        .health_path = engine.optionString(s.cfg, "health", "/health"),
        .stop_timeout_s = @intCast(engine.optionInt(s.cfg, "stop_timeout_s", 8)),
        .rank = rank,
        .rank_start_ms = engine.optionInt(s.cfg, "rank_start_ms", 1000),
    });
    return 0; // the scheduler keeps the config's resident_bytes, the measured figure
}

fn generate(_: *anyopaque, _: *const engine.Job, _: engine.Sink, _: std.mem.Allocator) anyerror!engine.Output {
    engine.explain("requests go to the model's server through the daemon, not the worker protocol", .{});
    return error.NotProxied;
}

fn port(ptr: *anyopaque) u16 {
    return self(ptr).listen_port;
}

/// Stops the server (SIGTERM, SIGKILL after `stop_timeout_s`) and frees the engine.
fn unload(ptr: *anyopaque) void {
    const s = self(ptr);
    s.stop();
    s.destroy();
}

fn create(env: engine.Env, cfg: *const ToolConfig) anyerror!engine.Engine {
    const s = try server_proc.Server.init(env, cfg);
    if (env.environ) |e| rank_vars = .{ e.get("LOCALROUTER_RANK") orelse "", e.get("LOCALROUTER_WORLD") orelse "", e.get("LOCALROUTER_MASTER") orelse "" };
    return .{ .ptr = s, .vtable = &.{ .load = load, .generate = generate, .unload = unload, .port = port } };
}

/// `arg` with `{port}`, `{id}` and `{weights}` replaced, and a rank's `{rank}`, `{world}` and `{master}` (from the
/// worker's environment; empty when it is not a rank).
fn substitute(a: std.mem.Allocator, arg: []const u8, port_text: []const u8, cfg: *const ToolConfig) ![]const u8 {
    return substituteIn(a, arg, port_text, cfg, rank_vars);
}

var rank_vars: [3][]const u8 = .{ "", "", "" }; // rank, world, master: set once by `create`, read on load

fn substituteIn(a: std.mem.Allocator, arg: []const u8, port_text: []const u8, cfg: *const ToolConfig, vars: [3][]const u8) ![]const u8 {
    return server_proc.substituteIn(a, arg, port_text, cfg, vars);
}

test "the server's command line gets its port, id and weights" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: ToolConfig = .{ .id = "qwen3.8-27b", .kind = .chat, .weights = "/data/hf" };
    try std.testing.expectEqualStrings("--port=8123", try substitute(a, "--port={port}", "8123", &cfg));
    try std.testing.expectEqualStrings("qwen3.8-27b@/data/hf", try substitute(a, "{id}@{weights}", "1", &cfg));
    try std.testing.expectEqualStrings("serve", try substitute(a, "serve", "1", &cfg));
    const vars = [3][]const u8{ "1", "2", "192.168.100.11" };
    try std.testing.expectEqualStrings("1/2@192.168.100.11:29583", try substituteIn(a, "{rank}/{world}@{master}:29583", "1", &cfg, vars));
    try std.testing.expectEqual(@as(u64, 7), needs(&.{ .id = "c", .kind = .chat, .resident_bytes = 7 }, &.{ .chat = .{ .body = "{}" } }).resident);
}
