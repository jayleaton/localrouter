//! Shared supervision of a model's own HTTP server on loopback: spawn, health-check, drain, stop.
//! Engines that run a server process (`openai_server`, `subframe`) build their command line and environment,
//! then hand them to `Server.start`; the daemon proxies requests to the port the load reply names (`ProcessTool`).

const std = @import("std");
const posix = std.posix;
const orphan = @import("../engine/orphan.zig");
const engine = @import("../engine/engine.zig");
const upstream = @import("../tool/upstream.zig");
const ToolConfig = @import("../config.zig").ToolConfig;

/// The running server's pid, for the SIGTERM handler (the daemon died: `orphan.arm`).
pub var server_pid: std.atomic.Value(posix.pid_t) = .init(0);

/// How a server is supervised after it starts.
pub const Options = struct {
    health_path: []const u8 = "/health",
    load_path: []const u8 = "", // GET path that reports active work; "" skips drain polling
    drain_timeout_s: u32 = 10,
    stop_timeout_s: u32 = 8,
    rank: ?u64 = null,
    rank_start_ms: u64 = 1000,
};

pub const Server = struct {
    env: engine.Env,
    cfg: *const ToolConfig,
    pid: posix.pid_t = 0,
    listen_port: u16 = 0,
    health_path: []const u8 = "/health",
    load_path: []const u8 = "",
    drain_timeout_s: u32 = 10,
    stop_timeout_s: u32 = 8,
    rank: ?u64 = null,
    rank_start_ms: u64 = 1000,

    pub fn init(env: engine.Env, cfg: *const ToolConfig) !*Server {
        const s = try env.gpa.create(Server);
        s.* = .{ .env = env, .cfg = cfg };
        return s;
    }

    /// Starts the server in the worker's process group, waits for readiness (or, on a rank past 0, for it to stay up),
    /// and records its pid for the daemon-death handler.
    pub fn start(s: *Server, argv: []const []const u8, env_map: *std.process.Environ.Map, opts: Options) !void {
        s.health_path = opts.health_path;
        s.load_path = opts.load_path;
        s.drain_timeout_s = opts.drain_timeout_s;
        s.stop_timeout_s = opts.stop_timeout_s;
        s.rank = opts.rank;
        s.rank_start_ms = opts.rank_start_ms;
        // The daemon's death reaches this worker as SIGTERM (not the default SIGKILL), so it can stop the server first.
        const act: posix.Sigaction = .{ .handler = .{ .handler = onTerm }, .mask = posix.sigemptyset(), .flags = 0 };
        posix.sigaction(posix.SIG.TERM, &act, null);
        _ = orphan.arm(.TERM);
        std.log.info("starting {s} on 127.0.0.1:{d}", .{ argv[0], s.listen_port });
        const child = std.process.spawn(s.env.io, .{ .argv = argv, .environ_map = env_map, .stdin = .ignore, .stdout = .{ .file = std.Io.File.stderr() }, .stderr = .inherit }) catch |err| {
            engine.explain("could not start {s}: {s}", .{ argv[0], @errorName(err) });
            return err;
        };
        s.pid = child.id.?;
        server_pid.store(s.pid, .release);
        if (s.rank) |r| if (r > 0) {
            try s.awaitRunning(s.rank_start_ms);
            std.log.info("rank {d} started: it follows rank 0", .{r});
            return;
        };
        try s.awaitReady();
        std.log.info("server ready on 127.0.0.1:{d}", .{s.listen_port});
    }

    /// Polls the health path until it answers 200, the server exits, or the load timeout passes.
    fn awaitReady(s: *Server) !void {
        const t0 = std.Io.Clock.awake.now(s.env.io);
        while (true) {
            var status: c_int = 0;
            if (std.c.waitpid(s.pid, &status, std.c.W.NOHANG) == s.pid) {
                s.pid = 0;
                server_pid.store(0, .release);
                engine.explain("the model's server exited before it was ready (wait status {d}); its output is in the tool's log", .{status});
                return error.ServerExited;
            }
            if (upstream.probe(s.listen_port, s.health_path, 2000)) |code| {
                if (code == 200) return;
            } else |_| {}
            const waited = t0.durationTo(std.Io.Clock.awake.now(s.env.io)).toSeconds();
            if (waited >= s.cfg.load_timeout_s) {
                engine.explain("the model's server did not answer {s} with 200 within {d} s", .{ s.health_path, s.cfg.load_timeout_s });
                return error.ServerNotReady;
            }
            std.Io.sleep(s.env.io, .fromMilliseconds(250), .awake) catch {};
        }
    }

    /// A rank past 0: its server must still run after `ms` (one that cannot reach rank 0 or refuses its settings exits).
    fn awaitRunning(s: *Server, ms: u64) !void {
        var waited: u64 = 0;
        while (waited < ms) : (waited += 50) {
            var status: c_int = 0;
            if (std.c.waitpid(s.pid, &status, std.c.W.NOHANG) == s.pid) {
                s.pid = 0;
                server_pid.store(0, .release);
                engine.explain("the rank's server exited as it started (wait status {d}); its output is in the tool's log", .{status});
                return error.ServerExited;
            }
            std.Io.sleep(s.env.io, .fromMilliseconds(50), .awake) catch {};
        }
    }

    /// Waits until the server reports no active work on `load_path` (or the drain timeout passes), so a graceful stop
    /// does not cut a request off. A server without `load_path` (a headless worker rank) is not polled, and an
    /// already-exited child is reaped instead of polled.
    fn drain(s: *Server) void {
        if (s.pid == 0 or s.reapIfExited()) return;
        if (s.load_path.len == 0) return;
        const t0 = std.Io.Clock.awake.now(s.env.io);
        while (true) {
            if (s.reapIfExited()) return;
            if (s.idle()) return;
            if (t0.durationTo(std.Io.Clock.awake.now(s.env.io)).toSeconds() >= s.drain_timeout_s) {
                std.log.warn("the server did not drain within {d} s: stopping it", .{s.drain_timeout_s});
                return;
            }
            std.Io.sleep(s.env.io, .fromMilliseconds(100), .awake) catch {};
        }
    }

    /// Reaps the child if it already exited; true when it is gone (and `pid` is cleared).
    fn reapIfExited(s: *Server) bool {
        if (s.pid == 0) return true;
        if (std.c.waitpid(s.pid, null, std.c.W.NOHANG) == s.pid) {
            s.pid = 0;
            server_pid.store(0, .release);
            return true;
        }
        return false;
    }

    /// Whether `GET load_path` answers 200 with `running`, `waiting` and `http_active` counts all zero.
    fn idle(s: *Server) bool {
        const fd = upstream.connect(s.listen_port) catch return false;
        defer _ = std.c.close(fd);
        upstream.send(fd, "GET", s.load_path, null) catch return false;
        var buf: [4096]u8 = undefined;
        var r: upstream.Reader = .{ .fd = fd, .buf = &buf, .timeout_ms = 2000 };
        const status = r.head() catch return false;
        if (status != 200) return false;
        var body: [4096]u8 = undefined;
        var len: usize = 0;
        while (r.next() catch null) |bytes| {
            if (len + bytes.len > body.len) return false;
            @memcpy(body[len .. len + bytes.len], bytes);
            len += bytes.len;
        }
        const parsed = std.json.parseFromSlice(std.json.Value, s.env.gpa, body[0..len], .{}) catch return false;
        defer parsed.deinit();
        if (parsed.value != .object) return false;
        const obj = parsed.value.object;
        const active = obj.get("http_active") orelse return false;
        if (active != .object) return false;
        return intField(obj, "running") == 0 and intField(obj, "waiting") == 0 and
            intField(active.object, "chat_completions") == 0 and intField(active.object, "completions") == 0;
    }

    fn intField(obj: std.json.ObjectMap, key: []const u8) ?u64 {
        const v = obj.get(key) orelse return null;
        return if (v == .integer and v.integer >= 0) @intCast(v.integer) else null;
    }

    /// Drains, then stops the server (SIGTERM, SIGKILL after `stop_timeout_s`).
    pub fn stop(s: *Server) void {
        if (s.pid > 0) {
            s.drain();
            if (s.pid == 0) return; // drain reaped an already-exited child
            _ = std.c.kill(s.pid, posix.SIG.TERM);
            const grace_ms = s.stop_timeout_s * 1000;
            var waited: u64 = 0;
            while (waited < grace_ms) : (waited += 50) {
                if (std.c.waitpid(s.pid, null, std.c.W.NOHANG) == s.pid) break;
                std.Io.sleep(s.env.io, .fromMilliseconds(50), .awake) catch {};
            } else {
                std.log.warn("the server did not stop within {d} ms: killing it", .{grace_ms});
                _ = std.c.kill(s.pid, posix.SIG.KILL);
                _ = std.c.waitpid(s.pid, null, 0);
            }
            s.pid = 0;
            server_pid.store(0, .release);
        }
    }

    /// Frees the engine after `stop`.
    pub fn destroy(s: *Server) void {
        s.env.gpa.destroy(s);
    }
};

/// The daemon is gone: stop the server now (it holds the model's memory), then exit.
fn onTerm(_: posix.SIG) callconv(.c) void {
    const pid = server_pid.load(.acquire);
    if (pid > 0) _ = std.c.kill(pid, posix.SIG.KILL);
    std.c._exit(0);
}

/// This worker's rank of a tensor-parallel group (LOCALROUTER_RANK), or null.
pub fn rankOf(environ: ?*const std.process.Environ.Map) ?u64 {
    const e = environ orelse return null;
    const v = e.get("LOCALROUTER_RANK") orelse return null;
    return std.fmt.parseInt(u64, v, 10) catch null;
}

/// `arg` with `{port}`, `{id}` and `{weights}` replaced, and a rank's `{rank}`, `{world}` and `{master}` (from the
/// worker's environment; empty when it is not a rank).
pub fn substituteIn(a: std.mem.Allocator, arg: []const u8, port_text: []const u8, cfg: *const ToolConfig, vars: [3][]const u8) ![]const u8 {
    var out = try std.mem.replaceOwned(u8, a, arg, "{port}", port_text);
    out = try std.mem.replaceOwned(u8, a, out, "{id}", cfg.id);
    out = try std.mem.replaceOwned(u8, a, out, "{weights}", cfg.weights);
    out = try std.mem.replaceOwned(u8, a, out, "{rank}", vars[0]);
    out = try std.mem.replaceOwned(u8, a, out, "{world}", vars[1]);
    return std.mem.replaceOwned(u8, a, out, "{master}", vars[2]);
}

/// Answers one loopback request with `response` (used by the `idle` regression tests).
fn respondOnce(io: std.Io, listener: *std.Io.net.Server, response: []const u8) void {
    const stream = listener.accept(io) catch return;
    defer stream.close(io);
    var recv: [1024]u8 = undefined;
    var send: [2048]u8 = undefined;
    var reader = stream.reader(io, &recv);
    var writer = stream.writer(io, &send);
    _ = reader.interface.takeDelimiterExclusive('\n') catch {};
    writer.interface.writeAll(response) catch return;
    writer.interface.flush() catch {};
}

fn idleWithResponse(response: []const u8) !bool {
    const io = std.testing.io;
    const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try addr.listen(io, .{});
    defer listener.deinit(io);
    const port = listener.socket.address.getPort();
    const t = try std.Thread.spawn(.{}, respondOnce, .{ io, &listener, response });
    defer t.join();
    var cfg: ToolConfig = .{ .id = "t", .kind = .chat };
    const s = try Server.init(.{ .gpa = std.testing.allocator, .io = io }, &cfg);
    defer s.destroy();
    s.listen_port = port;
    s.load_path = "/v1/load";
    return s.idle();
}

test "idle returns false for non-object /v1/load JSON instead of panicking" {
    const cases = [_][]const u8{
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4\r\n\r\nnull",
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n[]",
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 3\r\n\r\n\"x\"",
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n42",
    };
    for (cases) |response| try std.testing.expect(!try idleWithResponse(response));
    const body = "{\"running\":0,\"waiting\":0,\"http_active\":{\"chat_completions\":0,\"completions\":0}}";
    const ok = try std.fmt.allocPrint(std.testing.allocator, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
    defer std.testing.allocator.free(ok);
    try std.testing.expect(try idleWithResponse(ok));
}

test "drain returns immediately for an exited child and for a server without a load path" {
    const io = std.testing.io;
    var cfg: ToolConfig = .{ .id = "t", .kind = .chat };
    // Already-exited child: drain reaps it instead of polling until drain_timeout_s.
    {
        const s = try Server.init(.{ .gpa = std.testing.allocator, .io = io }, &cfg);
        defer s.destroy();
        const child = try std.process.spawn(io, .{ .argv = &.{"/usr/bin/true"}, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore });
        s.pid = child.id.?;
        s.listen_port = 1; // nothing listens here: polling would spin until the timeout
        s.load_path = "/v1/load";
        s.drain_timeout_s = 10;
        std.Io.sleep(io, .fromMilliseconds(100), .awake) catch {};
        const t0 = std.Io.Clock.awake.now(io);
        s.drain();
        const ms = t0.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds();
        try std.testing.expectEqual(@as(posix.pid_t, 0), s.pid);
        try std.testing.expect(ms < 1000);
        s.stop(); // must not signal a reaped pid
    }
    // No load path (a headless worker rank): drain does not poll, and stop still stops a live child.
    {
        const s = try Server.init(.{ .gpa = std.testing.allocator, .io = io }, &cfg);
        defer s.destroy();
        const child = try std.process.spawn(io, .{ .argv = &.{ "/bin/sleep", "5" }, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore });
        s.pid = child.id.?;
        s.listen_port = 1;
        s.load_path = "";
        s.drain_timeout_s = 10;
        s.stop_timeout_s = 2;
        const t0 = std.Io.Clock.awake.now(io);
        s.drain();
        const ms = t0.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds();
        try std.testing.expectEqual(child.id.?, s.pid);
        try std.testing.expect(ms < 1000);
        s.stop();
        try std.testing.expectEqual(@as(posix.pid_t, 0), s.pid);
    }
}
