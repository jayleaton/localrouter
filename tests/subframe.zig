//! Integration tests of the `subframe` engine on a real daemon and worker: the compiled-in engine launches a fake
//! SubFrame `serve` (tests/fixtures/subframe_server.py) from a per-model manifest, health-checks it, books its
//! memory, proxies chat/streaming/vision/KV-cache requests, drains `/v1/load`, and stops it with SIGTERM.

const std = @import("std");
const Io = std.Io;
const opts = @import("build_options");
const testing = std.testing;
const harness = @import("harness.zig");

const Daemon = harness.Daemon;
const reserve = harness.reserve;
const sleepMs = harness.sleepMs;
const Value = std.json.Value;

fn waitState(d: *Daemon, a: std.mem.Allocator, id: []const u8, want: []const u8, tries: usize) !void {
    for (0..tries) |_| {
        if (std.mem.eql(u8, try d.toolState(a, id), want)) return;
        sleepMs(d.io, 250);
    }
    std.debug.print("{s}: wanted {s}, is {s}\n", .{ id, want, try d.toolState(a, id) });
    return error.TestExpectedEqual;
}

fn expectStatus(r: Daemon.Resp, status: std.http.Status, needles: []const []const u8) !void {
    if (r.status != status) std.debug.print("expected {d}, got {d}: {s}\n", .{ @backingInt(status), @backingInt(r.status), r.body });
    try testing.expectEqual(status, r.status);
    for (needles) |n| if (std.mem.indexOf(u8, r.body, n) == null) {
        std.debug.print("missing '{s}' in {s}\n", .{ n, r.body });
        return error.TestExpectedEqual;
    };
}

test "subframe: per-model manifest, health, memory booking, chat/stream/vision/KV-cache routing, drain and stop" {
    const io = testing.io;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "subframe.toml", .data = "[project]\nname = \"fake\"\n" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const manifest = try std.fmt.allocPrint(a, "{s}/subframe.toml", .{dir});
    const load_log = try std.fmt.allocPrint(a, "{s}/load.log", .{dir});
    const term_log = try std.fmt.allocPrint(a, "{s}/term.log", .{dir});
    const spill = try std.fmt.allocPrint(a, "{s}/kv", .{dir});
    const tool = try std.fmt.allocPrint(a,
        \\{{"id": "qwen4-subframe", "kind": "chat", "engine": "subframe", "resident_bytes": 41943040,
        \\  "working_bytes": 8388608, "options": {{"bin": "{s}", "manifest": "{s}", "spill_dir": "{s}",
        \\  "prefix_cache": true, "drain_timeout_s": 5, "stop_timeout_s": 10,
        \\  "args": ["--load-log", "{s}", "--term-log", "{s}", "--busy-loads", "2"]}}}}
    , .{ opts.subframe_server, manifest, spill, load_log, term_log });
    const cfg = try std.fmt.allocPrint(a, "{{" ++ reserve ++ ", \"tools\": [{s}]}}", .{tool});
    var d = try Daemon.start(testing.allocator, io, "subframe", cfg);
    defer d.stop();
    try waitState(&d, a, "qwen4-subframe", "ready", 60);

    // /v1/models: the tool is a chat model with chat_completion only.
    const M = struct { data: []const struct { id: []const u8, kind: []const u8, capabilities: []const []const u8 } };
    const models = try std.json.parseFromSliceLeaky(M, a, (try d.call(a, .GET, "/v1/models", null)).body, .{ .ignore_unknown_fields = true });
    try testing.expectEqualStrings("qwen4-subframe", models.data[0].id);
    try testing.expectEqualStrings("chat", models.data[0].kind);
    try testing.expectEqual(@as(usize, 1), models.data[0].capabilities.len);
    try testing.expectEqualStrings("chat_completion", models.data[0].capabilities[0]);

    // Memory booking: resident + working bytes from the config, held while loaded.
    const T = struct { data: []const struct { id: []const u8, state: []const u8, resident_bytes: u64, booked_bytes: u64 } };
    const listed = try std.json.parseFromSliceLeaky(T, a, (try d.call(a, .GET, "/v1/tools", null)).body, .{ .ignore_unknown_fields = true });
    try testing.expectEqual(@as(u64, 41943040), listed.data[0].resident_bytes);
    try testing.expectEqual(@as(u64, 41943040 + 8388608), listed.data[0].booked_bytes);

    // Whole chat: the body passes through with KV-cache fields intact; the reply is SubFrame's.
    const body = "{\"model\":\"qwen4-subframe\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"prompt_cache_key\":\"kv-1\",\"cache_control\":{\"type\":\"ephemeral\"},\"x_kv\":\"v\"}";
    const r = try d.call(a, .POST, "/v1/chat/completions", body);
    try expectStatus(r, .ok, &.{});
    const o = (try std.json.parseFromSliceLeaky(Value, a, r.body, .{})).object;
    const msg = o.get("choices").?.array.items[0].object.get("message").?.object;
    try testing.expectEqualStrings("subframe echo: hi", msg.get("content").?.string);
    const rec = o.get("received").?.object;
    try testing.expectEqualStrings("qwen4-subframe", rec.get("model").?.string);
    try testing.expectEqualStrings("kv-1", rec.get("prompt_cache_key").?.string);
    try testing.expectEqualStrings("ephemeral", rec.get("cache_control").?.object.get("type").?.string);
    try testing.expectEqualStrings("v", rec.get("x_kv").?.string);

    // Streaming: SSE deltas join to the reply and end with [DONE].
    const sbody = "{\"model\":\"qwen4-subframe\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}";
    const sr = try d.call(a, .POST, "/v1/chat/completions", sbody);
    try expectStatus(sr, .ok, &.{});
    try testing.expect(std.mem.endsWith(u8, sr.body, "data: [DONE]\n\n"));
    try testing.expect(std.mem.indexOf(u8, sr.body, "subframe ") != null);

    // Vision: image_url content reaches SubFrame unchanged; its text-only ingress refuses it (400) and LocalRouter relays it.
    const vbody = "{\"model\":\"qwen4-subframe\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"what\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgo=\"}}]}]}";
    const vr = try d.call(a, .POST, "/v1/chat/completions", vbody);
    try expectStatus(vr, .bad_request, &.{ "image_url", "unsupported content part type" });

    // Unload: drain polls /v1/load until idle (two busy answers, then zero), then SIGTERM stops the server.
    const ur = try d.call(a, .POST, "/v1/tools/qwen4-subframe/unload", "{}");
    try expectStatus(ur, .ok, &.{});
    try waitState(&d, a, "qwen4-subframe", "unloaded", 40);
    const loads = try Io.Dir.cwd().readFileAlloc(io, load_log, a, .limited(4096));
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, loads, '\n');
    while (it.next()) |line| if (line.len > 0) {
        count += 1;
    };
    try testing.expect(count >= 3);
    const term = try Io.Dir.cwd().readFileAlloc(io, term_log, a, .limited(4096));
    try testing.expect(std.mem.indexOf(u8, term, "term") != null);
}
