const std = @import("std");
const metal_build = @import("zig/build/metal_targets.zig");
const profile = @import("zig/build/profile.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)") orelse .fast;

    const ids_files = b.addWriteFiles();
    _ = ids_files.addCopyFile(b.path("zig/src/families/nemotron/draft_ids.txt"), "draft_ids.txt");
    const draft_ids = b.createModule(.{ .root_source_file = ids_files.add("draft_ids.zig", "pub const text = @embedFile(\"draft_ids.txt\");\n") });
    const mods = metal_build.metalEngineModules(b, target, optimize, draft_ids);

    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const sys_mod = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const checkpoint_config_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/checkpoint_config.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "tokenizer", .module = tokenizer },
        .{ .name = "sys", .module = sys_mod },
        .{ .name = "checkpoint_config", .module = checkpoint_config_mod },
    } });

    const c_abi = b.addTranslateC(.{
        .root_source_file = b.path("subframe/include/subframe_core.h"),
        .target = target,
        .optimize = optimize,
    });

    const core_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/subframe_core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = c_abi.createModule() },
            .{ .name = "metal", .module = mods.metal },
            .{ .name = "kernel_sources", .module = mods.sources },
            .{ .name = "lanes", .module = mods.lanes },
            .{ .name = "fabric", .module = mods.fabric },
            .{ .name = "living", .module = mods.living },
            .{ .name = "core", .module = core },
            .{ .name = "nemotron_draft_ids", .module = draft_ids },
            .{ .name = "engine", .module = mods.engine },
            .{ .name = "sys", .module = sys_mod },
            .{ .name = "checkpoint_config", .module = checkpoint_config_mod },
        },
    });
    inline for ([_][]const u8{ "inkling2_metal", "inkling2_metal_ref", "inkling2_glue_plan", "inkling2_loop_plan", "inkling2_tree_plan" }) |name|
        core_mod.addImport(name, mods.engine.import_table.get(name).?);
    core_mod.addImport("engram_hash_core", b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/engram_hash.zig"), .target = target, .optimize = optimize }));
    core_mod.addImport("config_number", b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/config_number.zig") }));

    core_mod.linkFramework("Metal", .{});
    core_mod.linkFramework("Foundation", .{});
    core_mod.linkFramework("IOSurface", .{});
    core_mod.linkSystemLibrary("objc", .{});

    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "inkling2_core",
        .root_module = core_mod,
    });
    b.installArtifact(lib);
    profile.walk(b);
}
