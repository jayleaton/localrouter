//! Standalone SubFrame Metal Zig core for Qwen4-35B-A3B (EXL3 4.08 bpw) over the RC13 engine.
const std = @import("std");

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module) void {
    const mods = @import("metal_targets.zig").metalEngineModules(b, target, optimize, draft_ids);
    const api = mods.engine.import_table.get("engine_api").?;
    const core_facade = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_core_metal.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "owner", .module = mods.engine }},
    });
    if (mods.engine.import_table.get("contract")) |c| core_facade.addImport("contract", c);
    const qwen4 = @import("qwen4.zig").module(b, target, optimize, core_facade);
    const c_abi = b.addTranslateC(.{
        .root_source_file = b.path("include/subframe_core.h"),
        .target = target,
        .optimize = optimize,
    });
    const core = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen4_subframe_core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = c_abi.createModule() },
            .{ .name = "metal", .module = mods.metal },
            .{ .name = "tensorfold", .module = mods.engine },
            .{ .name = "engine_api", .module = api },
            .{ .name = "lanes", .module = mods.lanes },
            .{ .name = "qwen4", .module = qwen4 },
        },
    });
    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "qwen4_35b_a3b_metal",
        .root_module = core,
    });
    const install = b.addInstallArtifact(lib, .{});
    b.step("core", "Build the standalone SubFrame Metal Zig core for qwen4-35b-a3b").dependOn(&install.step);
}
