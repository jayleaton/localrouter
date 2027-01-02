const std = @import("std");

const qwen27_build = @import("zig/build/qwen27.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small") orelse .fast;

    const c_abi = b.addTranslateC(.{
        .root_source_file = b.path("subframe_core/include/subframe_core.h"),
        .target = target,
        .optimize = optimize,
    });
    const abi_mod = c_abi.createModule();

    const metal = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    metal.linkFramework("Metal", .{});
    metal.linkFramework("Foundation", .{});
    metal.linkFramework("IOSurface", .{});
    metal.linkSystemLibrary("objc", .{});

    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const save_guard = b.createModule(.{ .root_source_file = b.path("zig/src/core/save_guard.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const gpu_memory = b.createModule(.{ .root_source_file = b.path("zig/src/gpu_memory.zig"), .target = target, .optimize = optimize, .link_libc = true });

    const core_lane = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lane_projection.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    const core_row = b.createModule(.{
        .root_source_file = b.path("zig/src/core/row_projection.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });

    const bf16_topk = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk.zig"), .target = target, .optimize = optimize });
    const bf16_topk_sources = b.createModule(.{ .root_source_file = b.path("zig/bf16_topk_sources.zig") });
    const bf16_topk_gpu = b.createModule(.{
        .root_source_file = b.path("zig/src/core/bf16_topk_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "bf16_topk", .module = bf16_topk },
            .{ .name = "bf16_topk_sources", .module = bf16_topk_sources },
        },
    });

    const tree_round = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_round.zig"), .target = target, .optimize = optimize });
    const tree_round_sources = b.createModule(.{ .root_source_file = b.path("zig/tree_round_sources.zig") });
    const tree_round_gpu = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tree_round_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "tree_round", .module = tree_round },
            .{ .name = "tree_round_sources", .module = tree_round_sources },
        },
    });
    const tree_commit_sources = b.createModule(.{ .root_source_file = b.path("zig/tree_commit_sources.zig") });
    const tree_commit = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tree_commit_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "tree_round", .module = tree_round },
            .{ .name = "tree_commit_sources", .module = tree_commit_sources },
        },
    });
    const draft_ops_sources = b.createModule(.{ .root_source_file = b.path("zig/draft_ops_sources.zig") });
    const draft_ops = b.createModule(.{
        .root_source_file = b.path("zig/src/core/draft_ops.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "draft_ops_sources", .module = draft_ops_sources },
        },
    });
    const delta = b.createModule(.{
        .root_source_file = b.path("zig/src/core/deltanet_kernels.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });

    // Qwen3.8-27B Metal sources embedded by name (mirrors zig/build/qwen27.zig engineModules).
    const files = b.addWriteFiles();
    const parts = [_][]const u8{ "xsum", "norm_xs", "norm_input", "mlp_xs", "mlp_ane", "glue", "copy", "attention_mpp", "attention_io", "attention_prompt", "attention_prompt_sg", "prompt_glue", "prompt_state" };
    var index: []const u8 = "";
    for (parts) |part| {
        _ = files.addCopyFile(b.path(b.fmt("zig/kernels/metal/qwen27/{s}.metal", .{part})), b.fmt("{s}.metal", .{part}));
        index = b.fmt("{s}pub const {s} = @embedFile(\"{s}.metal\");\n", .{ index, part, part });
    }
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/deltanet.metal"), "gdn.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/deltanet_slots.metal"), "gdn_slots.metal");
    const runtime_sources = b.createModule(.{ .root_source_file = files.add("qwen_runtime_sources.zig", index) });
    const gdn_source = b.createModule(.{ .root_source_file = files.add("qwen_gdn_source.zig", "pub const text = @embedFile(\"gdn.metal\") ++ \"\\n\" ++ @embedFile(\"gdn_slots.metal\");\n") });

    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });

    const qwen_core = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "core_lane", .module = core_lane },
            .{ .name = "core_row", .module = core_row },
            .{ .name = "bf16_topk", .module = bf16_topk },
            .{ .name = "bf16_topk_gpu", .module = bf16_topk_gpu },
            .{ .name = "tree_round", .module = tree_round },
            .{ .name = "tree_round_gpu", .module = tree_round_gpu },
            .{ .name = "tree_commit_gpu", .module = tree_commit },
            .{ .name = "draft_ops", .module = draft_ops },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "sys", .module = sys },
            .{ .name = "save_guard", .module = save_guard },
            .{ .name = "gpu_memory", .module = gpu_memory },
        },
    });

    qwen_core.addImport("core", qwen_core);

    const qwen27 = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen27/qwen27.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = qwen_core },
            .{ .name = "metal", .module = metal },
            .{ .name = "core_lane", .module = core_lane },
            .{ .name = "qwen_runtime_sources", .module = runtime_sources },
            .{ .name = "core_delta", .module = delta },
            .{ .name = "qwen_gdn_source", .module = gdn_source },
            .{ .name = "sys", .module = sys },
        },
    });

    const core_mod = b.createModule(.{
        .root_source_file = b.path("subframe_core/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = abi_mod },
            .{ .name = "metal", .module = metal },
            .{ .name = "qwen27", .module = qwen27 },
            .{ .name = "core", .module = qwen_core },
            .{ .name = "core_lane", .module = core_lane },
            .{ .name = "qwen_runtime_sources", .module = runtime_sources },
            .{ .name = "core_delta", .module = delta },
            .{ .name = "qwen_gdn_source", .module = gdn_source },
            .{ .name = "bf16_topk", .module = bf16_topk },
            .{ .name = "bf16_topk_gpu", .module = bf16_topk_gpu },
            .{ .name = "tree_round", .module = tree_round },
            .{ .name = "tree_round_gpu", .module = tree_round_gpu },
            .{ .name = "tree_commit_gpu", .module = tree_commit },
            .{ .name = "draft_ops", .module = draft_ops },
            .{ .name = "kernel_sources", .module = sources },
        },
    });

    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "qwen38_27b_subframe",
        .root_module = core_mod,
    });
    b.installArtifact(lib);
}
