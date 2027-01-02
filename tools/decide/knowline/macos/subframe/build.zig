const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Compile the Metal shaders offline with a 27.3 deployment target so M5 tensor ops are available.
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const metallib_out = link.addOutputFileArg("knowline.metallib");
    const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
    cc.addArgs(&.{ "-std=metal4.1", "-mmacosx-version-min=27.3", "-c" });
    cc.addFileArg(b.path("src/knowline.metal"));
    cc.addArg("-o");
    link.addFileArg(cc.addOutputFileArg("knowline.air"));

    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(metallib_out, "knowline.metallib");
    const embed_src = wf.add("metallib.zig", "pub const bytes = @embedFile(\"knowline.metallib\");\n");
    const metallib_mod = b.createModule(.{ .root_source_file = embed_src });

    const c_abi = b.addTranslateC(.{
        .root_source_file = b.path("include/subframe_core.h"),
        .target = target,
        .optimize = optimize,
    });

    const mod = b.createModule(.{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = c_abi.createModule() },
            .{ .name = "knowline_metallib", .module = metallib_mod },
        },
    });
    mod.linkFramework("Metal", .{});
    mod.linkFramework("Foundation", .{});
    mod.linkSystemLibrary("objc", .{});

    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "knowline_core",
        .root_module = mod,
    });
    b.installArtifact(lib);

    const parts_mod = b.createModule(.{
        .root_source_file = b.path("src/bench_parts.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "knowline_metallib", .module = metallib_mod },
        },
    });
    parts_mod.linkFramework("Metal", .{});
    parts_mod.linkFramework("Foundation", .{});
    parts_mod.linkSystemLibrary("objc", .{});
    const parts_exe = b.addExecutable(.{ .name = "bench_parts", .root_module = parts_mod });
    b.installArtifact(parts_exe);
}
