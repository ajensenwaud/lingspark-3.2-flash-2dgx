//! Receipt tool for the group-limited routing PR, kept outside it: main's warp kernel (tf_moe_topk_sigmoid_score_groups)
//! against the block-a-row kernel (tf_moe_topk_sigmoid_score_groups_row) on Ling's route: 512 experts, 4 of 8 groups,
//! top 8 normalized x2.5 + one shared slot. Patched into tf-cuda-test as `moe-time` on the receipt tree only.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

const experts = 512;
const topk = 8;
const slots = topk + 1;

fn med(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

pub fn run(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.moe_glue);
    defer mod.unload();
    const warp = try mod.function("tf_moe_topk_sigmoid_score_groups");
    const row = try mod.function("tf_moe_topk_sigmoid_score_groups_row");
    var prng = std.Random.DefaultPrng.init(0x6c69);
    const rng = prng.random();
    const logits = try a.alloc(f32, 8 * experts);
    defer a.free(logits);
    for (logits) |*v| v.* = rng.floatNorm(f32) * 2;
    const bias = try a.alloc(f32, experts);
    defer a.free(bias);
    for (bias) |*v| v.* = rng.floatNorm(f32) * 0.1;
    var lg = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(logits));
    defer lg.free();
    var bs = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(bias));
    defer bs.free();
    var pk: [2]cuda.DeviceBuffer = undefined;
    var wt: [2]cuda.DeviceBuffer = undefined;
    for (&pk, &wt) |*p, *w| {
        p.* = try cuda.DeviceBuffer.alloc(gpu.d, 8 * slots * 4);
        w.* = try cuda.DeviceBuffer.alloc(gpu.d, 8 * slots * 4);
    }
    defer for (&pk, &wt) |*p, *w| {
        p.free();
        w.free();
    };
    for ([_]usize{ 1, 2, 4, 8 }) |rows| {
        var t: [2][7]f64 = undefined;
        for (0..16) |i| {
            const arm = i % 2;
            const iters = 200;
            var k: cuda.Args = .{};
            const r: i32 = @intCast(rows);
            inline for (.{ lg.ptr, bs.ptr, pk[arm].ptr, wt[arm].ptr, r, @as(i32, experts), @as(i32, topk), @as(i32, 1), @as(i32, 1), @as(f32, 2.5), @as(i32, 1), @as(i32, 8), @as(i32, 4) }) |v| k.add(v);
            const cfg: cuda.launch.Config = if (arm == 0)
                .{ .grid = .{ .x = @intCast((rows + 7) / 8), .y = 1, .z = 1 }, .block = .{ .x = 256 } }
            else
                .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } };
            try s.synchronize();
            const t0 = check.now(gpu.io);
            for (0..iters) |_| try cuda.launch.launch(if (arm == 0) warp else row, cfg, s, &k);
            try s.synchronize();
            if (i >= 2) t[arm][(i - 2) / 2] = @as(f64, @floatFromInt(check.now(gpu.io) - t0)) / 1e3 / iters;
        }
        var hp: [2][8 * slots * 4]u8 = undefined;
        var hw: [2][8 * slots * 4]u8 = undefined;
        for (0..2) |arm| {
            try pk[arm].download(0, hp[arm][0 .. rows * slots * 4]);
            try wt[arm].download(0, hw[arm][0 .. rows * slots * 4]);
        }
        const n = rows * slots * 4;
        const same = std.mem.eql(u8, hp[0][0..n], hp[1][0..n]) and std.mem.eql(u8, hw[0][0..n], hw[1][0..n]);
        std.debug.print("MOE-TIME rows {d}: main {d:.2} us, row form {d:.2} us, picks and weights {s} (median of 7 alternating runs of 200)\n", .{ rows, med(&t[0]), med(&t[1]), if (same) "equal" else "DIFFER" });
    }
}
