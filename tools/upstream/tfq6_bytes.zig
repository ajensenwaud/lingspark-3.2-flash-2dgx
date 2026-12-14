//! Main-against-branch receipt: sha256 of TFQ6's one-row dense and expert outputs, and their GPU times.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const tfq6 = cuda.tfq6_format;
const moe = cuda.tfq6.moe_rt;

const dims = 2048;
const experts = 32;

fn half(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn bf(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn say(name: []const u8, bytes: []const u8) void {
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
    std.debug.print("RESULT tfq6-bytes {s} sha256 {x}\n", .{ name, h });
}

fn shard(a: std.mem.Allocator, rng: std.Random, inter: u32) ![]u8 {
    const total = experts * 3;
    const metas = try a.alloc(tfq6.Tfp6TensorMeta, total);
    defer a.free(metas);
    const wc: usize = @intCast(try tfq6.tensorU32Words(dims, inter, 8));
    const sc_n: usize = @intCast(tfq6.matScales(dims, inter));
    const words = try a.alloc(u32, total * wc);
    defer a.free(words);
    const scales = try a.alloc(u16, total * sc_n);
    defer a.free(scales);
    const susv = try a.alloc(u16, total * (dims + inter));
    defer a.free(susv);
    for (words) |*v| v.* = rng.int(u32);
    for (scales) |*v| v.* = half(0.002 + rng.float(f32) * 0.004);
    for (susv) |*v| v.* = half(0.75 + rng.float(f32) * 0.5);
    for (0..experts) |e| for ([3][]const u8{ "gate", "up", "down" }, 0..) |suffix, j| {
        const i = e * 3 + j;
        var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        _ = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, suffix }) catch unreachable;
        m.r = if (j == 2) dims else inter;
        m.c = if (j == 2) inter else dims;
        m.orig_r = m.r;
        m.orig_c = m.c;
        m.rate_x2 = 8;
        m.flags = tfq6.flag_has_su | tfq6.flag_has_sv;
        m.sc_off = @intCast(i * sc_n);
        m.su_off = @intCast(i * (dims + inter));
        m.sv_off = m.su_off + m.c;
        m.word_off = i * wc;
        m.word_count = wc;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words[i * wc ..][0..wc]));
        metas[i] = m;
    };
    const off_meta: u64 = 64;
    const off_scales = tfq6.alignUp16k(off_meta + @as(u64, total) * 128);
    const off_su_sv = tfq6.alignUp16k(off_scales + @as(u64, scales.len) * 2);
    const off_weights = tfq6.alignUp16k(off_su_sv + @as(u64, susv.len) * 2);
    const buf = try a.alloc(u8, @intCast(tfq6.alignUp16k(off_weights + @as(u64, words.len) * 4)));
    @memset(buf, 0);
    const hdr: tfq6.Tfp6Header = .{ .magic = tfq6.magic_tfp6, .version = tfq6.format_version, .num_tensors = @intCast(total), .flags = 0, .off_meta = off_meta, .off_scales = off_scales, .off_su_sv = off_su_sv, .off_weights = off_weights, .total_scale_halfs = scales.len, .total_weight_words = words.len };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total * 128], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales.len * 2], std.mem.sliceAsBytes(scales));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv.len * 2], std.mem.sliceAsBytes(susv));
    @memcpy(buf[@intCast(off_weights)..][0 .. words.len * 4], std.mem.sliceAsBytes(words));
    return buf;
}

const Timer = struct {
    s: cuda.Stream,
    t0: cuda.Event,
    t1: cuda.Event,
    fn us(t: *Timer, gpu: check.Gpu, name: []const u8, ctx: anytype, comptime f: fn (@TypeOf(ctx)) anyerror!void) !void {
        var per: [7]f64 = undefined;
        for (0..20) |_| try f(ctx);
        for (&per) |*p| {
            try t.t0.record(t.s);
            for (0..200) |_| try f(ctx);
            try t.t1.record(t.s);
            try t.s.synchronize();
            p.* = @as(f64, try t.t0.elapsedMs(t.t1)) * 1000 / 200;
        }
        _ = gpu;
        std.debug.print("RESULT tfq6-bytes time {s} {d:.2} us a launch (median of 7 x 200)\n", .{ name, check.median(&per) });
    }
};

const Dense = struct { k: *const cuda.tfq6.Kernels, s: cuda.Stream, w: cuda.tfq6.DenseWeight, x: u64, out: u64 };
fn denseOne(c: Dense) anyerror!void {
    try c.k.matvecDecodeA16(c.s, c.w, c.x, c.w.k, c.out, c.w.n, 1, 0, false, false);
}

const Moe = struct { k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, x: u64, picks: u64, ey: u64, act: u64, rows: usize };
fn moeRun(c: Moe) anyerror!void {
    try moe.launchMoe(c.k, c.s, c.l, c.x, dims, c.picks, 8, c.ey, 8, c.rows, 8, .swiglu_plain, 0, 0, false, true, .{ .ptr = c.act, .elements = 32 * 1536 * 8, .fp32 = true });
}

/// `tf-cuda-test tfq6-bytes`: the same seeded inputs on main and a branch; equal lines mean equal bytes.
pub fn run(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    const d = gpu.d;
    var s = try cuda.Stream.init(d, true);
    defer s.deinit();
    var k = try cuda.tfq6.Kernels.load(d);
    defer k.unload();
    try k.reserve(0, 4 * 8192 * 32);
    try k.reserveMoeBatch(32);
    var t: Timer = .{ .s = s, .t0 = try cuda.Event.init(d, true), .t1 = try cuda.Event.init(d, true) };
    defer t.t0.deinit();
    defer t.t1.deinit();
    var prng = std.Random.DefaultPrng.init(0x7f06);
    const rng = prng.random();
    const xs = try a.alloc(u16, 32 * 8192);
    defer a.free(xs);
    for (xs) |*v| v.* = bf(rng.float(f32) * 2 - 1);
    var x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(xs));
    defer x.free();
    var out = try cuda.DeviceBuffer.alloc(d, 32 * 8192 * 4);
    defer out.free();
    const host = try a.alloc(u8, 32 * 8192 * 4);
    defer a.free(host);
    var name: [64]u8 = undefined;
    for ([_][2]u32{ .{ 2048, 2048 }, .{ 8192, 2048 }, .{ 2048, 4096 } }) |nk| for (3..13) |rate| {
        const n = nk[0];
        const kk = nk[1];
        const words = try a.alloc(u32, @intCast(try tfq6.tensorU32Words(n, kk, @intCast(rate))));
        defer a.free(words);
        const scales = try a.alloc(u16, @intCast(tfq6.matScales(n, kk)));
        defer a.free(scales);
        const sus = try a.alloc(u16, kk + n);
        defer a.free(sus);
        for (words) |*v| v.* = rng.int(u32);
        for (scales) |*v| v.* = half(0.04 + rng.float(f32) * 0.16);
        for (sus[0..kk]) |*v| v.* = half(if (rng.boolean()) @as(f32, 1) else -1);
        for (sus[kk..]) |*v| v.* = half(0.5 + rng.float(f32));
        var bw = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words));
        defer bw.free();
        var bs = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(scales));
        defer bs.free();
        var bu = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sus));
        defer bu.free();
        const w: cuda.tfq6.DenseWeight = .{ .words = bw.ptr, .scales = bs.ptr, .su = bu.ptr, .sv = bu.ptr + kk * 2, .n = n, .k = kk, .orig_n = n, .orig_k = kk, .rate_x2 = @intCast(rate) };
        for ([_]usize{ 1, 4 }) |rows| {
            try out.fill8(0, s.handle);
            try k.matvecDecodeA16(s, w, x.ptr, kk, out.ptr, n, rows, 0, false, false);
            try s.synchronize();
            try out.download(0, host[0 .. rows * n * 2]);
            say(try std.fmt.bufPrint(&name, "dense {d}x{d} rate {d} rows {d}", .{ n, kk, rate, rows }), host[0 .. rows * n * 2]);
        }
        if (rate == 8 or rate == 10) try t.us(gpu, try std.fmt.bufPrint(&name, "dense {d}x{d} rate {d} one row", .{ n, kk, rate }), Dense{ .k = &k, .s = s, .w = w, .x = x.ptr, .out = out.ptr }, denseOne);
    };
    var picks: [32]i32 = undefined;
    for (&picks) |*p| p.* = rng.intRangeLessThan(i32, 0, experts);
    var bp = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&picks));
    defer bp.free();
    var act = try cuda.DeviceBuffer.alloc(d, 32 * 1536 * 8 * 4);
    defer act.free();
    for ([_]u32{ 512, 1536 }) |inter| {
        const bytes = try shard(a, rng, inter);
        defer a.free(bytes);
        var comp = try moe.compactMoeSlice(a, try tfq6.validateTfp6Shard(bytes), experts, dims, inter, 0, experts);
        defer comp.deinit(a);
        var bw = try cuda.DeviceBuffer.fromHost(d, comp.words);
        defer bw.free();
        var bs = try cuda.DeviceBuffer.fromHost(d, comp.scales);
        defer bs.free();
        var bu = try cuda.DeviceBuffer.fromHost(d, comp.su_sv);
        defer bu.free();
        var bm = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(comp.metas));
        defer bm.free();
        const l: cuda.tfq6.MoeLayer = .{ .words = bw.ptr, .scales = bs.ptr, .su_sv = bu.ptr, .metas = bm.ptr, .dims = dims, .inter = inter, .experts = experts, .total_experts = experts, .has_gate = comp.has_gate, .prefers_a8 = comp.prefers_a8 };
        for ([_]usize{ 1, 4 }) |rows| {
            const c: Moe = .{ .k = &k, .s = s, .l = l, .x = x.ptr, .picks = bp.ptr, .ey = out.ptr, .act = act.ptr, .rows = rows };
            try out.fill8(0, s.handle);
            try moeRun(c);
            try s.synchronize();
            try out.download(0, host[0 .. rows * 8 * dims * 4]);
            say(try std.fmt.bufPrint(&name, "experts inter {d} rows {d}", .{ inter, rows }), host[0 .. rows * 8 * dims * 4]);
            try t.us(gpu, try std.fmt.bufPrint(&name, "experts inter {d} rows {d}", .{ inter, rows }), c, moeRun);
        }
    }
}
