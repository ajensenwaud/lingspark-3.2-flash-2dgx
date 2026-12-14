//! Receipt tool for the MLA decode attention PR, kept outside it: main's chunk tiles (tf_mla_chunks_r16 with
//! tf_glm_merge) against tf_mla_chunks_k16w with tf_mla_merge_k16w, one rank's 32 heads, per depth and row count.
//! Patched into tf-cuda-test as `mla-time` on the receipt tree only.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

const kw = 576;
const lw = 512;
const heads = 32;
const scale: f32 = 0.07216878364870322;

fn med(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

pub fn run(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.mla);
    defer mod.unload();
    var glue = try cuda.Module.load(gpu.d, cuda.kernels.glm_glue);
    defer glue.unload();
    const tiles = try mod.function("tf_mla_chunks_r16");
    const gmerge = try glue.function("tf_glm_merge");
    const k16w = try mod.function("tf_mla_chunks_k16w");
    const wmerge = try mod.function("tf_mla_merge_k16w");
    try tiles.allowDynamicShared(cuda.mla.chunksSmem(cuda.mla.heads_tile));
    try k16w.allowDynamicShared(cuda.mla.occSmem());
    try k16w.setAttribute(.preferred_shared_memory_carveout, 100);
    const max_keys = 262144 + 8;
    var prng = std.Random.DefaultPrng.init(0x6d6c);
    const rng = prng.random();
    const host = try a.alloc(u16, max_keys * kw);
    defer a.free(host);
    for (host) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) * 2 - 1)) >> 16);
    var cache = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(host));
    defer cache.free();
    var q = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(host[0 .. 4 * heads * kw]));
    defer q.free();
    const max_ch = max_keys / 512 + 1;
    var po = try cuda.DeviceBuffer.alloc(gpu.d, max_ch * 4 * heads * lw * 4);
    defer po.free();
    var pm = try cuda.DeviceBuffer.alloc(gpu.d, max_ch * 4 * heads * 4);
    defer pm.free();
    var pl = try cuda.DeviceBuffer.alloc(gpu.d, max_ch * 4 * heads * 4);
    defer pl.free();
    var out = try cuda.DeviceBuffer.alloc(gpu.d, 4 * heads * lw * 2);
    defer out.free();
    var pos = try cuda.DeviceBuffer.alloc(gpu.d, 4);
    defer pos.free();
    var cnt = try cuda.DeviceBuffer.alloc(gpu.d, 4);
    defer cnt.free();
    try cnt.fill8(0, s.handle);
    for ([_]usize{ 2048, 32768, 131072, 262144 }) |keys| for ([_]usize{ 1, 3 }) |rows| {
        const at: i32 = @intCast(keys - rows);
        try pos.upload(0, std.mem.asBytes(&at));
        const nch = (keys + 511) / 512;
        const r: i64 = @intCast(rows);
        const h: i64 = heads;
        var t: [2][7]f64 = undefined;
        for (0..14) |i| {
            const arm = i % 2;
            const iters = 20;
            try s.synchronize();
            const t0 = check.now(gpu.io);
            for (0..iters) |_| {
                if (arm == 0) {
                    var k: cuda.Args = .{};
                    inline for (.{ q.ptr, cache.ptr, pos.ptr, @as(u64, 0), @as(u64, 0), po.ptr, pm.ptr, pl.ptr, r, h, @as(i64, 0), scale, @as(c_int, 0), @as(u64, 0), @as(i64, 0) }) |v| k.add(v);
                    try cuda.launch.launch(tiles, .{ .grid = .{ .x = @intCast(rows), .y = heads / 16, .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = cuda.mla.chunksSmem(cuda.mla.heads_tile) }, s, &k);
                    var m: cuda.Args = .{};
                    inline for (.{ po.ptr, pm.ptr, pl.ptr, out.ptr, cnt.ptr, r, h, @as(c_int, @intCast(nch)), @as(c_int, 0) }) |v| m.add(v);
                    try cuda.launch.launch(gmerge, .{ .grid = .{ .x = @intCast(rows), .y = heads }, .block = .{ .x = 128 } }, s, &m);
                } else {
                    var k: cuda.Args = .{};
                    const lg: c_int = cuda.mla.wide_lg;
                    inline for (.{ q.ptr, cache.ptr, pos.ptr, po.ptr, pm.ptr, pl.ptr, r, h, scale, lg }) |v| k.add(v);
                    try cuda.launch.launch(k16w, .{ .grid = .{ .x = @intCast(rows), .y = heads / 16, .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = cuda.mla.occSmem() }, s, &k);
                    var m: cuda.Args = .{};
                    inline for (.{ po.ptr, pm.ptr, pl.ptr, out.ptr, r, h, pos.ptr, lg }) |v| m.add(v);
                    try cuda.launch.launch(wmerge, .{ .grid = .{ .x = @intCast(rows), .y = heads, .z = lw / 128 }, .block = .{ .x = 32 } }, s, &m);
                }
            }
            try s.synchronize();
            t[arm][i / 2] = @as(f64, @floatFromInt(check.now(gpu.io) - t0)) / 1e3 / iters;
        }
        std.debug.print("MLA-TIME keys {d} rows {d} heads {d}: tiles {d:.1} us, k16w {d:.1} us (median of 7 alternating runs of 20)\n", .{ keys, rows, heads, med(&t[0]), med(&t[1]) });
    };
}
