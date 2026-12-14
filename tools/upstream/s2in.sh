#!/usr/bin/env bash
# Inside qwen4spark-zig:0.17.0, cwd = the tree: host checks, then the ReleaseSafe sm_121 runner (nvcc 13.0).
n=$1; mkdir -p out
r() { local t=$1; shift; "$@" > "out/$t.log" 2>&1; local rc=$?; echo "p$n $t rc=$rc"; tail -3 "out/$t.log" | sed "s/^/  $t: /"; }
r fmt zig fmt --check build.zig zig
r lean python3 tools/zig/lean_check.py
r host zig build test-cuda-host --summary failures
r cudatests zig build compile-cuda-tests --summary line
if [ "$n" = 6 ]; then r chat zig build test-ling-chat-host --summary all; exit 0; fi
if [ "$n" = 3 ]; then cp /work/mla_time.zig zig/tests/cuda/; sed -i 's|^    if (std.mem.eql(u8, cmd, "mla-k16w"))|    if (std.mem.eql(u8, cmd, "mla-time")) return @import("mla_time.zig").run(gpu);\n&|' zig/tests/cuda/main.zig; grep -c mla-time zig/tests/cuda/main.zig; fi
r rbuild zig build compile-cuda-tests -Dnvcc=/usr/local/cuda-13.0/bin/nvcc -Dsm=121 -Doptimize=ReleaseSafe --summary line
f=$(ls -t $(find .zig-cache/o -name tf-cuda-test -type f -size +200M -mmin -150) 2>/dev/null | head -1); cp "$f" out/tf-cuda-test && ls -l out/tf-cuda-test | awk '{print "runner", $5}'
