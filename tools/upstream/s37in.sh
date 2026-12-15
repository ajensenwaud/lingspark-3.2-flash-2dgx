#!/usr/bin/env bash
# Inside qwen4spark-zig:0.17.0, cwd = the tree (main, p1..p6 on main 92e090462): host checks on the exact head, then
# the receipt-only patches (main's K32 tile fix for kernel-contract, mla-time, moe-time), the ReleaseSafe sm_121
# runner with nvcc 13.0 kernels, five-SM fatbins for kernel-contract-limits and tfq6 SASS for sm_121.
n=$1; mkdir -p out out/f130 out/f133
r() { local t=$1; shift; "$@" > "out/$t.log" 2>&1; local rc=$?; echo "$n $t rc=$rc"; tail -2 "out/$t.log" | sed "s/^/  $t: /"; }
r fmt zig fmt --check build.zig zig
r lean python3 tools/zig/lean_check.py
r envnames python3 tools/zig/env_names.py
r host zig build test-cuda-host --summary failures
r cudatests zig build compile-cuda-tests --summary line
if [ "$n" = p6 ]; then r chat zig build test-ling-chat-host --summary all; exit 0; fi
case $n in main|p3|p4) patch -p1 < /work/r37/tilefix.diff | sed "s/^/  /";; esac
add() { cp /work/r37/$1.zig zig/tests/cuda/; sed -i "s|^    if (std.mem.eql(u8, cmd, \"mla-k16w\"))|    if (std.mem.eql(u8, cmd, \"$2\")) return @import(\"$1.zig\").run(gpu);\n&|; t; s|^    if (std.mem.eql(u8, cmd, \"tfq6-rows-contract\"))|    if (std.mem.eql(u8, cmd, \"$2\")) return @import(\"$1.zig\").run(gpu);\n&|" zig/tests/cuda/main.zig; echo "  $2 hooks: $(grep -c "\"$2\"" zig/tests/cuda/main.zig)"; }
[ $n = p3 ] && add mla_time mla-time
[ $n = p4 ] && add moe_time moe-time && sed -i "s|^    if (std.mem.eql(u8, cmd, \"ernie5_5-tfq6\"))|    if (std.mem.eql(u8, cmd, \"moe-time\")) return @import(\"moe_time.zig\").run(gpu);\n&|" zig/tests/cuda/main.zig && echo "  moe-time hooks now: $(grep -c '"moe-time"' zig/tests/cuda/main.zig)"
r rbuild zig build compile-cuda-tests -Dnvcc=/usr/local/cuda-13.0/bin/nvcc -Dsm=121 -Doptimize=ReleaseSafe --summary line
f=$(ls -t $(find .zig-cache/o -name tf-cuda-test -type f -size +200M -mmin -60) 2>/dev/null | head -1); cp "$f" out/tf-cuda-test && ls -l out/tf-cuda-test | awk '{print "  runner", $5}'
TFL="-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20"
G="-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_121,code=sm_121"
if [ $n = main ]; then r fatbins zig build fatbins kernel-contract-fatbins -Dnvcc=/usr/local/cuda-13.0/bin/nvcc -Dsm=80,86,89,120,121 --prefix out/f130; imgs="mla moe_glue tfq6"; else
case $n in p1|p2|p5) imgs=tfq6;; p3) imgs=mla;; p4) imgs=moe_glue;; esac; fi
for img in $imgs; do case $img in tfq6) fl="-O3 --use_fast_math";; *) fl="-O3";; esac
  for v in 130:/usr/local/cuda-13.0 133:/usr/local/cuda-13.3; do d=${v#*:}; t=${v%%:*}
    [ $n = main ] && [ $t = 130 ] && continue
    $d/bin/nvcc -fatbin $TFL $fl -I zig/kernels/cuda $G -o out/f$t/$img.fatbin zig/kernels/cuda/$img.cu > out/nvcc$t-$img.log 2>&1; echo "  $img nvcc$t rc=$?"
  done; done
case $n in main|p2) /usr/local/cuda-13.0/bin/nvcc -cubin $TFL -O3 --use_fast_math -I zig/kernels/cuda -gencode=arch=compute_121,code=sm_121 -o out/tfq6.cubin zig/kernels/cuda/tfq6.cu && /usr/local/cuda-13.0/bin/cuobjdump -sass out/tfq6.cubin > out/tfq6.sass; echo "  sass rc=$?";; esac
