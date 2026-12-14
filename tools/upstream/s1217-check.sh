#!/usr/bin/env bash
# Host checks for PRs 12-17 and up-ling-11, in qwen4spark-zig:0.17.0. No GPU.
N130=/usr/local/cuda-13.0/bin/nvcc
r() { local n=$1; shift; "$@" > "out/$n.log" 2>&1; local rc=$?; echo "$n rc=$rc"; tail -4 "out/$n.log" | sed "s/^/  $n: /"; }
for h in 11 12 13 14 15 16 17; do
  cd /work/$h/tf; mkdir -p out; echo "== $h"
  [ -f /work/files$h.txt ] && r fmt zig fmt --check $(cat /work/files$h.txt)
  r lean python3 tools/zig/lean_check.py
  r envnames python3 tools/zig/env_names.py
  r linghost zig build test-ling-host --summary failures
  [ $h = 17 ] && r lingvideo zig build test-ling-video-host --summary failures
  r host zig build test-cuda-host --summary failures
  r cudatests zig build compile-cuda-tests --summary line
  # PR 10 lists main's ernie5_5_tfq6.zig, which #2340's base lacks: drop that line in this copy only to compile Ling
  if [ ! -f zig/tests/cuda/ernie5_5_tfq6.zig ]; then grep -rl ernie5_5_tfq6 zig/tests/cuda | xargs -r sed -i '/ernie5_5_tfq6/d'; r cudatests2 zig build compile-cuda-tests --summary line; grep -h "error:" out/cudatests2.log | head -20 | sed "s/^/  err: /"; fi
done
cd /work/17/tf; echo "== usage"
for sm in 80 86 89 120 121; do for f in ling_glue ling_rope3; do
  $N130 -cubin -arch=sm_$sm -O3 -std=c++17 -I zig/kernels/cuda -o /tmp/$f.$sm.cubin zig/kernels/cuda/$f.cu 2>/dev/null && /usr/local/cuda-13.0/bin/cuobjdump -res-usage /tmp/$f.$sm.cubin | grep -A1 -E "tf_ling_(kvb|rope3)" | sed "s/^/sm_$sm $f: /"
done; done
echo CHECK-DONE
