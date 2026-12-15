#!/usr/bin/env bash
# Host checks for the re-cut PRs 12-17 after the fixes, in qwen4spark-zig:0.17.0. No GPU.
r() { local n=$1; shift; "$@" > "out/$n.log" 2>&1; local rc=$?; echo "$n rc=$rc"; tail -3 "out/$n.log" | sed "s/^/  $n: /"; }
for h in ${HEADS:-12 13 14 15 16 17}; do
  cd /work/$h/tf; mkdir -p out; rm -f out/*.log; echo "== $h"
  r fmt zig fmt --check $(cat /work/files$h.txt)
  r lean python3 tools/zig/lean_check.py
  r envnames python3 tools/zig/env_names.py
  r linghost zig build test-ling-host --summary failures
  grep -rqs '"test-ling-video-host"' zig/build build.zig && r lingvideo zig build test-ling-video-host --summary failures
  r host zig build test-cuda-host --summary failures
  r cudatests zig build compile-cuda-tests --summary line
  grep -h "error:" out/*.log | sort -u | head -20 | sed "s/^/  err: /"
done
echo CHECK-DONE
