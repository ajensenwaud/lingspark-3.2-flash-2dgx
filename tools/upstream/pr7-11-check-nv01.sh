#!/usr/bin/env bash
# Host checks for PRs 7-11 and #2340's head; ReleaseSafe runners with kernels for pr9-pr11. No GPU.
N130=/usr/local/cuda-13.0/bin/nvcc
r() { local n=$1; shift; "$@" > "out/$n.log" 2>&1; local rc=$?; echo "$n rc=$rc"; tail -3 "out/$n.log" | sed "s/^/  $n: /"; }
for h in base pr7 pr8 pr9 pr10 pr11; do
  cd /work/$h/tf; mkdir -p out; echo "== $h"
  if [ -f /work/files${h#pr}.txt ]; then r fmt zig fmt --check $(cat /work/files${h#pr}.txt); fi
  r lean python3 tools/zig/lean_check.py
  r envnames python3 tools/zig/env_names.py
  r host zig build test-cuda-host --summary failures
  r cudatests zig build compile-cuda-tests --summary line
done
for h in pr9 pr10 pr11; do
  cd /work/$h/tf; echo "== runner $h"
  r rbuild zig build compile-cuda-tests -Dnvcc=$N130 -Dsm=121 -Doptimize=ReleaseSafe --summary line
  cp "$(ls -t $(find .zig-cache/o -name tf-cuda-test -type f -size +100M) | head -1)" out/tf-cuda-test && echo "$h runner ok $(stat -c %s out/tf-cuda-test)"
done
