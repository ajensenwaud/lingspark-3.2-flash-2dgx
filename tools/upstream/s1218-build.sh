#!/usr/bin/env bash
# Inside qwen4spark-zig:0.17.0 with ~/up-ling/s1218 at /work: ReleaseSafe tf-cuda-test runners with nvcc 13.0 sm_121
# kernels for 11 and the new 12 (the newest one over 200 MB in each head's own cache), then 12's host checks. No GPU.
for h in 11 12; do
  cd /work/$h/tf || continue; mkdir -p out; echo "== $h"
  zig build compile-cuda-tests -Dnvcc=/usr/local/cuda-13.0/bin/nvcc -Dsm=121 -Doptimize=ReleaseSafe \
    --cache-dir /work/$h/rcache --summary line > out/rbuild.log 2>&1
  echo "$h build rc=$?"; tail -2 out/rbuild.log; grep -m5 "error:" out/rbuild.log
  cp "$(find /work/$h/rcache/o -name tf-cuda-test -type f -size +200M -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)" \
    out/tf-cuda-test && ls -l out/tf-cuda-test | awk '{print "runner", $5}'
done
cd /work/12/tf
r() { local n=$1; shift; "$@" > "out/$n.log" 2>&1; echo "12 $n rc=$?"; tail -2 "out/$n.log"; }
r fmt zig fmt --check $(cat /work/files12.txt)
r lean python3 tools/zig/lean_check.py
r envnames python3 tools/zig/env_names.py
r linghost zig build test-ling-host --summary failures
r host zig build test-cuda-host --summary failures
echo BUILD-DONE
