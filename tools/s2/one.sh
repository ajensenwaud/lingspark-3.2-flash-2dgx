#!/bin/bash
# one.sh OUT cmd...: a one-GPU tf-cuda-test command on gx10 under the GPU lock (kernel contracts, the kernel bench).
out=runs/$1; shift
cd ~/ling32-verify
RUN_ENV="${XENV:-}" ./run.sh ling32ver-r0 tf/zig-out/bin/tf-cuda-test "$@" > $out.log 2>&1
echo "rc=$?"; grep -h "SUMMARY\|FAIL\|PASS\|BENCH\|error" $out.log | cut -c1-300 | tail -80
