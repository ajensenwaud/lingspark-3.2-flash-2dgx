#!/bin/bash
# one.sh OUT cmd...: a one-GPU tf-cuda-test command on gx10 (kernel contracts), log in ~/ling32-dexact/out/OUT.log.
out=out/$1; shift
cd ~/ling32-dexact
RUN_ENV="${XENV:-}" ./job.sh ling32dx-r0 /w/tf/zig-out/bin/tf-cuda-test "$@" > $out.log 2>&1
echo "$(basename $out) rc=$?"; grep -h "SUMMARY\|FAIL\|PASS\|BENCH\|error" $out.log | cut -c1-300 | tail -40
