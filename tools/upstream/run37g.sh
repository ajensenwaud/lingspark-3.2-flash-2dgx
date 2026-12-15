#!/usr/bin/env bash
# GPU half of run37.sh, restarted on its own: waits for the build phase, then runs under the GPU lock.
# Order: the PRs' own tests and timings first, then limits, then the full kernel-contract on 3 and 4 (two jobs each).
R=$HOME/up-ling/r37; cd $R
flock ~/ling32/locks/build.lock true
flock ~/ling32/locks/gpu.lock bash -c '
R=$HOME/up-ling/r37; cd $R; free -g | sed -n 2p
for n in main p1 p2 p3 p4 p5; do for v in 130 133; do d=$n/tf/out/g$v; mkdir -p $d; cp main/tf/out/f130/fatbin/*.fatbin $d/; cp $n/tf/out/f$v/*.fatbin $d/ 2>/dev/null; done; done
x() { local n=$1 t=$2; shift 2; (cd $R/$n/tf && timeout 5400 ./out/tf-cuda-test "$@" > out/$t.log 2>&1; echo "$n $t rc=$?"; grep -E "^SUMMARY|problems|MLA-TIME|MOE-TIME|^FAIL" out/$t.log | tail -14 | sed "s/^/  /"); }
x p1 rows tfq6-rows-contract
x p2 rows tfq6-rows-contract; x p2 experts tfq6-expert-rows
x p5 rows tfq6-rows-contract; x p5 experts tfq6-expert-rows
x p3 k16w mla-k16w; x p3 time mla-time
x p4 time moe-time
x p4 contractmoe kernel-contract moe
for n in main p1 p2 p3 p4 p5; do x $n limits130 kernel-contract-limits out/g130; x $n limits133 kernel-contract-limits out/g133; done
x p3 contract kernel-contract --jobs 2; x p4 contract kernel-contract --jobs 2
' > out/gpu.log 2>&1
echo done > out/done
