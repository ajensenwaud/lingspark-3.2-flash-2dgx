#!/usr/bin/env bash
# PRs 1-6 rebased on main 92e090462, and main itself: builds under the build lock, then GPU checks under the GPU lock.
# nv01 only. Trees in ~/up-ling/r37/<name>/tf (git archive of each head); logs in each tree's out/ and r37/out/.
R=$HOME/up-ling/r37; cd $R; mkdir -p out
flock ~/ling32/locks/build.lock bash -c '
R=$HOME/up-ling/r37
for n in main p1 p2 p3 p4 p5 p6; do
  docker run --rm --name up37-$n --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g \
    -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -v $HOME/up-ling:/work -v $R/$n/tf:/work/base/tf -v $HOME/up-ling/base/tf/.zig-cache:/work/base/tf/.zig-cache \
    -w /work/base/tf qwen4spark-zig:0.17.0 bash /work/r37/s37in.sh $n
done' > out/build.log 2>&1
echo built > out/built
flock ~/ling32/locks/gpu.lock bash -c '
R=$HOME/up-ling/r37; cd $R
for n in main p1 p2 p3 p4 p5; do for v in 130 133; do d=$n/tf/out/g$v; mkdir -p $d; cp main/tf/out/f130/fatbin/*.fatbin $d/; cp $n/tf/out/f$v/*.fatbin $d/ 2>/dev/null; done; done
x() { local n=$1 t=$2; shift 2; (cd $R/$n/tf && timeout 7200 ./out/tf-cuda-test "$@" > out/$t.log 2>&1; echo "$n $t rc=$?"; grep -E "^SUMMARY|problems|MLA-TIME|MOE-TIME" out/$t.log | tail -12 | sed "s/^/  /"); }
for n in main p1 p2 p3 p4 p5; do x $n limits130 kernel-contract-limits out/g130; x $n limits133 kernel-contract-limits out/g133; done
x p1 rows tfq6-rows-contract
x p2 rows tfq6-rows-contract; x p2 experts tfq6-expert-rows
x p5 rows tfq6-rows-contract; x p5 experts tfq6-expert-rows
x p3 k16w mla-k16w; x p3 time mla-time
x p4 time moe-time
x main contract kernel-contract; x p3 contract kernel-contract; x p4 contract kernel-contract
' > out/gpu.log 2>&1
echo done > out/done
