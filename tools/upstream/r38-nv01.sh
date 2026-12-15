#!/usr/bin/env bash
# nv01, after the c8 host checks: main's sparse pool contract fix on the run-37 trees of main, 3 and 4 (they already
# carry the K32 tile fix), new ReleaseSafe runners, then the full kernel-contract on each. Ends with R38-DONE.
set -u
R=$HOME/up-ling/r37; L=$HOME/up-ling/r38.log
for n in main p3 p4; do (cd $R/$n/tf && patch -p1 --forward < $HOME/up-ling/sparsefix.diff) >> $L 2>&1; done
flock ~/ling32/locks/build.lock bash -c '
R=$HOME/up-ling/r37
for n in main p3 p4; do
  docker run --rm --name up38-$n --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g \
    -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -v $HOME/up-ling:/work -v $R/$n/tf:/work/base/tf -w /work/base/tf qwen4spark-zig:0.17.0 \
    bash -c "zig build compile-cuda-tests -Dnvcc=/usr/local/cuda-13.0/bin/nvcc -Dsm=121 -Doptimize=ReleaseSafe --summary line > out/rbuild38.log 2>&1; echo $n rbuild rc=\$?; f=\$(ls -t \$(find .zig-cache/o -name tf-cuda-test -type f -size +200M -mmin -60) | head -1); cp \"\$f\" out/tf-cuda-test38"
done' >> $L 2>&1
echo "free: $(free -g | awk '/Mem/{print $7}') GB" >> $L
flock ~/ling32/locks/gpu.lock bash -c '
R=$HOME/up-ling/r37
for n in main p3 p4; do
  (cd $R/$n/tf && timeout 7200 ./out/tf-cuda-test38 kernel-contract > out/contract38.log 2>&1; echo "$n contract rc=$?"; grep -E "^SUMMARY|^FAIL kernel-contract|panic" out/contract38.log | head -6)
done' >> $L 2>&1
echo R38-DONE >> $L
