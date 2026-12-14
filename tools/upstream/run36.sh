#!/usr/bin/env bash
# PRs 3-6: host checks and runners under the build lock, then GPU receipts under the GPU lock. nv01 only.
cd ~/up-ling; mkdir -p out36
flock ~/ling32/locks/build.lock bash -c '
for n in 3 4 6 5; do
  if [ $n = 5 ]; then m=/work/fix/tf; c=$HOME/up-ling/fix/tf/.zig-cache; else m=/work/base/tf; c=$HOME/up-ling/base/tf/.zig-cache; fi
  docker run --rm --name up36-p$n --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -v $HOME/up-ling:/work -v $HOME/up-ling/p$n/tf:$m -v $c:$m/.zig-cache -w $m qwen4spark-zig:0.17.0 bash /work/s2in.sh $n
done' > out36/build.log 2>&1
flock ~/ling32/locks/gpu.lock bash -c '
cd ~/up-ling
for n in 3 4 5; do for v in 130 133; do d=p$n/tf/out/g$v; mkdir -p $d; cp h1/tf/out/f130/fatbin/*.fatbin $d/; cp p$n/tf/out/f$v/*.fatbin $d/; done; done
cd p3/tf; for v in 130 133; do ./out/tf-cuda-test kernel-contract-limits out/g$v > out/limits$v.log 2>&1; echo "p3 limits$v rc=$?"; done
./out/tf-cuda-test mla-k16w > out/k16w.log 2>&1; echo "p3 mla-k16w rc=$?"
./out/tf-cuda-test kernel-contract > out/contract.log 2>&1; echo "p3 kernel-contract rc=$?"
./out/tf-cuda-test mla-time > out/time.log 2>&1; echo "p3 mla-time rc=$?"
cd ../../p4/tf; for v in 130 133; do ./out/tf-cuda-test kernel-contract-limits out/g$v > out/limits$v.log 2>&1; echo "p4 limits$v rc=$?"; done
./out/tf-cuda-test kernel-contract > out/contract.log 2>&1; echo "p4 kernel-contract rc=$?"
cd ../../p5/tf; for v in 130 133; do ./out/tf-cuda-test kernel-contract-limits out/g$v > out/limits$v.log 2>&1; echo "p5 limits$v rc=$?"; done
./out/tf-cuda-test tfq6-expert-rows > out/experts.log 2>&1; echo "p5 tfq6-expert-rows rc=$?"
./out/tf-cuda-test tfq6-rows-contract > out/rows.log 2>&1; echo "p5 tfq6-rows-contract rc=$?"
' > out36/gpu.log 2>&1
echo done > out36/done
