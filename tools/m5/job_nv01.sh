#!/bin/bash
# nv01: build ~/ling32-graphs/tf; with "bench", ling-shared-bench under the GPU lock; with "host", the host tests
cd ~/ling32-graphs
IMG=qwen4spark-zig:0.17.0
BUILD="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v $HOME/ling32-graphs/tf:/work -w /work $IMG"
for step in "$@"; do case $step in
build)
  flock ~/ling32/locks/build.lock $BUILD bash -c "NVCC=\$(which nvcc); zig build install native -j16 -Dnvcc=\$NVCC -Dtp-nvcc=\$NVCC -Dsm=121 --prefix /work/zig-out --summary failures" > out/build.log 2>&1
  rc=$?; echo "build rc=$rc"; tail -40 out/build.log; [ $rc = 0 ] || exit 1 ;;
bench)
  flock ~/ling32/locks/gpu.lock docker run --rm --gpus all --name graphs-bench --user $(id -u):$(id -g) -e HOME=/tmp \
    -v $HOME/ling32-graphs:/w -v $HOME/models/Ling-3.2-flash-TFQ6-xt:/m:ro -w /w $IMG \
    tf/zig-out/bin/tf-cuda-test ling-shared-bench /m > out/bench.log 2>&1
  echo "bench rc=$?"; grep -E "RESULT|PASS|FAIL|error|graphs" out/bench.log | tail -60 ;;
host)
  flock ~/ling32/locks/build.lock $BUILD bash -c "zig build test-ling test-ling-host test-environment-host --summary failures" > out/host.log 2>&1
  echo "host rc=$?"; tail -30 out/host.log ;;
esac; done
echo JOB-DONE
