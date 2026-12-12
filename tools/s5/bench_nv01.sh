#!/bin/bash
# bench.sh (nv01): host tests in the image, then the draft-step kernel benches on the GPU under the lock.
cd ~/ling32-draft
IMG=qwen4spark-zig:0.17.0
docker run --rm --name ling32test-draft --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=64g -v $HOME/ling32-draft/tf:/work -w /work $IMG bash -c "zig build test-ling test-ling-host test-environment-host -j16 --summary failures" > host.log 2>&1; echo "host rc=$?" >> host.log
G="docker run --rm --name ling32bench-draft --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $HOME/ling32-draft/tf:/work -w /work --entrypoint /work/zig-out/bin/tf-cuda-test $IMG"
flock ~/ling32/locks/gpu.lock bash -c "$G tfq6-rows-bench > tfq6.log 2>&1; echo rc=\$? >> tfq6.log; $G mla-rows-bench > mla.log 2>&1; echo rc=\$? >> mla.log"
echo BENCH-DONE >> mla.log
