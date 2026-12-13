#!/bin/bash
# gate.sh (nv01): the multi-stream expert bench, then ling-lanes on 8 layers with TF_LING_MULTI off and draft,
# under the GPU lock; then the host tests (no GPU).
set -u
W=$HOME/ling32-multi; O=$W/out; mkdir -p $O
DR="docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off -e TF_LING_TFQ6_WINDOW=group"
DR="$DR -v $W:/w -v $HOME/models/Ling-3.2-flash-TFQ6-xt:/m:ro -w /w"
IMG=qwen4spark-zig:0.17.0
exec 9> $HOME/ling32/locks/gpu.lock; flock 9
$DR --name multi-bench $IMG tf/zig-out/bin/tf-cuda-test ling-multi-bench > $O/bench.log 2>&1; echo "bench rc=$?"
for arm in off draft; do
  $DR --name multi-lanes -e TF_LING_MULTI=$arm $IMG tf/zig-out/bin/tf-cuda-test ling-lanes /m /w/out/lanes-$arm.out \
    --layers 0,1,2,3,4,5,6,7 > $O/lanes-$arm.log 2>&1; echo "lanes $arm rc=$?"
done
flock -u 9
docker run --rm --name multi-host --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global \
  --cpus=16 --memory=48g -v $W/tf:/work -w /work $IMG bash -c "zig build test-ling test-ling-host test-environment-host --summary failures" > $O/host.log 2>&1
echo "host rc=$?"
echo DONE
