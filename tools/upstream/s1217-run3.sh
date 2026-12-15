#!/usr/bin/env bash
# nv01 rerun after the 15 December fixes (tf_ling_kvb records, the vision bar, 16-17's limits images, the lanes slice):
# runners for 12, 15, 16, 17, then the failed checks under the GPU lock, then the host checks on 12-17 under the
# build lock. As ~/up-ling/s1217/run3.sh; log run3.log. Builds and GPU runs never overlap.
set -u
S=$HOME/up-ling/s1217; L=$HOME/ling32/locks; cd "$S"
cp -a out out.run2
HEADS="12 15 16 17" LING_VISION_REF=$HOME/ling32-vision/ref \
  ONLY="12_limits130 12_limits133 16_limits130 16_limits133 17_limits130 17_limits133 15_ling-lanes 16_vision 17_vision" \
  ./gpu.sh all
flock "$L/build.lock" docker run --rm --name s1217-check --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS="12 13 14 15 16 17" \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work qwen4spark-zig:0.17.0 bash /work/check12.sh > check-r3.log 2>&1
echo "host checks rc=$?"; echo RUN3-DONE
