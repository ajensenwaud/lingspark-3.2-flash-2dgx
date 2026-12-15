#!/usr/bin/env bash
# nv01, after recut-comments.py (trees patched with c5-N.patch, checked against c5.sums): the host checks on 12-17
# (check12.sh) under the build lock, log check-r6.log. No GPU.
set -u
S=$HOME/up-ling/s1217; L=$HOME/ling32/locks; IMG=qwen4spark-zig:0.17.0; cd "$S"
sha256sum -c --quiet c5.sums || { echo "tree check FAILED"; echo RUN6-DONE; exit 1; }
echo "trees match the new heads"
exec 8> "$L/build.lock"; flock 8
docker run --rm --name s1217-check6 --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS="12 13 14 15 16 17" \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work $IMG \
  bash /work/check12.sh > "$S/check-r6.log" 2>&1
grep -E "^==|rc=|err:|problems" "$S/check-r6.log"
echo RUN6-DONE
