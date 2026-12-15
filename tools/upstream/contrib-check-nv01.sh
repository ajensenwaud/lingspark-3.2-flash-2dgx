#!/usr/bin/env bash
# nv01: host checks on the CONTRIBUTING re-cut heads (contrib-check.sh in qwen4spark-zig:0.17.0) under the build lock,
# log check-c8.log. No GPU. Started by contrib-ship.sh after run 37's `done`.
set -u
S=$HOME/up-ling/c8; L=$HOME/ling32/locks; IMG=qwen4spark-zig:0.17.0; cd "$S"
test -f "$HOME/up-ling/r37/out/done" || { echo "run 37 has not finished"; echo C8-DONE; exit 1; }
exec 8> "$L/build.lock"; flock 8
docker run --rm --name contrib-c8 --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS="${HEADS:-2 4 5 9 10 11 12 13 14 15 16 17}" \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work $IMG \
  bash /work/contrib-check.sh > "$S/check-c8.log" 2>&1
grep -E "^==|rc=|err:|problems" "$S/check-c8.log"
echo C8-DONE
