#!/usr/bin/env bash
# nv01: host checks on the PR 14 re-cut heads 14-17 (contrib-check.sh in qwen4spark-zig:0.17.0) after the c8 queue
# writes C8-DONE, under the build lock; log check-c9.log, ends C9-DONE. No GPU.
set -u
S=$HOME/up-ling/c9; L=$HOME/ling32/locks; IMG=qwen4spark-zig:0.17.0; cd "$S"
timeout 36000 tail -n +1 -F "$HOME/up-ling/c8/run.log" 2> /dev/null | grep -m1 -q C8-DONE || { echo "no C8-DONE"; echo C9-DONE; exit 1; }
for h in 14 15 16 17; do [ -d $h/tf ] || tar xzf $h.tgz; done
exec 8> "$L/build.lock"; flock 8
docker run --rm --name contrib-c9 --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS="14 15 16 17" \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work $IMG \
  bash /work/contrib-check.sh > "$S/check-c9.log" 2>&1
grep -E "^==|rc=|err:|problems" "$S/check-c9.log"
echo C9-DONE
