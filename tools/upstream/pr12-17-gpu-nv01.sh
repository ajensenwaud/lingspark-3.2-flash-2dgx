#!/usr/bin/env bash
# PRs 12-17 on one GB10 (nv01). Builds ReleaseSafe runners under the build lock, then under the GPU lock runs:
# ling-tp at TP=1 on 11-17 (plain decode and windows of 4), mla-k16w on 12, tfq6-expert-rows on 14, ling-lanes on 15
# (kept rows in their slot) and tf-ling-vision on 16 and 17 when LING_VISION_REF names the reference outputs.
# Not started. Run: setsid nohup ~/up-ling/s1217/gpu.sh > ~/up-ling/s1217/gpu.log 2>&1 < /dev/null &
set -u
S=$HOME/up-ling/s1217; O=$S/out; L=$HOME/ling32/locks; P=$HOME/models/Ling-3.2-flash-TFQ6-xt
VIS=${LING_VISION_DIR:-$HOME/models/Ling-3.2-flash}; REF=${LING_VISION_REF:-}
N130=/usr/local/cuda-13.0/bin/nvcc; mkdir -p "$O"
log() { echo "$(date +%T) $*" | tee -a "$O/gpu-run.log"; }
if [ -z "${UNDER_GPU_LOCK:-}" ]; then
  for h in 11 12 13 14 15 16 17; do
    steps="compile-cuda-tests"; [ $h -ge 16 ] && steps="$steps tf-ling-vision"
    # PR 10 lists main's ernie5_5_tfq6.zig, which #2340's base lacks: the runner's copy drops that line
    flock "$L/build.lock" docker run --rm --name s1217-rt-$h --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" -w "/work/$h/tf" \
      qwen4spark-zig:0.17.0 bash -c "[ -f zig/tests/cuda/ernie5_5_tfq6.zig ] || grep -rl ernie5_5_tfq6 zig/tests/cuda | xargs -r sed -i '/ernie5_5_tfq6/d';
        zig build $steps -Dnvcc=$N130 -Dsm=121 -Doptimize=ReleaseSafe --summary line &&
        cp \"\$(ls -t \$(find .zig-cache/o -name tf-cuda-test -type f -size +100M) | head -1)\" out/tf-cuda-test &&
        { [ ! -f zig-out/bin/tf-ling-vision ] || cp zig-out/bin/tf-ling-vision out/; }" > "$O/build$h.log" 2>&1
    log "runner $h rc=$?"
  done
  UNDER_GPU_LOCK=1 exec flock "$L/gpu.lock" "$0"
fi
for h in 11 12 13 14 15 16 17; do for w in 1 4; do
  (cd "$S/$h/tf" && ./out/tf-cuda-test ling-tp "$P" "$O/${h}_w$w.bin" --steps 64 --seed 7 --window $w > "$O/${h}_w$w.log" 2>&1)
  log "$h ling-tp window $w rc=$?"
done; done
(cd "$S/12/tf" && ./out/tf-cuda-test mla-k16w > "$O/12_mla-k16w.log" 2>&1); log "12 mla-k16w rc=$?"
(cd "$S/14/tf" && ./out/tf-cuda-test tfq6-expert-rows > "$O/14_tfq6-expert-rows.log" 2>&1); log "14 tfq6-expert-rows rc=$?"
(cd "$S/15/tf" && ./out/tf-cuda-test ling-lanes "$P" > "$O/15_ling-lanes.log" 2>&1); log "15 ling-lanes rc=$?"
for h in 16 17; do
  if [ -n "$REF" ]; then (cd "$S/$h/tf" && ./out/tf-ling-vision "$VIS" "$P" "$REF" > "$O/${h}_vision.log" 2>&1); log "$h tf-ling-vision rc=$?"
  else log "$h tf-ling-vision skipped: set LING_VISION_REF to the checkpoint's reference outputs"; fi
done
grep -H "RESULT" "$O"/1?_w?.log | tee -a "$O/gpu-run.log"; grep -h "SUMMARY" "$O"/1?_*.log | tee -a "$O/gpu-run.log"
log "GPU-DONE"
