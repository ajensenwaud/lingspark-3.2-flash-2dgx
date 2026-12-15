#!/usr/bin/env bash
# PRs 12-17 on one GB10 (nv01). As ~/up-ling/s1217/gpu.sh: `gpu.sh all` builds every head's ReleaseSafe runner under
# the build lock (rt.sh, from tools/upstream/s1217-rt.sh), then runs the checks under the GPU lock. GB10 memory is
# shared, so no GPU run overlaps a build (a ling-tp run beside a build was killed for memory).
#   12, 17 ling-contract (gates 1-4 with tf_ling_kvb against the lane and its control), mla-k16w and ling-mla
#   12, 16, 17  kernel-contract-limits on nvcc 13.0 and 13.3 fatbins of the Ling images over PR 1's main fatbins
#   14 tfq6-expert-rows, 15 ling-lanes, 16 and 17 tf-ling-vision against the checkpoint's outputs in LING_VISION_REF
#   then 11-17 ling-tp at TP=1 on the whole pack, plain decode and windows of 4, 64 greedy steps
# Run: setsid nohup ~/up-ling/s1217/gpu.sh all > ~/up-ling/s1217/gpu.log 2>&1 < /dev/null &
set -u
S=$HOME/up-ling/s1217; O=$S/out; L=$HOME/ling32/locks; P=$HOME/models/Ling-3.2-flash-TFQ6-xt
VIS=${LING_VISION_DIR:-$P/vision}; REF=${LING_VISION_REF:-$HOME/ling32-vision/ref}; MAIN=$HOME/up-ling/h1/tf/out/f130/fatbin
mkdir -p "$O"
log() { echo "$(date +%T) $*" | tee -a "$O/gpu-run.log"; }
t() { local n=$1; shift; "$@" > "$O/$n.log" 2>&1; log "$n rc=$?"; }
case "${1:-}" in
all)
  for h in ${HEADS:-12 16 17 14 15 11 13}; do
    flock "$L/build.lock" docker run --rm --name s1217-rt$h --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS=$h \
      -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
      -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work qwen4spark-zig:0.17.0 bash /work/rt.sh > "$S/rt$h.log" 2>&1
    log "runner $h: $(grep -h 'build rc\|runner\|fatbins' "$S/rt$h.log" | tr '\n' ' ')"
  done
  flock "$L/gpu.lock" "$0" checks; flock "$L/gpu.lock" "$0" tp; log "GPU-DONE";;
checks)
  for h in 12 17; do cd "$S/$h/tf"; t ${h}_ling-contract ./out/tf-cuda-test ling-contract
    t ${h}_mla-k16w ./out/tf-cuda-test mla-k16w; t ${h}_ling-mla ./out/tf-cuda-test ling-mla; done
  for h in 12 16 17; do cd "$S/$h/tf"; for v in 130 133; do
    rm -rf out/g$v; mkdir -p out/g$v; cp "$MAIN"/*.fatbin out/g$v/; cp out/f$v/*.fatbin out/g$v/
    t ${h}_limits$v ./out/tf-cuda-test kernel-contract-limits out/g$v; done; done
  cd "$S/14/tf" && t 14_tfq6-expert-rows ./out/tf-cuda-test tfq6-expert-rows
  cd "$S/15/tf" && t 15_ling-lanes ./out/tf-cuda-test ling-lanes "$P" "$O/15_lanes.bin"
  for h in 16 17; do cd "$S/$h/tf" && t ${h}_vision ./out/tf-ling-vision "$VIS" "$P" "$REF"; done;;
tp)
  for h in 12 11 13 14 15 16 17; do cd "$S/$h/tf" || continue; for w in 1 4; do
    t ${h}_w$w ./out/tf-cuda-test ling-tp "$P" "$O/${h}_w$w.bin" --steps 64 --seed 7 --window $w; done; done
  grep -H "RESULT" "$O"/1?_w?.log | tee -a "$O/gpu-run.log";;
esac
