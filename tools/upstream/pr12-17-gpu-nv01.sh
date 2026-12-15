#!/usr/bin/env bash
# PRs 12-17 on one GB10 (nv01). As ~/up-ling/s1217/gpu.sh: `gpu.sh all` builds every head's ReleaseSafe runner under
# the build lock (rt.sh, from tools/upstream/s1217-rt.sh), then runs the checks under the GPU lock, each in Docker.
# GB10 memory is shared, so no GPU run overlaps a build (a ling-tp run beside a build was killed for memory).
#   12, 17 ling-contract (gates 1-4 with tf_ling_kvb against the lane and its control), mla-k16w and ling-mla
#   12, 16, 17  kernel-contract-limits on nvcc 13.0 and 13.3 fatbins of each head's Ling, MLA, MoE glue and TFQ6
#               images over PR 1's main fatbins
#   14 tfq6-expert-rows, 15 ling-lanes on layers 0-7, 16 and 17 tf-ling-vision against the checkpoint's outputs
# The whole pack (174 GB) does not fit one GB10's 128 GB: model runs take a layer slice (SLICE), and `t` refuses a
# ling-tp or ling-lanes run without one. Whole-model digests come from the TP=2 runs on gx10 and gx11.
# `tp` (not part of `all`): 11-17 ling-tp at TP=1 on the slice, plain decode and windows of 4, 64 greedy steps.
# ONLY="12_limits130 15_ling-lanes ..." runs just those checks; HEADS picks the runners `all` builds.
# Run: setsid nohup ~/up-ling/s1217/gpu.sh all > ~/up-ling/s1217/gpu.log 2>&1 < /dev/null &
set -u
S=$HOME/up-ling/s1217; O=$S/out; L=$HOME/ling32/locks; P=$HOME/models/Ling-3.2-flash-TFQ6-xt
VIS=${LING_VISION_DIR:-$P/vision}; REF=${LING_VISION_REF:-$HOME/ling32-vision/ref}; MAIN=$HOME/up-ling/h1/tf/out/f130/fatbin
SLICE=0,1,2,3,4,5,6,7; IMG=qwen4spark-zig:0.17.0
DR="docker run --rm --gpus all --name s1217-gpu --user $(id -u):$(id -g) -e HOME=/tmp -v $S:$S -v $P:$P:ro -v $VIS:$VIS:ro"
DR="$DR -v $MAIN:$MAIN:ro -v $REF:$REF:ro $IMG"
mkdir -p "$O"
log() { echo "$(date +%T) $*" | tee -a "$O/gpu-run.log"; }
t() {
  local n=$1; shift
  case " ${ONLY:-$n} " in *" $n "*) ;; *) return;; esac
  case " $* " in *" ling-tp "*|*" ling-lanes "*) [[ " $* " == *" --layers "* ]] || { log "$n refused: no layer slice"; return; };; esac
  $DR bash -c 'cd "$1" && shift && exec "$@"' - "$PWD" "$@" > "$O/$n.log" 2>&1; log "$n rc=$?"
}
case "${1:-}" in
all)
  for h in ${HEADS:-12 16 17 14 15 13}; do
    flock "$L/build.lock" docker run --rm --name s1217-rt$h --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS=$h \
      -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
      -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work $IMG bash /work/rt.sh > "$S/rt$h.log" 2>&1
    log "runner $h: $(grep -h 'build rc\|runner\|fatbins' "$S/rt$h.log" | tr '\n' ' ')"
  done
  flock "$L/gpu.lock" "$0" checks; log "GPU-DONE";;
checks)
  log "free before the GPU runs: $(free -g | awk '/Mem/ {print $7}') GB available"
  for h in 12 17; do cd "$S/$h/tf"; t ${h}_ling-contract ./out/tf-cuda-test ling-contract
    t ${h}_mla-k16w ./out/tf-cuda-test mla-k16w; t ${h}_ling-mla ./out/tf-cuda-test ling-mla; done
  for h in 12 16 17; do cd "$S/$h/tf"; for v in 130 133; do
    rm -rf out/g$v; mkdir -p out/g$v; cp "$MAIN"/*.fatbin out/g$v/; cp out/f$v/*.fatbin out/g$v/
    t ${h}_limits$v ./out/tf-cuda-test kernel-contract-limits out/g$v; done; done
  cd "$S/14/tf" && t 14_tfq6-expert-rows ./out/tf-cuda-test tfq6-expert-rows
  cd "$S/15/tf" && t 15_ling-lanes ./out/tf-cuda-test ling-lanes "$P" "$O/15_lanes.bin" --layers $SLICE
  for h in 16 17; do cd "$S/$h/tf" && t ${h}_vision ./out/tf-ling-vision "$VIS" "$P" "$REF"; done;;
tp)
  for h in 11 12 13 14 15 16 17; do cd "$S/$h/tf" || continue; for w in 1 4; do
    t ${h}_w$w ./out/tf-cuda-test ling-tp "$P" "$O/${h}_w$w.bin" --layers $SLICE --steps 64 --seed 7 --window $w; done; done
  grep -H "RESULT" "$O"/1?_w?.log | tee -a "$O/gpu-run.log";;
esac
