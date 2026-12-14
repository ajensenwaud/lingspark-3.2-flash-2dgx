#!/bin/bash
# PRs 12-17 at TP=2 on gx10 (rank 0) and gx11 (rank 1): ling-tp on the TFQ6 pack, plain decode and windows of 4, on
# 11 (the base) to 17, with the runners pr12-17-gpu-nv01.sh built on nv01. Waits until the GPU lock is free on both
# nodes, then holds both for the runs. Not started; run from gx10:
#   setsid nohup ~/up-ling-s1217/pr12-17-tp2-gx10.sh > /dev/null 2>&1 < /dev/null &
set -u
R=$HOME/up-ling-s1217; O=$R/out; P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock; mkdir -p "$O"
source "$HOME/ling32-recipe/scripts/config.sh"   # IMAGE, MASTER, PACK_DIR, NCCL_IFNAME, NCCL_HCA, NCCL_GID
log() { echo "$(date +%T) $*" | tee -a "$O/run.log"; }
both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }
for h in 11 12 13 14 15 16 17; do
  mkdir -p "$R/$h"; scp -q "nv01:up-ling/s1217/$h/tf/out/tf-cuda-test" "$R/$h/" || { log "FAIL: no $h runner on nv01"; exit 1; }
  ssh -n "$P1" "mkdir -p $R/$h" && scp -q "$R/$h/tf-cuda-test" "$P1:$R/$h/"
done
for i in $(seq 1 1440); do both_free && break; sleep 60; done
both_free || { log "FAIL: the GPU locks stayed busy"; exit 1; }
run() {  # $1 rank, then the runner's arguments; one container a rank with the pack and runners mounted
  local env="-e TF_LING_RANK=$1 -e TF_LING_WORLD=2 -e NCCL_COMM_ID=$MASTER:29511 -e NCCL_SOCKET_IFNAME=$NCCL_IFNAME"
  env="$env -e NCCL_IB_HCA=$NCCL_HCA -e NCCL_IB_GID_INDEX=$NCCL_GID"; shift
  echo "flock $L docker run --rm --gpus all --network host --ipc host --privileged $env -v $R:$R -v $PACK_DIR:/pack:ro --entrypoint '' $IMAGE $*"
}
for h in 11 12 13 14 15 16 17; do for w in 1 4; do
  ssh -n "$P1" "$(run 1 $R/$h/tf-cuda-test ling-tp /pack /tmp/r1.bin --steps 64 --seed 7 --window $w)" > "$O/${h}_w${w}_r1.log" 2>&1 &
  r1=$!
  eval "$(run 0 $R/$h/tf-cuda-test ling-tp /pack $O/${h}_w$w.bin --steps 64 --seed 7 --window $w)" > "$O/${h}_w$w.log" 2>&1
  log "$h window $w rank 0 rc=$?"; wait "$r1"; log "$h window $w rank 1 rc=$?"
done; done
grep -H RESULT "$O"/1?_w?.log | tee -a "$O/run.log"; log "TP2-DONE"
