#!/bin/bash
# PRs 9-11 on gx10 (rank 0) and gx11 (rank 1), from the trees ~/up-tp2/build.sh built on gx10 (tf = 11, pr10, pr9;
# zig-out copied to gx11). Each GPU run holds the GPU lock of the node it uses.
#   tp:        ling-tp at TP=2 on the TFQ6 pack for each head, plain and with windows of four rows.
#   contracts: PR 10's kernel contracts on one GB10 (gx10).
#   serve:     11 served at TP=2 with --mtp-drafts 2, then 0: mtp_probe.py's short prompts, drafted and plain arms.
# Run from gx10:  ~/up-tp2/run.sh [tp|contracts|serve]...   (all three when no argument)
set -u
R=$HOME/up-tp2; O=$R/out; P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock; mkdir -p "$O"
PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft; IMG=qwen4spark-zig:0.17.0
log() { echo "$(date +%T) $*" | tee -a "$O/run.log"; }
run() {  # RANK IFNAME HCA DIR ARGS...: one container a rank, holding that node's GPU lock
  local r=$1 ifn=$2 hca=$3 d=$4; shift 4
  echo "flock $L docker run --rm --name up-tp2-r$r --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK" \
    "--ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp -e TF_LING_RANK=$r -e TF_LING_WORLD=2" \
    "-e NCCL_COMM_ID=10.100.240.1:29711 -e NCCL_IB_GID_INDEX=3 -e NCCL_SOCKET_IFNAME=$ifn -e NCCL_IB_HCA=$hca" \
    "-e TF_RANK_SECRET_FILE=/w/rank.secret -v $PACK:/model:ro -v $R:/w -w /w/$d --entrypoint /w/$d/zig-out/bin/tf-cuda-test" \
    "$IMG $*"
}
tp() {
  source "$HOME/ling32-exact/both.sh"
  for d in pr9 pr10 tf; do for w in 1 4; do
    ssh -n "$P1" "$(run 1 enp1s0f1np1 rocep1s0f1 $d ling-tp /model /tmp/r1.bin --steps 64 --seed 7 --window $w)" \
      > "$O/tp2_${d}_w${w}_r1.log" 2>&1 &
    r1=$!
    s=$(date +%s)
    eval "$(run 0 enp1s0f0np0 rocep1s0f0 $d ling-tp /model /w/out/tp2_${d}_w$w.bin --steps 64 --seed 7 --window $w)" \
      > "$O/tp2_${d}_w$w.log" 2>&1
    log "ling-tp $d window $w rank 0 rc=$? $(( $(date +%s) - s )) s"
    wait $r1; log "ling-tp $d window $w rank 1 rc=$?"
  done; done
  grep -H "RESULT\|PASS\|FAIL\|error" "$O"/tp2_*_w?.log | tee -a "$O/run.log"
}
contracts() {
  for t in tfq6-rows-contract tfq6-expert-rows moe-glue; do
    flock "$L" docker run --rm --name up-tp2-c --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$R:/w" -w /w/pr10 \
      --entrypoint /w/pr10/zig-out/bin/tf-cuda-test $IMG $t > "$O/pr10_$t.log" 2>&1
    log "pr10 $t rc=$?"
  done
}
serve() {  # $1 drafts
  W=$R PACK=$PACK EXTRA_ARGS="--mtp-drafts $1" "$HOME/ling32-exact/serve4.sh" start 32768 1 2>&1 | tee -a "$O/serve_d$1.log"
  cp "$R/serve-r0.log" "$O/serve_d$1-r0.log"
  python3 "$HOME/ling32-exact/mtp_probe.py" http://127.0.0.1:8921 "$O/probe_d$1.json" --arms mtp,plain \
    --prompts chat,code,agent,report,rust,zh --tokens 512 --docs "$R/tf/docs" --tag "drafts$1" 2>&1 | tee "$O/probe_d$1.log"
  log "probe drafts $1 rc=${PIPESTATUS[0]}"
  "$HOME/ling32-exact/serve4.sh" stop
  scp -q "$P1:up-tp2/serve-r1.log" "$O/serve_d$1-r1.log"
}
for step in ${@:-tp contracts serve}; do
  case $step in
    tp) tp ;; contracts) contracts ;; serve) serve 2; serve 0 ;;
  esac
done
log "DONE"
