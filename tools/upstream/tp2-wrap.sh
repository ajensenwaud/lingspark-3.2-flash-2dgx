#!/bin/bash
# tp2-wrap.sh ZO XENV serve MODEL ARGS...: stands in for tensorfold-native so tools/perf_receipt.py can launch a TP=2
# pair. Rank 0 runs here and rank 1 on gx11, as serve4.sh does, from ZO/zig-out (same path on both nodes); MODEL is
# replaced by the pack, ARGS (host, port, --prompt-cache-gib 0, the tool's --serve-arg values) go to both ranks. XENV
# is extra docker -e flags. Each rank holds its node's GPU lock for its container's life; SIGTERM removes both.
set -u
ZO=$1; XENV=$2; shift 4
ARGS="$*"
P1=10.100.240.2; IMG=qwen4spark-zig:0.17.0; T=rc-tp2
PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29701 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
NC="$NC -e TENSORFOLD_MEMORY_RESERVE_GIB=5 $XENV"
run() {  # RANK IFNAME HCA
  echo "docker run --rm --name $T-r$1 --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK" \
    "--ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$1 -e NCCL_SOCKET_IFNAME=$2" \
    "-e NCCL_IB_HCA=$3 -v $PACK:/model:ro -v $ZO:/w --entrypoint /w/zig-out/native/bin/tensorfold-native $IMG" \
    "serve /model $ARGS"
}
stop() { docker rm -f $T-r0 > /dev/null 2>&1; ssh -n $P1 docker rm -f $T-r1 > /dev/null 2>&1; }
trap 'stop; exit 143' TERM INT
stop
echo "$(date +%T) start $XENV $ARGS" >> $ZO/serve.log
ssh -n $P1 "nohup flock ~/ling32/locks/gpu.lock $(run 1 enp1s0f1np1 rocep1s0f1) >> $ZO/serve-r1.log 2>&1 < /dev/null &" \
  > /dev/null 2>&1
flock ~/ling32/locks/gpu.lock $(run 0 enp1s0f0np0 rocep1s0f0) >> $ZO/serve-r0.log 2>&1 < /dev/null &
wait $!
stop
