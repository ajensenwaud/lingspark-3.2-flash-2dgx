#!/bin/bash
# serve-p14fix.sh start|stop [CONTEXT] [PARALLEL]: serve-t17.sh for the PR 14 fix work in W=~/up-tp2/p14fix (same path on
# gx11). BIN: zig-out dir under W (default tf/zig-out). EXTRA_ENV: more docker -e flags. EXTRA_ARGS: more serve flags.
# Rank 0 gx10, rank 1 gx11, port 8921; each rank holds its node's GPU lock; containers p14fix-r0 and p14fix-r1.
set -u
W=$HOME/up-tp2/p14fix
BIN=${BIN:-tf/zig-out}
PACK=${PACK:-$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft}
CTX=${2:-65536}
PAR=${3:-8}
IMG=qwen4spark-zig:0.17.0
P1=10.100.240.2
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29701 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
NC="$NC -e TENSORFOLD_MEMORY_RESERVE_GIB=5 ${EXTRA_ENV:-}"
ARGS="serve /model --host 127.0.0.1 --port 8921 --name ling --context $CTX --parallel $PAR --max-tokens 2048 ${EXTRA_ARGS:-}"
run() {  # RANK IFNAME HCA
  echo "docker run --rm --name p14fix-r$1 --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK" \
    "--ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$1 -e NCCL_SOCKET_IFNAME=$2" \
    "-e NCCL_IB_HCA=$3 -v $PACK:/model:ro -v $W:/w --entrypoint /w/$BIN/native/bin/tensorfold-native $IMG $ARGS"
}
case $1 in
start)
  source $HOME/ling32-exact/both.sh
  ssh -n $P1 "nohup flock ~/ling32/locks/gpu.lock $(run 1 enp1s0f1np1 rocep1s0f1) > $W/serve-r1.log 2>&1 &"
  nohup flock ~/ling32/locks/gpu.lock $(run 0 enp1s0f0np0 rocep1s0f0) > $W/serve-r0.log 2>&1 &
  for i in $(seq 1 360); do
    curl -sf http://127.0.0.1:8921/v1/models > /dev/null && { echo "up after $((i * 10)) s"; exit 0; }
    if [ $i -gt 6 ] && ! docker inspect p14fix-r0 > /dev/null 2>&1; then echo "rank 0 exited"; tail -5 $W/serve-r0.log; exit 1; fi
    sleep 10
  done
  echo "not up"; exit 1 ;;
stop)
  docker rm -f p14fix-r0 > /dev/null 2>&1; ssh -n $P1 docker rm -f p14fix-r1 > /dev/null 2>&1; echo stopped ;;
esac
