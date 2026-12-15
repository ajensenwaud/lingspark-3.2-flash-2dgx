#!/bin/bash
# serve-p14.sh (serve-t17.sh with zig-out at W/zig-out) start|stop [CONTEXT] [PARALLEL]: a copy of gx10:~/ling32-exact/serve4.sh for the up-ling-17 build in W
# (default ~/up-tp2/t17, the same path on gx11). Rank 0 on gx10, rank 1 on gx11, port 8921, served as "ling". Each rank
# holds its node's GPU lock for its container's life. A guard removes both containers when either node has under 4 GiB
# free, and appends "epoch gx10_MiB gx11_MiB" to W/serve.memlog every 2 s (lc8.py --mem). EXTRA_ARGS: more serve flags.
set -u
W=${W:-$HOME/up-tp2/p14/out/14}
PACK=${PACK:-$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft}
CTX=${2:-262144}
PAR=${3:-1}
IMG=qwen4spark-zig:0.17.0
P1=10.100.240.2
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29701 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
NC="$NC -e TENSORFOLD_MEMORY_RESERVE_GIB=5"
ARGS="serve /model --host 127.0.0.1 --port 8921 --name ling --context $CTX --parallel $PAR --max-tokens 2048 ${EXTRA_ARGS:-}"
run() {  # RANK IFNAME HCA
  echo "docker run --rm --name up-p14-r$1 --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK" \
    "--ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$1 -e NCCL_SOCKET_IFNAME=$2" \
    "-e NCCL_IB_HCA=$3 -v $PACK:/model:ro -v $W:/w --entrypoint /w/zig-out/native/bin/tensorfold-native $IMG $ARGS"
}
mem() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
pmem() { ssh -n $P1 "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo"; }
case $1 in
start)
  source $HOME/ling32-exact/both.sh
  echo "before: gx10 $(mem) GiB, gx11 $(pmem) GiB free" | tee $W/serve.mem
  : > $W/serve.memlog
  ssh -n $P1 "nohup flock ~/ling32/locks/gpu.lock $(run 1 enp1s0f1np1 rocep1s0f1) > $W/serve-r1.log 2>&1 &"
  nohup flock ~/ling32/locks/gpu.lock $(run 0 enp1s0f0np0 rocep1s0f0) > $W/serve-r0.log 2>&1 &
  nohup bash -c "sleep 20; while docker inspect up-p14-r0 >/dev/null 2>&1; do
      a=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
      b=\$(timeout 5 ssh -n $P1 \"awk '/MemAvailable/ {print int(\\\$2/1024)}' /proc/meminfo\" || echo 999999)
      if [ \$a -lt 4096 ] || [ \$b -lt 4096 ]; then echo \"\$(date +%T) TRIP gx10 \$a gx11 \$b MiB\" >> $W/guard.log
        docker rm -f up-p14-r0; ssh -n $P1 docker rm -f up-p14-r1; exit 2; fi
      echo \"\$(date +%s) \$a \$b\" >> $W/serve.memlog; sleep 2; done" > /dev/null 2>&1 &
  for i in $(seq 1 720); do  # up to 2 h
    curl -sf http://127.0.0.1:8921/v1/models > /dev/null && { echo "up after $((i * 10)) s"; break; }
    if [ $i -gt 6 ] && ! docker inspect up-p14-r0 > /dev/null 2>&1 && ! pgrep -f "[f]lock .*up-p14-r0" > /dev/null; then
      echo "rank 0 exited"; tail -5 $W/serve-r0.log; exit 1; fi
    sleep 10
  done
  curl -sf http://127.0.0.1:8921/v1/models > /dev/null || { echo "not up after 2 h"; exit 1; }
  echo "after load: gx10 $(mem) GiB, gx11 $(pmem) GiB free" | tee -a $W/serve.mem ;;
stop)
  docker rm -f up-p14-r0 > /dev/null 2>&1; ssh -n $P1 docker rm -f up-p14-r1 > /dev/null 2>&1; echo stopped ;;
esac
