#!/bin/bash
# serve4.sh start|stop [CONTEXT] [PARALLEL]: Ling-3.2-flash TFQ6 at TP=2 from ~/ling32-verify (or W=dir), port 8911.
# Rank 0 on gx10, rank 1 on gx11. Each rank holds ~/ling32/locks/gpu.lock for its container's life; a guard beside it
# removes both containers when either node has under 4 GiB free. EXTRA_ENV: more -e flags for both ranks.
set -u
W=${W:-$HOME/ling32-verify}
WN=$(basename $W)
PACK=${PACK:-$HOME/models/Ling-3.2-flash-TFQ6}
CTX=${2:-262144}
PAR=${3:-1}
IMG=qwen4spark-zig:0.17.0
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29681 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
NC="$NC -e TENSORFOLD_MEMORY_RESERVE_GIB=5 -e TF_LING_YARN=off ${EXTRA_ENV:-}"
ARGS="serve /model --host 127.0.0.1 --port 8911 --name ling --context $CTX --parallel $PAR --max-tokens 2048 ${EXTRA_ARGS:-}"
run() {  # RANK IFNAME HCA
  echo "docker run --rm --name ling32ver-r$1 --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK" \
    "--ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$1 -e NCCL_SOCKET_IFNAME=$2" \
    "-e NCCL_IB_HCA=$3 -v $PACK:/model:ro -v $HOME/$WN:/w --entrypoint /w/tf/zig-out/native/bin/tensorfold-native $IMG $ARGS"
}
mem() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
pmem() { ssh -n 10.100.240.2 "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo"; }
case $1 in
start)
  echo "before: gx10 $(mem) GiB, gx11 $(pmem) GiB free" | tee $W/serve.mem
  ssh -n 10.100.240.2 "nohup flock ~/ling32/locks/gpu.lock $(run 1 enp1s0f1np1 rocep1s0f1) > ~/$WN/serve-r1.log 2>&1 &"
  nohup flock ~/ling32/locks/gpu.lock $(run 0 enp1s0f0np0 rocep1s0f0) > $W/serve-r0.log 2>&1 &
  nohup bash -c "sleep 20; while docker inspect ling32ver-r0 >/dev/null 2>&1; do
      a=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
      b=\$(timeout 5 ssh -n 10.100.240.2 \"awk '/MemAvailable/ {print int(\\\$2/1024)}' /proc/meminfo\" || echo 999999)
      if [ \$a -lt 4096 ] || [ \$b -lt 4096 ]; then echo \"\$(date +%T) TRIP gx10 \$a gx11 \$b MiB\" >> $W/guard.log
        docker rm -f ling32ver-r0; ssh -n 10.100.240.2 docker rm -f ling32ver-r1; exit 2; fi
      echo \"\$(date +%T) gx10 \$a gx11 \$b\" > $W/guard.last; sleep 2; done" > /dev/null 2>&1 &
  for i in $(seq 1 2160); do  # up to 6 h: the GPU locks may be held by another job
    curl -sf http://127.0.0.1:8911/v1/models > /dev/null && { echo "up after $((i * 10)) s"; break; }
    if [ $i -gt 6 ] && ! docker inspect ling32ver-r0 > /dev/null 2>&1 && ! pgrep -f "[f]lock .*ling32ver-r0" > /dev/null; then
      echo "rank 0 exited"; tail -5 $W/serve-r0.log; exit 1; fi
    sleep 10
  done
  echo "after load: gx10 $(mem) GiB, gx11 $(pmem) GiB free" | tee -a $W/serve.mem ;;
stop)
  docker rm -f ling32ver-r0 > /dev/null 2>&1; ssh -n 10.100.240.2 docker rm -f ling32ver-r1 > /dev/null 2>&1; echo stopped ;;
esac
