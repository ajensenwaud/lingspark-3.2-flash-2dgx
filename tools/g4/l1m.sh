#!/bin/bash
# l1m.sh start|stop|mem TAG CONTEXT [PARALLEL]: Ling-3.2-flash TFQ6 at TP=2 for G4 (rank 0 gx10, rank 1 gx11), port 8897.
# Each rank holds ~/ling32/locks/gpu.lock for its container's life. A guard samples MemAvailable on both nodes every
# 2 s into $W/TAG.mem and removes both rank containers when either node is under 4 GiB (or gx11 stops answering 3
# reads running). gx11 runs its own guard as well. EXTRA_ENV passes engine switches; ARGS_MORE more serve flags.
set -u
W=$HOME/ling32-long
PACK=$HOME/models/Ling-3.2-flash-TFQ6
TAG=${2:-x}; CTX=${3:-262144}; PAR=${4:-1}
IMG=qwen4spark-zig:0.17.0
LK="flock $HOME/ling32/locks/gpu.lock"; [ "${LOCKED:-0}" = 1 ] && LK=""  # LOCKED=1: the caller holds both locks
P1=10.100.240.2
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29671 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
NC="$NC -e TENSORFOLD_MEMORY_RESERVE_GIB=${RESERVE:-6} ${EXTRA_ENV:-}"
ARGS="serve /model --host 127.0.0.1 --port 8897 --name ling --context $CTX --parallel $PAR --max-tokens 4096 ${ARGS_MORE:-}"
run() {  # RANK IFNAME HCA
  echo "docker run --rm --name ling32long-r$1 --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK" \
    "--ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$1 -e NCCL_SOCKET_IFNAME=$2" \
    "-e NCCL_IB_HCA=$3 -v $PACK:/model:ro -v $W:/w --entrypoint /w/tf/zig-out/native/bin/tensorfold-native $IMG $ARGS"
}
mib() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
pmib() { timeout 5 ssh -o ConnectTimeout=4 -n $P1 "awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo" 2>/dev/null; }
stop() { docker rm -f ling32long-r0 > /dev/null 2>&1; timeout 30 ssh -n $P1 docker rm -f ling32long-r1 > /dev/null 2>&1; }
case $1 in
start)
  stop
  echo "$(date +%T) $TAG before: gx10 $(mib) gx11 $(pmib) MiB; ctx $CTX x $PAR; env ${EXTRA_ENV:-} reserve ${RESERVE:-6}" | tee -a $W/mem.txt
  # gx11's own guard: its container removed under 4 GiB free there, whatever gx10 sees
  ssh -n $P1 "nohup bash -c 'for i in \$(seq 1 1440); do docker inspect ling32long-r1 >/dev/null 2>&1 && break; sleep 5; done; while docker inspect ling32long-r1 >/dev/null 2>&1; do
      a=\$(awk \"/MemAvailable/ {print int(\\\$2/1024)}\" /proc/meminfo)
      if [ \$a -lt 4096 ]; then echo \"\$(date +%T) TRIP gx11 \$a MiB\" >> ~/ling32-long/guard.log; docker rm -f ling32long-r1; exit 2; fi
      sleep 2; done' > /dev/null 2>&1 < /dev/null &"
  ssh -n $P1 "nohup $LK $(run 1 enp1s0f1np1 rocep1s0f1) > ~/ling32-long/$TAG-r1.log 2>&1 < /dev/null &"
  # rank 0 only once rank 1's container runs (the per-node locks can interleave with another worker's pair)
  for i in $(seq 1 720); do ssh -n $P1 docker inspect ling32long-r1 > /dev/null 2>&1 && break; sleep 5; done
  nohup $LK $(run 0 enp1s0f0np0 rocep1s0f0) > $W/$TAG-r0.log 2>&1 < /dev/null &
  nohup bash -c "for i in \$(seq 1 1440); do docker inspect ling32long-r0 >/dev/null 2>&1 && break; sleep 5; done; miss=0; while docker inspect ling32long-r0 >/dev/null 2>&1; do
      a=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
      b=\$(timeout 5 ssh -o ConnectTimeout=4 -n $P1 \"awk '/MemAvailable/ {print int(\\\$2/1024)}' /proc/meminfo\" 2>/dev/null)
      if [ -z \"\$b\" ]; then miss=\$((miss+1)); b=-1; else miss=0; fi
      echo \"\$(date +%s) \$a \$b\" >> $W/$TAG.mem
      if [ \$a -lt 4096 ] || { [ \$b -ge 0 ] && [ \$b -lt 4096 ]; } || [ \$miss -ge 3 ]; then
        echo \"\$(date +%T) TRIP $TAG gx10 \$a gx11 \$b MiB miss \$miss\" >> $W/guard.log
        docker rm -f ling32long-r0; timeout 30 ssh -n $P1 docker rm -f ling32long-r1; exit 2; fi
      sleep 2; done" > /dev/null 2>&1 < /dev/null &
  for i in $(seq 1 360); do
    curl -sf http://127.0.0.1:8897/v1/models > /dev/null && { echo "$(date +%T) $TAG up after $((i * 10)) s" | tee -a $W/mem.txt; break; }
    docker inspect ling32long-r0 > /dev/null 2>&1 || [ $i -lt 6 ] || { echo "$TAG rank 0 exited"; tail -5 $W/$TAG-r0.log; stop; exit 1; }
    sleep 10
  done
  curl -sf http://127.0.0.1:8897/v1/models > /dev/null || { echo "$TAG not up"; stop; exit 1; }
  sleep 20
  echo "$(date +%T) $TAG after load: gx10 $(mib) gx11 $(pmib) MiB" | tee -a $W/mem.txt ;;
mem)
  echo "$(date +%T) $TAG ${5:-now}: gx10 $(mib) gx11 $(pmib) MiB" | tee -a $W/mem.txt ;;
stop)
  while [ -e $W/keep-serve ]; do sleep 30; done  # a follow-on job still uses the serve
  stop; sleep 5; echo "$(date +%T) $TAG stopped: gx10 $(mib) gx11 $(pmib) MiB" | tee -a $W/mem.txt ;;
esac
