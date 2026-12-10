#!/bin/bash
# serve_q1.sh start|stop [CONTEXT] [PARALLEL]: the shipped Ling-3.2-flash TFQ6 serve for Q1's task evals, TP=2,
# rank 0 on gx10 (port 8921), rank 1 on gx11. Engine ~/ling32-verify/tf (4b7ec4241: MTP drafts on by default, cap 2;
# A8 prompt rows, A16 decode rows), YaRN off. Each rank holds ~/ling32/locks/gpu.lock for its container's life; a
# guard removes both containers when either node has under 4 GiB available. Writes ~/ling32qg/serve-config.txt.
set -u
Q=$HOME/ling32qg
PACK=$HOME/models/Ling-3.2-flash-TFQ6
CTX=${2:-65536}
PAR=${3:-2}
IMG=qwen4spark-zig:0.17.0
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29691 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/q/rank.secret"
NC="$NC -e TENSORFOLD_MEMORY_RESERVE_GIB=5 -e TF_LING_YARN=off"
ARGS="serve /model --host 127.0.0.1 --port 8921 --name ling --context $CTX --parallel $PAR --max-tokens 32768"
run() {  # RANK IFNAME HCA
  echo "docker run --rm --name ling32qg-s$1 --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK" \
    "--ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$1 -e NCCL_SOCKET_IFNAME=$2" \
    "-e NCCL_IB_HCA=$3 -v $PACK:/model:ro -v $HOME/ling32-verify/tf:/w/tf:ro -v $Q:/w/q" \
    "--entrypoint /w/tf/zig-out/native/bin/tensorfold-native $IMG $ARGS"
}
mem() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
pmem() { ssh -n 10.100.240.2 "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo"; }
case $1 in
start)
  echo "before: gx10 $(mem) GiB, gx11 $(pmem) GiB free" | tee $Q/serve.mem
  ssh -n 10.100.240.2 "nohup flock ~/ling32/locks/gpu.lock $(run 1 enp1s0f1np1 rocep1s0f1) > $Q/serve-r1.log 2>&1 &"
  nohup flock ~/ling32/locks/gpu.lock $(run 0 enp1s0f0np0 rocep1s0f0) > $Q/serve-r0.log 2>&1 &
  nohup bash -c "sleep 20; while docker inspect ling32qg-s0 >/dev/null 2>&1 || pgrep -f 'name ling32qg-s0' >/dev/null; do
      a=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
      b=\$(timeout 5 ssh -n 10.100.240.2 \"awk '/MemAvailable/ {print int(\\\$2/1024)}' /proc/meminfo\" || echo 999999)
      if [ \$a -lt 4096 ] || [ \$b -lt 4096 ]; then echo \"\$(date +%T) TRIP gx10 \$a gx11 \$b MiB\" >> $Q/guard.log
        docker rm -f ling32qg-s0; ssh -n 10.100.240.2 docker rm -f ling32qg-s1; exit 2; fi
      echo \"\$(date +%T) gx10 \$a gx11 \$b\" > $Q/guard.last; sleep 2; done" > /dev/null 2>&1 &
  for i in $(seq 1 2160); do  # up to 6 h: the GPU locks may be held by another job
    curl -sf http://127.0.0.1:8921/v1/models > /dev/null && { echo "up after $((i * 10)) s"; break; }
    if [ $i -gt 6 ] && ! docker inspect ling32qg-s0 > /dev/null 2>&1 && ! pgrep -f "[f]lock .*ling32qg-s0" > /dev/null; then
      echo "rank 0 exited"; tail -5 $Q/serve-r0.log; exit 1; fi
    sleep 10
  done
  echo "after load: gx10 $(mem) GiB, gx11 $(pmem) GiB free" | tee -a $Q/serve.mem
  { echo "# $(date -Iseconds) serve_q1.sh start $CTX $PAR"; echo "rank0: $(run 0 enp1s0f0np0 rocep1s0f0)"
    echo "engine: ~/ling32-verify/tf (4b7ec4241), tensorfold-native sha256 $(sha256sum $HOME/ling32-verify/tf/zig-out/native/bin/tensorfold-native | cut -c1-16)"
    grep -i "mtp\|yarn\|rope\|tfq6\|draft" $Q/serve-r0.log | head -12; } > $Q/serve-config.txt ;;
stop)
  docker rm -f ling32qg-s0 > /dev/null 2>&1; ssh -n 10.100.240.2 docker rm -f ling32qg-s1 > /dev/null 2>&1; echo stopped ;;
esac
