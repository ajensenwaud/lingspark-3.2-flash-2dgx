#!/bin/bash
# run.sh: GPU checks for the mixed-rate TFQ6 loader (branch ling32-mixed), detached; results in out/, then out/DONE.
# Start: cd ~/ling32-mixed && setsid nohup ./run.sh > out/run.log 2>&1 < /dev/null &
# Takes gx11's GPU lock, then gx10's, and holds both to the end.
#   Section 1 (no PACK): the rows contract and bench (gx10), and ling-tp windows 1-8 against one row on the uniform
#   pack at TP=2, plus window 1 against the ling32-exact build's files (the loader change leaves uniform bytes alone).
#   Section 2 (PACK=<dir under ~/models>): the same windows check on a mixed-rate pack; nothing else runs.
set -u
cd ~/ling32-mixed
G11=10.100.240.2
LOCK=ling32/locks/gpu.lock
BIN=tf/zig-out/bin/tf-cuda-test
IDS=/w/ids/agent.ids,/w/ids/code.ids,/w/ids/en_prose.ids,/w/ids/zh_prose.ids
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29701 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
R0="-e TF_LING_RANK=0 -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e NCCL_IB_HCA=rocep1s0f0"
R1="-e TF_LING_RANK=1 -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_IB_HCA=rocep1s0f1"
mkdir -p out runs
rm -f out/DONE
log() { echo "$(date +%T) $*" | tee -a out/summary.txt; }

# dock NAME args...: a container on this node with the GPU, ~/ling32-mixed at /w and the models at /m (no lock: held)
dock() {
  local name=$1; shift
  docker run --rm --name "$name" --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK \
    --ulimit memlock=-1 --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$HOME/ling32-mixed:/w" -v "$HOME/models:/m:ro" \
    -w /w ${ENVS:-} qwen4spark-zig:0.17.0 "$@"
}

# The binary, the ids and the rank secret on both nodes; gx11 runs the same tf-cuda-test.
[ -f rank.secret ] || install -m 600 ../ling32-exact/rank.secret rank.secret
[ -d ids ] || cp -r ../ling32-exact/ids ids
cp ../ling32-exact/cmp_w.py .
ssh -n $G11 "mkdir -p ~/ling32-mixed/tf/zig-out/bin ~/ling32-mixed/runs"
rsync -a $BIN $G11:ling32-mixed/tf/zig-out/bin/ && rsync -a rank.secret $G11:ling32-mixed/ \
  || { log "copy to gx11 failed"; touch out/DONE; exit 1; }
rsync -a ids $G11:ling32-mixed/

# gx11's lock first (an ssh holding flock until fd 3 closes), then gx10's on fd 9.
rm -f out/hold11 out/lock11; mkfifo out/hold11
ssh $G11 "flock ~/$LOCK sh -c 'echo locked; cat > /dev/null'" < out/hold11 > out/lock11 2>&1 &
exec 3> out/hold11
until grep -q locked out/lock11; do sleep 30; done
exec 9> ~/$LOCK
flock 9
log "locks held on gx11 and gx10"
cleanup() {
  ssh -n $G11 "docker rm -f ling32mx-r1" > /dev/null 2>&1; docker rm -f ling32mx-r0 > /dev/null 2>&1
  exec 3>&-; rm -f out/hold11; touch out/DONE
}
trap cleanup EXIT

# tp OUT PACKDIR args...: ling-tp at TP=2 (rank 1 on gx11 in the background); a guard removes both containers when
# either node has under 4 GiB available.
tp() {
  local out=runs/$1 pack=$2; shift 2
  ssh -n $G11 "docker rm -f ling32mx-r1" > /dev/null 2>&1; docker rm -f ling32mx-r0 > /dev/null 2>&1
  ssh -n $G11 "cd ~/ling32-mixed && docker run --rm --name ling32mx-r1 --gpus all --network host \
    --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp \
    $NC $R1 -v \$HOME/ling32-mixed:/w -v \$HOME/models:/m:ro -w /w qwen4spark-zig:0.17.0 \
    $BIN ling-tp $pack /w/$out.r1 $* > $out.r1.log 2>&1" &
  (sleep 15; while docker inspect ling32mx-r0 > /dev/null 2>&1; do
    a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    b=$(timeout 5 ssh -n $G11 "awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo" || echo 999999)
    if [ "$a" -lt 4096 ] || [ "$b" -lt 4096 ]; then echo "$(date +%T) TRIP gx10 $a gx11 $b MiB" >> out/guard.log
      docker rm -f ling32mx-r0; ssh -n $G11 docker rm -f ling32mx-r1; exit 2; fi
    sleep 2; done) > /dev/null 2>&1 &
  ENVS="$NC $R0" dock ling32mx-r0 $BIN ling-tp $pack /w/$out "$@" > $out.log 2>&1
  local rc=$?
  wait
  log "ling-tp $out rc=$rc"
  grep -h "RESULT\|FAIL\|error" $out.log | cut -c1-200 | tee -a out/summary.txt
  return $rc
}

# windows W: every width of W against window 1, on four texts (the files tp wrote under runs/W)
windows() {
  local pre=$1
  python3 cmp_w.py $(for i in 0 1 2 3; do for w in 2 3 4 5 6 7 8; do echo runs/$pre.$i.w$w runs/$pre.$i.w1; done; done) \
    > out/$pre-windows.txt 2>&1
  log "$pre windows 2-8 == window 1: rc=$? $(tail -1 out/$pre-windows.txt)"
}

if [ -z "${PACK:-}" ]; then
  # ===== Section 1: kernels and the uniform pack (proves nothing changed for uniform tensors) =====
  for c in tfq6-rows-contract tfq6-rows-bench; do
    dock ling32mx-r0 $BIN $c > out/$c.log 2>&1
    log "$c rc=$?"
    grep -h "SUMMARY\|FAIL\|PASS\|BENCH" out/$c.log | cut -c1-300 | tee -a out/summary.txt
  done
  tp uni /m/Ling-3.2-flash-TFQ6 --ids $IDS --window 1,2,3,4,5,6,7,8
  windows uni
  python3 cmp_w.py $(for i in 0 1 2 3; do echo runs/uni.$i.w1 ../ling32-exact/runs/cur.$i.w1; done) \
    > out/uni-vs-exact.txt 2>&1
  log "uniform window 1 == the ling32-exact build's: rc=$? $(tail -1 out/uni-vs-exact.txt)"
else
  # ===== Section 2: a mixed-rate pack, PACK=<dir> under ~/models (add more checks here once the pack exists) =====
  name=$(basename "$PACK")
  [ -d "$HOME/models/$name" ] || { log "no pack at ~/models/$name"; exit 1; }
  tp mixed /m/$name --ids $IDS --window 1,2,3,4,5,6,7,8
  windows mixed
fi
log "done"
