#!/bin/bash
# run.sh (gx10): TP=2 check of TF_LING_TFQ6_WINDOW=group (branch ling32-vrow, built on nv01): a window's rows that
# pick one expert share one decode of its weights; each row's sums stay the one-row kernels'.
#   0 copy the build from nv01 to gx10 and gx11 (~/ling32-vrow/tf/zig-out), rank.secret, long.ids, cmp_w.py
#   1 ling-tp on long.ids, windows of 1-4 == one row, base (wide) and group arms, holding both GPU locks;
#     every width against its own one row, and group's one row against base's
#   2 short battery (bat.sh) for base and group: greedy and sampled, plain and drafted, 2 streams (takes its own locks)
# Results in ~/ling32-vrow/out (steps.txt), the battery in ~/ling32-exact/runs/vrw-{base,group}; out/DONE last.
# Start (detached): ssh gx10 'cd ~/ling32-vrow && nohup ./run.sh > out/run.log 2>&1 < /dev/null &'
set -u
W=$HOME/ling32-vrow; O=$W/out
mkdir -p $O $W/tf && cd $W && rm -f $O/DONE
P1=10.100.240.2; NV=10.100.242.2
IMG=qwen4spark-zig:0.17.0
BIN=tf/zig-out/bin/tf-cuda-test
PACK=/m/Ling-3.2-flash-TFQ6-xt
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29721 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
R0="-e TF_LING_RANK=0 -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e NCCL_IB_HCA=rocep1s0f0"
R1="-e TF_LING_RANK=1 -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_IB_HCA=rocep1s0f1"
GROUP="-e TF_LING_TFQ6_WINDOW=group"
STATUS=ok
log() { echo "$(date +%T) $*" | tee -a $O/steps.txt; }
fin() { echo "$(date +%T) $STATUS" > $O/DONE; }
trap fin EXIT

log "0 copy the build from nv01 to gx10 and gx11"
rsync -a --delete $NV:ling32-vrow/tf/zig-out/ $W/tf/zig-out/ || { STATUS="FAIL: copy from nv01"; exit 1; }
cp $HOME/ling32-attn2/rank.secret $W/ && chmod 600 $W/rank.secret
cp $HOME/ling32-attn2/long.ids $HOME/ling32-attn2/cmp_w.py $W/
[ -x $BIN ] || { STATUS="FAIL: binaries missing"; exit 1; }
ssh -n $P1 "mkdir -p ~/ling32-vrow/out ~/ling32-vrow/tf" \
  && rsync -a --delete $W/tf/zig-out/ $P1:ling32-vrow/tf/zig-out/ && rsync -a $W/rank.secret $P1:ling32-vrow/ \
  || { STATUS="FAIL: copy to gx11"; exit 1; }

# gx11's lock first, held by a remote flock until its stdin closes; then gx10's on fd 9. Never a bare `wait`.
log "1 waiting for both GPU locks"
coproc R1LOCK { ssh -T $P1 "flock ~/ling32/locks/gpu.lock -c 'echo locked; cat > /dev/null'"; }
LOCKPID=$R1LOCK_PID
read -r -u ${R1LOCK[0]} got
[ "${got:-}" = locked ] || { STATUS="FAIL: no gx11 lock"; exit 1; }
exec 9> $HOME/ling32/locks/gpu.lock
flock 9
log "both GPU locks held"

dargs() {  # NAME ENV...: the docker run flags of a GPU job, ~/ling32-vrow at /w, models at /m
  local n=$1; shift
  echo "--rm --name $n --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1" \
    "--user $(id -u):$(id -g) -e HOME=/tmp $* -v $W:/w -v $HOME/models:/m:ro -w /w"
}

tp2() {  # OUT "ENV" [ling-tp args]: ling-tp at TP=2
  local out=$1 env=$2; shift 2
  ssh -n $P1 "docker rm -f ling32vrow-r1 >/dev/null 2>&1; docker run $(dargs ling32vrow-r1 $NC $env $R1) $IMG \
    $BIN ling-tp $PACK /w/out/$out.r1 $* > ~/ling32-vrow/out/$out.r1.log 2>&1" &
  local r1=$!
  docker rm -f ling32vrow-r0 > /dev/null 2>&1
  docker run $(dargs ling32vrow-r0 $NC $env $R0) $IMG $BIN ling-tp $PACK /w/out/$out "$@" > $O/$out.log 2>&1
  local rc=$?
  wait $r1
  local rc1=$?
  log "$out rc=$rc rank 1 rc=$rc1: $(grep -h "RESULT ling-tp windows of .* rows past\|RESULT ling-tp verify\|FAIL" \
    $O/$out.log | cut -c1-200 | tr "\n" ";")"
  [ $rc = 0 ] && [ $rc1 = 0 ] || STATUS="FAIL: $out"
}

windows() {  # OUT "ENV": windows of 1-4 against one row
  local out=$1
  tp2 $out "$2" --ids /w/long.ids --capacity 36864 --window 1,2,3,4
  python3 cmp_w.py $O/$out.w1 $O/$out.w2 $O/$out.w1 $O/$out.w3 $O/$out.w1 $O/$out.w4 > $O/cmp-$out.txt 2>&1 \
    || STATUS="FAIL: windows $out"
  log "cmp $out (w2 w3 w4 against w1): $(tr "\n" ";" < $O/cmp-$out.txt | cut -c1-400)"
}

windows base ""
windows group "$GROUP"
python3 cmp_w.py $O/base.w1 $O/group.w1 $O/base.w3 $O/group.w3 > $O/cmp-arms.txt 2>&1 || STATUS="FAIL: arms differ"
log "cmp group against base (w1, w3): $(tr "\n" ";" < $O/cmp-arms.txt | cut -c1-300)"
grep -h "RESULT ling-tp verify" $O/base.log $O/group.log >> $O/steps.txt

# let the locks go: bat.sh's serves take them themselves
exec 9>&-
eval "exec ${R1LOCK[1]}>&-"
wait $LOCKPID
log "GPU locks released"

log "2 short battery, base then group"
for n in base group; do
  x=""; [ $n = group ] && x="$GROUP"
  (cd $HOME/ling32-exact && W=$W PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt XENV="$x" ./bat.sh vrw-$n > $O/bat-$n.log 2>&1)
  r=$HOME/ling32-exact/runs/vrw-$n
  log "$n ($x): equal $(grep -h 'equal: PASS' $r/*.txt 2>/dev/null | wc -l) PASS, $(grep -h 'equal: FAIL' $r/*.txt \
    2>/dev/null | wc -l) FAIL"
  grep -h "ling mtp timing: draft depth\|windows by drafts kept" $r/serve-r0.log 2>/dev/null | tail -4 >> $O/steps.txt
  grep -hE "tok/s" $r/greedy.txt $r/sampled.txt 2>/dev/null | tail -18 >> $O/steps.txt
done
log "end: $STATUS"
