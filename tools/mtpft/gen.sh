#!/bin/bash
# gen.sh (gx10): the MTP fine-tune's data. TP=2 prompt passes of the TFQ6-xt pack (rank 0 gx10, rank 1 gx11) over
# make_data.py's sequences, `tf-cuda-test ling-tp --dump`: every position's final-norm hidden row and the pack's top-32
# next-token log-probabilities, one file a sequence (ling_dump.zig, TFLMD001).
#   gen.sh pilot   the first 4 held-out rows with the MTP layer's own rows too (--mtp), into pilot/ (kept on gx10)
#   gen.sh full    the 148 held-out rows (--mtp) into heldout/, then the training sequences into data/
# The job holds gx10's GPU lock for its life; each rank-1 container holds gx11's. gx10's disk is near full, so a
# mover sends finished files to nv01 (~/ling32-mtpft/<dir>/) every 5 minutes and leaves an empty stub, which the dump
# skips on a rerun. GEN-DONE in ~/ling32-mtpft/gen.txt at the end.
#   setsid nohup ~/ling32-mtpft/gen.sh full > ~/ling32-mtpft/gen.out 2>&1 < /dev/null &
set -u
W=$HOME/ling32-mtpft; P1=10.100.240.2; NV=10.100.242.2; S=$W/gen.txt
PACKN=${PACKN:-Ling-3.2-flash-TFQ6-xt}; IMG=qwen4spark-zig:0.17.0
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29693 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/q/rank.secret -e TF_LING_YARN=off"
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) GEN-DONE" >> $S' EXIT
exec 9> $HOME/ling32/locks/gpu.lock; flock 9   # gx10's GPU for the job's life
dock() {  # NAME RANK IFNAME HCA OUTDIR SEQS EXTRA
  echo "docker run --rm --name $1 --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1" \
    "--user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$2 -e NCCL_SOCKET_IFNAME=$3 -e NCCL_IB_HCA=$4" \
    "-v $W/tf:/w/tf:ro -v $W:/w/q -v $HOME/models:/m:ro -w /w $IMG" \
    "tf/zig-out/bin/tf-cuda-test ling-tp /m/$PACKN q/$5 --dump --ids q/$6 --capacity 4608 $7"
}
mover() {  # DIR: finished files to nv01, an empty stub left behind; a last sweep of everything once DIR.stop exists
  ssh -n $NV "mkdir -p ~/ling32-mtpft/$1"
  while true; do
    local last=0 age="-mmin +1"; [ -e $W/$1.stop ] && { last=1; age=""; }
    find $W/$1 -name '*.bin' -size +0 $age -printf '%f\n' > $W/$1.moving
    if [ -s $W/$1.moving ] && rsync -a --files-from=$W/$1.moving $W/$1/ $NV:ling32-mtpft/$1/; then
      while read f; do : > $W/$1/$f; done < $W/$1.moving
    fi
    [ $last = 1 ] && break
    for i in $(seq 30); do [ -e $W/$1.stop ] && break; sleep 10; done
  done
}
pass() {  # DIR SEQS EXTRA
  mkdir -p $W/$1; ssh -n $P1 "mkdir -p ~/ling32-mtpft/$1"; rm -f $W/$1.stop
  local M=""
  [ $1 != pilot ] && { mover $1 > $W/$1.mover.log 2>&1 & M=$!; }
  ssh -n $P1 "nohup flock ~/ling32/locks/gpu.lock $(dock ling32mtpft-r1 1 enp1s0f1np1 rocep1s0f1 $1 $2 "$3") > ~/ling32-mtpft/$1.r1.log 2>&1 &"
  local t0=$(date +%s)
  $(dock ling32mtpft-r0 0 enp1s0f0np0 rocep1s0f0 $1 $2 "$3") > $W/$1.log 2>&1
  local rc=$?
  ssh -n $P1 "docker rm -f ling32mtpft-r1 >/dev/null 2>&1"
  touch $W/$1.stop; [ -n "$M" ] && wait $M
  log "$1 rc=$rc in $(( $(date +%s) - t0 )) s: $(grep -c 'RESULT ling-dump seq' $W/$1.log) sequences; $(grep 'RESULT ling-dump' $W/$1.log | tail -1 | cut -c1-160)"
  grep -h "PASS\|FAIL\|error" $W/$1.log | cut -c1-200 | tail -2 | tee -a $S
  return $rc
}
case ${1:-full} in
  pilot) pass pilot pilot.seqs --mtp ;;
  full) pass heldout heldout.seqs --mtp && pass data seqs.bin "" ;;
esac
