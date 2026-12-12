#!/bin/bash
# pack_tp.sh: the pack arm of Q1. Runs on gx10 (rank 0) with rank 1 on gx11, TP=2, shipped defaults (A8 prompt rows,
# A16 decode rows, YaRN off), `tf-cuda-test ling-tp --ids` from ~/ling32-verify/tf (4b7ec4241). Each row file is
# 2,048 ids: the first 1,024 go through the prompt pass, the other 1,023 are forced decode rows; OUT.k holds the
# prompt's last row and every decode row (1,024 rows of bf16 logits, TFLTP001).
# Six jobs of about 25 rows (row i in job i % 6, so every job mixes the domains); each job takes the GPU lock on each
# node for its own life only, so other work can run between jobs. A guard removes both containers below 4 GiB free.
#   setsid nohup ~/ling32qg/tools/pack_tp.sh [JOBS] > ~/ling32qg/pack_tp.out 2>&1 < /dev/null &
set -u
Q=$HOME/ling32qg
JOBS=${1:-0,1,2,3,4,5}
# TFD=build dir, PACKN=pack under ~/models, RUN=runs/<RUN>, XNC=extra engine settings (defaults: the 11 Dec arm)
TFD=${TFD:-$HOME/ling32-verify/tf}; PACKN=${PACKN:-Ling-3.2-flash-TFQ6}; RUN=${RUN:-pack}
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29691 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/q/rank.secret -e TF_LING_YARN=off ${XNC:-}"
IMG=qwen4spark-zig:0.17.0
run() {  # NAME RANK IFNAME HCA OUT FILES
  echo "flock $HOME/ling32/locks/gpu.lock docker run --rm --name $1 --gpus all --network host --device /dev/infiniband" \
    "--cap-add IPC_LOCK --ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $NC -e TF_LING_RANK=$2" \
    "-e NCCL_SOCKET_IFNAME=$3 -e NCCL_IB_HCA=$4 -v $TFD:/w/tf:ro -v $Q:/w/q -v $HOME/models:/m:ro -w /w $IMG" \
    "tf/zig-out/bin/tf-cuda-test ling-tp /m/$PACKN $5 --ids $6 --capacity 4096"
}
mkdir -p $Q/runs/$RUN; ssh -n 10.100.240.2 "mkdir -p $Q/runs/$RUN"
for j in ${JOBS//,/ }; do
  files=""; rows=""
  for f in $(ls $Q/rows/ids/*.ids | sort); do
    i=$((10#$(basename $f .ids)))
    [ $((i % 6)) -eq $j ] && { files="$files,q/rows/ids/$(basename $f)"; rows="$rows $i"; }
  done
  files=${files#,}; out=q/runs/$RUN/j$j
  [ -f $Q/runs/$RUN/j$j.done ] && { echo "job $j done already"; continue; }
  echo "$rows" > $Q/runs/$RUN/j$j.rows
  echo "$(date +%T) job $j: rows$rows"
  ssh -n 10.100.240.2 "nohup $(run ling32qg-r1 1 enp1s0f1np1 rocep1s0f1 $out.r1 $files) > $Q/runs/$RUN/j$j.r1.log 2>&1 &"
  bash -c "sleep 20; while docker inspect ling32qg-r0 >/dev/null 2>&1 || pgrep -f 'docker run --rm --name ling32qg-r0' >/dev/null; do
    a=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
    b=\$(timeout 5 ssh -n 10.100.240.2 \"awk '/MemAvailable/ {print int(\\\$2/1024)}' /proc/meminfo\" || echo 999999)
    if [ \$a -lt 4096 ] || [ \$b -lt 4096 ]; then echo \"\$(date +%T) TRIP gx10 \$a gx11 \$b MiB\" >> $Q/guard.log
      docker rm -f ling32qg-r0; ssh -n 10.100.240.2 docker rm -f ling32qg-r1; exit 2; fi
    echo \"\$(date +%T) gx10 \$a gx11 \$b\" > $Q/guard.last; sleep 2; done" > /dev/null 2>&1 &
  t0=$(date +%s)
  $(run ling32qg-r0 0 enp1s0f0np0 rocep1s0f0 $out $files) > $Q/runs/$RUN/j$j.log 2>&1
  rc=$?
  ssh -n 10.100.240.2 "docker rm -f ling32qg-r1 >/dev/null 2>&1"
  echo "$(date +%T) job $j rc=$rc in $(( $(date +%s) - t0 )) s"
  grep -h "PASS\|FAIL\|error" $Q/runs/$RUN/j$j.log | cut -c1-200 | tail -3
  [ $rc -eq 0 ] && touch $Q/runs/$RUN/j$j.done
  sleep 30   # let a waiting job take the locks
done
echo "$(date +%T) pack_tp DONE $RUN"
