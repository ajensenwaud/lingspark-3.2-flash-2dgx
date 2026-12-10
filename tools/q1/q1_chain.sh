#!/bin/bash
# q1_chain.sh (gx11): after the pack arm (gx10 pack_tp.sh) ends, the FP8 teacher on gx11's GPU, then the pack scorer.
#   setsid nohup ~/ling32qg/tools/q1_chain.sh > ~/ling32qg/chain.out 2>&1 < /dev/null &
# STEPS=wait,teacher,score (default all). The teacher holds gx11's GPU lock for its own life only; a guard removes its
# container when MemAvailable drops under 4 GiB. Logs: ~/ling32qg/teacher.log, ~/ling32qg/score.log.
set -u
Q=$HOME/ling32qg
STEPS=${STEPS:-wait,teacher,score}
IMG=inkspark-exl3:latest
DOCK="-u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e TRITON_CACHE_DIR=/tmp/triton -e TORCH_EXTENSIONS_DIR=/tmp/torch_ext -v $HOME/models:$HOME/models:ro -v $Q:$Q -w $Q"
has() { [[ ",$STEPS," == *",$1,"* ]]; }
if has wait; then
  until ssh -n 10.100.240.1 "grep -q 'pack_tp DONE' ~/ling32qg/pack_tp.out"; do sleep 120; done
  echo "$(date +%T) pack arm done"
fi
if has teacher; then
  ( sleep 30; while docker inspect ling32qg-teacher >/dev/null 2>&1 || pgrep -f "name ling32qg-teacher" >/dev/null; do
      a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
      [ "$a" -lt 4096 ] && { echo "$(date +%T) TRIP $a MiB" >> $Q/guard.log; docker rm -f ling32qg-teacher; break; }
      echo "$(date +%T) $a" > $Q/teacher.mem; sleep 2; done ) > /dev/null 2>&1 &
  echo "$(date +%T) teacher start"
  flock $HOME/ling32/locks/gpu.lock docker run --rm --name ling32qg-teacher --gpus all --ipc=host $DOCK \
    --entrypoint python3 $IMG tools/teacher.py $Q/flat rows/rows.jsonl teacher ${TEACHER_ARGS:-} > $Q/teacher.log 2>&1
  echo "$(date +%T) teacher rc=$?"
fi
if has score; then
  rsync -a 10.100.240.1:ling32qg/runs/pack/ $Q/runs/pack/
  docker run --rm --name ling32qg-score $DOCK --entrypoint python3 $IMG tools/score_pack.py teacher rows/rows.jsonl \
    runs/pack score > $Q/score.log 2>&1
  echo "$(date +%T) score rc=$?"; tail -1 $Q/score.log
fi
echo "$(date +%T) q1_chain DONE"
