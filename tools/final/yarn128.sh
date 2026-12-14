#!/bin/bash
# yarn128.sh (gx10): does the 1M window (YaRN on) cost drafted speed at 128K? The shipped recipe with CONTEXT=262144
# (native window, no YaRN), the same lc.py deep requests at 128K as ~/ling32-d3 (2 drafts, 1M window: 33.31 drafted,
# 23.68 plain). Waits for G6-DONE in ~/ling32-g6/out/summary.txt, then both GPU locks. YARN128-DONE last.
set -u
R=$HOME/ling32-recipe; D=$HOME/ling32-final; O=$D/yarn; S=$O/summary.txt; P1=10.100.240.2
L=$HOME/ling32/locks/gpu.lock; U=http://127.0.0.1:8888
mkdir -p $O; log() { echo "$(date +%T) $*" | tee -a $S; }
trap '(cd $R && ./stop.sh > /dev/null 2>&1); echo "$(date +%T) YARN128-DONE" >> $S' EXIT
both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }

while ! grep -q G6-DONE $HOME/ling32-g6/out/summary.txt 2>/dev/null; do sleep 120; done
for i in $(seq 1 720); do both_free && break; sleep 60; done
(cd $R && CONTEXT=262144 SHAPE=1m ./start.sh > $O/start.txt 2>&1) || { log "start failed: $(tail -2 $O/start.txt)"; exit 1; }
cp $R/logs/serve-config.txt $O/
log "up: $(grep -o "context [0-9]*" $O/start.txt | head -1)"
python3 $HOME/ling32-d3/lcd.py deep $U $O/deep.json --sizes 131072 --tokens 512 --root $HOME/ling32-long/tf \
  > $O/deep.txt 2>&1 &
P=$!; wait $P; log "deep rc=$?"
grep -E "MEAN|drafted == plain|ttft" $O/deep.txt | cut -c1-200 >> $S
log "1M window (d3, 2 drafts): $(grep "deep 128K" $HOME/ling32-d3/out/summary.txt | head -1)"
