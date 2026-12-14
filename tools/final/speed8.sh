#!/bin/bash
# speed8.sh (gx10): several streams on the shipped recipe (SHAPE=8x128k, image and defaults from scripts/config.sh):
# multi_probe at 1, 2, 4, 6 and 8 streams, plain and drafted, with the concurrent == solo and drafted == plain gates.
# Waits for D3-DONE in ~/ling32-d3/out/summary.txt, then both GPU locks. Results ~/ling32-final/out, SPEED8-DONE last.
set -u
R=$HOME/ling32-recipe; D=$HOME/ling32-final; O=$D/out; S=$O/summary.txt; P1=10.100.240.2
L=$HOME/ling32/locks/gpu.lock; NAME=Ling-3.2-flash
mkdir -p $O; log() { echo "$(date +%T) $*" | tee -a $S; }
trap '(cd $R && ./stop.sh > /dev/null 2>&1); echo "$(date +%T) SPEED8-DONE" >> $S' EXIT
both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }

while ! grep -q D3-DONE $HOME/ling32-d3/out/summary.txt 2>/dev/null; do sleep 120; done
for i in $(seq 1 720); do both_free && break; sleep 60; done
sed "s/\"model\": \"ling\"/\"model\": \"$NAME\"/" $HOME/ling32-exact/mtp_probe.py > $D/mtp_probe.py
sed "s|os.path.expanduser(\"~/ling32-exact\")|os.path.expanduser(\"~/ling32-final\")|" \
  $HOME/ling32-graphs/multi_probe.py > $D/multi_probe.py
grep -q "\"model\": \"$NAME\"" $D/mtp_probe.py && grep -q "ling32-final" $D/multi_probe.py || { log "probe copy failed"; exit 1; }

log "start SHAPE=8x128k ($(cd $R && source scripts/config.sh && echo "$IMAGE"))"
(cd $R && SHAPE=8x128k ./start.sh > $O/start.txt 2>&1) || { log "start failed: $(tail -2 $O/start.txt)"; exit 1; }
cp $R/logs/serve-config.txt $O/
timeout 7200 python3 $D/multi_probe.py http://127.0.0.1:8888 $O/probe.json --streams 1,2,4,6,8 > $O/probe.txt 2>&1 &
P=$!; wait $P; log "probe rc=$?"
grep -E "^x|GATE" $O/probe.txt | sed -E "s/; spec.*//" >> $S
