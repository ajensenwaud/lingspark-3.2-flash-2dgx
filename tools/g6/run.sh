#!/bin/bash
# run.sh (gx10, ~/ling32-g6): G6 answer quality on the shipped recipe. Waits until the GPU lock is free on both
# Sparks at once, starts the recipe with SHAPE=1m, sends the 100 OmniDocBench pages and the 100 MVBench clips
# (g6.py; the first items of each set are the client's live test), stops the recipe, then scores. The last line of
# out/summary.txt is G6-DONE.
#   setsid nohup ~/ling32-g6/run.sh > ~/ling32-g6/run.out 2>&1 < /dev/null &
set -u
G=$HOME/ling32-g6; R=$HOME/ling32-recipe; O=$G/out; P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock
URL=http://127.0.0.1:8888; S=$O/summary.txt; up=0
mkdir -p "$O"; : > "$S"
log() { echo "$(date '+%F %T') $*" | tee -a "$O/run.log"; }
both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }
finish() {
  [ $up = 1 ] && { log "stopping the recipe"; (cd "$R" && ./stop.sh >> "$O/run.log" 2>&1); up=0; }
  echo "G6-DONE $(date '+%F %T')" >> "$S"
}
trap finish EXIT
log "G6 run on $(cd "$R" && source scripts/config.sh && echo "$IMAGE")"
for try in 1 2 3 4 5 6; do
  log "waiting for both GPU locks (try $try)"
  for i in $(seq 1 1440); do both_free && break; sleep 60; done   # up to 24 h
  (cd "$R" && SHAPE=1m ./start.sh >> "$O/run.log" 2>&1); rc=$?
  [ $rc = 0 ] && { up=1; break; }
  [ $rc = 3 ] && { log "a lock was taken in between"; continue; }
  log "start.sh failed (rc $rc)"; break
done
if [ $up = 0 ]; then echo "FAIL: the recipe did not start" >> "$S"; exit 1; fi
log "recipe up; OmniDocBench pages"
t0=$(date +%s)
python3 "$G/g6.py" docs "$URL" "$G/data" "$O/docs.jsonl" >> "$O/run.log" 2>&1; rd=$?
t1=$(date +%s)
log "docs done (rc $rd, $(( (t1 - t0) / 60 )) min); MVBench clips"
python3 "$G/g6.py" video "$URL" "$G/data" "$O/video.jsonl" >> "$O/run.log" 2>&1; rv=$?
t2=$(date +%s)
log "video done (rc $rv, $(( (t2 - t1) / 60 )) min)"
(cd "$R" && ./stop.sh >> "$O/run.log" 2>&1); up=0
log "recipe stopped; scoring"
{
  echo "G6 vision quality, $(date '+%F %T'): recipe SHAPE=1m, greedy, thinking off"
  echo "Model card: OmniDocBench 1.5 overall 92.1 (full set; text, tables and formulas); no video benchmark on the card"
  echo "Pages took $(( (t1 - t0) / 60 )) min (client rc $rd), clips $(( (t2 - t1) / 60 )) min (client rc $rv)"
  python3 "$G/g6.py" score "$G/data" "$O" 2>&1
} >> "$S"
log "summary written"
