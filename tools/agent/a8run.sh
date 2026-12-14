#!/bin/bash
# a8run.sh (gx10): the 8 x 128K agent setting, base against new, on one build (~/ling32-m2/tf: ling32-multi plus
# kept rows in slots and the plain-streams switch). Each arm is a fresh serve at --context 131072 --parallel 8 with
# the release settings and the mtpft pack, through ldeep2.sh (W=~/ling32-m2: both GPU locks, the memory guard):
#   base  TF_LING_KEEP_ROWS=copy, TF_LING_PLAIN_STREAMS=0, the engine's default decode share (as served on 14 Dec)
#   new   TF_LING_KEEP_ROWS=slot, TF_LING_PLAIN_STREAMS=$PLAIN (7), --decode-share $SHARE (0.5)
# lc8.py runs on each arm with one nonce, so replies compare across arms: fill, plain, drafted, then a new 128K
# document read while seven streams decode. Then multi_probe.py at 1, 2, 4, 6 and 8 streams on the new settings
# (serve4.sh, as multi.sh). Results in ~/ling32-m2/out/, summary in ~/ling32-m2/out/summary.txt, M2-DONE last.
#   ssh gx10 'cd ~/ling32-m2 && nohup bash a8run.sh > a8run.log 2>&1 < /dev/null &'
set -u
A=$HOME/ling32-m2; O=$A/out; P1=10.100.240.2; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
BIN=tf/zig-out/native/bin/tensorfold-native; U=http://127.0.0.1:8897
mkdir -p $O; S=$O/summary.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) M2-DONE" >> $S' EXIT
REL="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"
REL="$REL -e TF_LING_MULTI=draft"
BASE="-e TF_LING_KEEP_ROWS=copy -e TF_LING_PLAIN_STREAMS=0"
NEW="-e TF_LING_KEEP_ROWS=slot -e TF_LING_PLAIN_STREAMS=${PLAIN:-7}"
NEWARGS="--decode-share ${SHARE:-0.5}"
NONCE=${NONCE:-m2a8}

# the build and the rank secret on both nodes, the same bytes on each
for f in $BIN ldeep2.sh lc8.py lc.py multi_probe.py; do [ -e $A/$f ] || { log "missing $A/$f"; exit 1; }; done
ssh -n $P1 "mkdir -p $A/$(dirname $BIN)" && scp -q $A/$BIN $P1:$A/$BIN || { log "copy to gx11 failed"; exit 1; }
h0=$(sha256sum $A/$BIN | cut -c1-16); h1=$(ssh -n $P1 "sha256sum $A/$BIN" | cut -c1-16)
[ "$h0" = "$h1" ] || { log "binary differs: gx10 $h0 gx11 $h1"; exit 1; }
cp -n $HOME/ling32-exact/rank.secret $A/; ssh -n $P1 "cp -n ~/ling32-exact/rank.secret $A/"
log "build $h0 on both nodes; nonce $NONCE"
trips() { cat $HOME/ling32-prefill/guard.log $A/guard.log 2>/dev/null | grep -c TRIP; }
free_gpus() { flock $HOME/ling32/locks/gpu.lock true; ssh -n $P1 "flock ~/ling32/locks/gpu.lock true"; }

a8() {  # NAME EXTRA_ENV EXTRA_ARGS
  local o=$O/$1 t=a8$1; mkdir -p $o
  free_gpus
  log "a8 $1: $2 $3"
  T0=$(trips)
  (cd $A && W=$A PACK=$PK EXTRA_ENV="$REL $2" ARGS_MORE="$3" bash ldeep2.sh start $t 131072 8) > $o/serve.txt 2>&1
  if ! curl -sf $U/v1/models > /dev/null; then
    log "a8 $1: serve failed"; tail -5 $o/serve.txt >> $S; (cd $A && W=$A bash ldeep2.sh stop $t) > /dev/null; return 1
  fi
  timeout 14400 python3 $A/lc8.py $U $o/a8.json --mem $A/$t.mem --tokens 512 --root $HOME/ling32-long/tf \
    --nonce $NONCE > $o/a8.txt 2>&1 &
  P=$!; wait $P; log "a8 $1: rc=$?"
  grep -E "TOTAL|LOW|reused|read|drafted ==|ERROR|AGENTS8" $o/a8.txt | cut -c1-240 >> $S
  [ "$(trips)" -gt "$T0" ] && log "a8 $1: MEMORY GUARD TRIPPED"
  grep -iE "out of memory|cudaErrorMemoryAllocation|OutOfMemory" $A/$t-r0.log | head -3 >> $S
  grep -E "prompt cache:|done chatcmpl|ling:" $A/$t-r0.log > $o/cache.txt
  cp $A/$t-r0.log $A/$t.mem $o/ 2>/dev/null
  (cd $A && W=$A bash ldeep2.sh stop $t) > /dev/null
  sleep 5
}

a8 base "$BASE" ""
a8 new "$NEW" "$NEWARGS"
log "replies, new against base (a prompt resumed from its kept state against the same prompt read afresh)"
python3 - $O >> $S << 'EOF'
import json, sys
o = sys.argv[1]
def load(a):
    try: return json.load(open(f"{o}/{a}/a8.json"))
    except Exception: return {}
b, n = load("base"), load("new")
for r in ("plain", "drafted", "read"):
    x = [s.get("sha") for s in b.get("rounds", {}).get(r, {}).get("streams", [])]
    y = [s.get("sha") for s in n.get("rounds", {}).get(r, {}).get("streams", [])]
    same = sum(1 for p, q in zip(x, y) if p and p == q)
    print(f"{r}: {same} of {len(y)} replies equal base's")
EOF

# the stream-count table on the new settings, as multi.sh (serve4.sh: port 8921, its own guard, both GPU locks)
o=$O/multi; mkdir -p $o
free_gpus
log "multi: $NEW $NEWARGS"
W=$A PACK=$PK EXTRA_ENV="$REL $NEW" EXTRA_ARGS="$NEWARGS" $HOME/ling32-exact/serve4.sh start 131072 8 > $o/serve.txt 2>&1
if curl -sf http://127.0.0.1:8921/v1/models > /dev/null; then
  timeout 5400 python3 $A/multi_probe.py http://127.0.0.1:8921 $o/probe.json --streams 1,2,4,6,8 > $o/probe.txt 2>&1 &
  P=$!; wait $P; log "multi: probe rc=$?"
  grep -E "^x[0-9]|GATE" $o/probe.txt | cut -c1-240 >> $S
  grep -E "ling mtp timing|windows by drafts" $A/serve-r0.log | tail -20 > $o/timing.txt
  cp $A/serve-r0.log $o/serve-r0.log
else
  log "multi: serve failed"; tail -5 $o/serve.txt >> $S
fi
$HOME/ling32-exact/serve4.sh stop > /dev/null
