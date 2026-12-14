#!/bin/bash
# run.sh (gx10, ~/ling32-keep): the kept-rows fix, served. One arm on the ling32-keep build at --context 131072
# --parallel 8 with the release settings and the mtpft pack, through ldeep2.sh (W=~/ling32-keep: both GPU locks,
# the memory guard): TF_LING_KEEP_ROWS=slot, --decode-share 0.5, drafting on for every stream. lc8.py runs with
# the m2 nonce, so its replies compare with the KEEP_ROWS=copy base arm in ~/ling32-m2/out/base. Then
# multi_probe.py at 1, 2, 4, 6 and 8 streams on the same settings (serve4.sh: both GPU locks).
# Results in ~/ling32-keep/out/, summary in ~/ling32-keep/out/summary.txt, KEEP-DONE last.
#   ssh gx10 'cd ~/ling32-keep && nohup bash run.sh > run.log 2>&1 < /dev/null &'
set -u
A=$HOME/ling32-keep; O=$A/out; P1=10.100.240.2; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
BIN=tf/zig-out/native/bin/tensorfold-native; U=http://127.0.0.1:8897
HASH=7c7ff9983c785167  # sha256 of the nv01 build, first 16 hex digits
BASE_JSON=$HOME/ling32-m2/out/base/a8.json
mkdir -p $O; S=$O/summary.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) KEEP-DONE" >> $S' EXIT
REL="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"
REL="$REL -e TF_LING_MULTI=draft"
NEW="-e TF_LING_KEEP_ROWS=slot"
NEWARGS="--decode-share 0.5"
NONCE=m2a8

# the build on both nodes, the same bytes as on nv01, and the rank secret
for f in $BIN ldeep2.sh lc8.py lc.py multi_probe.py; do [ -e $A/$f ] || { log "missing $A/$f"; exit 1; }; done
[ -e $BASE_JSON ] || { log "missing $BASE_JSON"; exit 1; }
h0=$(sha256sum $A/$BIN | cut -c1-16)
[ "$h0" = "$HASH" ] || { log "gx10 binary $h0, nv01 built $HASH"; exit 1; }
ssh -n $P1 "mkdir -p $A/$(dirname $BIN)" && scp -q $A/$BIN $P1:$A/$BIN || { log "copy to gx11 failed"; exit 1; }
h1=$(ssh -n $P1 "sha256sum $A/$BIN" | cut -c1-16)
[ "$h1" = "$HASH" ] || { log "gx11 binary $h1, nv01 built $HASH"; exit 1; }
cp -n $HOME/ling32-exact/rank.secret $A/; ssh -n $P1 "mkdir -p $A && cp -n ~/ling32-exact/rank.secret $A/"
log "build $h0 on both nodes; nonce $NONCE"
trips() { cat $A/guard.log 2>/dev/null | grep -c TRIP; }
free_gpus() { flock $HOME/ling32/locks/gpu.lock true; ssh -n $P1 "flock ~/ling32/locks/gpu.lock true"; }

# the 8 x 128K agent run, as a8run.sh's new arm
o=$O/keep; t=a8keep; mkdir -p $o
free_gpus
log "a8 keep: $NEW $NEWARGS"
T0=$(trips)
(cd $A && W=$A PACK=$PK EXTRA_ENV="$REL $NEW" ARGS_MORE="$NEWARGS" bash ldeep2.sh start $t 131072 8) > $o/serve.txt 2>&1
if curl -sf $U/v1/models > /dev/null; then
  timeout 14400 python3 $A/lc8.py $U $o/a8.json --mem $A/$t.mem --tokens 512 --root $HOME/ling32-long/tf \
    --nonce $NONCE > $o/a8.txt 2>&1 &
  P=$!; wait $P; log "a8 keep: rc=$?"
  grep -E "TOTAL|LOW|reused|read|drafted ==|ERROR|AGENTS8" $o/a8.txt | cut -c1-240 >> $S
  [ "$(trips)" -gt "$T0" ] && log "a8 keep: MEMORY GUARD TRIPPED"
  grep -iE "out of memory|cudaErrorMemoryAllocation|OutOfMemory" $A/$t-r0.log | head -3 >> $S
  grep -E "prompt cache:|done chatcmpl|ling:" $A/$t-r0.log > $o/cache.txt
  cp $A/$t-r0.log $A/$t.mem $o/ 2>/dev/null
else
  log "a8 keep: serve failed"; tail -5 $o/serve.txt >> $S
fi
(cd $A && W=$A bash ldeep2.sh stop $t) > /dev/null
sleep 5
log "replies against the KEEP_ROWS=copy base arm (pass: every reply equal)"
python3 - $o/a8.json $BASE_JSON >> $S << 'EOF'
import json, sys
def load(p):
    try: return json.load(open(p))
    except Exception: return {}
n, b = load(sys.argv[1]), load(sys.argv[2])
bad = 0
for r in ("plain", "drafted", "read"):
    x = [s.get("sha") for s in b.get("rounds", {}).get(r, {}).get("streams", [])]
    y = [s.get("sha") for s in n.get("rounds", {}).get(r, {}).get("streams", [])]
    same = sum(1 for p, q in zip(x, y) if p and p == q)
    bad += len(x) - same
    print(f"{r}: {same} of {len(x)} replies equal base's")
print("REPLIES == BASE:", "PASS" if bad == 0 and n else "FAIL")
EOF

# the stream-count table on the same settings (serve4.sh: port 8921, its own guard, both GPU locks)
o=$O/multi; mkdir -p $o
free_gpus
log "multi: $NEW $NEWARGS"
W=$A PACK=$PK EXTRA_ENV="$REL $NEW" EXTRA_ARGS="$NEWARGS" $HOME/ling32-exact/serve4.sh start 131072 8 > $o/serve.txt 2>&1
if curl -sf http://127.0.0.1:8921/v1/models > /dev/null; then
  timeout 5400 python3 $A/multi_probe.py http://127.0.0.1:8921 $o/probe.json --streams 1,2,4,6,8 > $o/probe.txt 2>&1 &
  P=$!; wait $P; log "multi: probe rc=$?"
  grep -E "^x[0-9]|GATE" $o/probe.txt | cut -c1-240 >> $S
  cp $A/serve-r0.log $o/serve-r0.log
else
  log "multi: serve failed"; tail -5 $o/serve.txt >> $S
fi
W=$A $HOME/ling32-exact/serve4.sh stop > /dev/null
