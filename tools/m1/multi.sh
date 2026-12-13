#!/bin/bash
# multi.sh (gx10): several streams at once, base against new. One build (ling32-multi: ling32-prefill + the plan
# kernel + every stream drafting) served with TF_LING_MULTI off, draft and rows, then the release build
# (ling32-prefill) as the reference. Each serve: 8 slots, the mtpft pack, the release settings; multi_probe.py at
# 1, 2, 4 and 8 streams, plain and drafted, with the gates concurrent == solo and drafted == plain.
# serve4.sh takes each node's GPU lock for its rank's life, so this waits for the other jobs on its own.
# Results ~/ling32-multi/out/<arm>/, summary ~/ling32-multi/out/summary.txt, MULTI-DONE last.
set -u
M=$HOME/ling32-multi; O=$M/out; P1=10.100.240.2; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
mkdir -p $O; S=$O/summary.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) MULTI-DONE" >> $S' EXIT
ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"
BIN=tf/zig-out/native/bin/tensorfold-native
for d in $M $HOME/ling32-prefill; do
  [ -x $d/$BIN ] && ssh -n $P1 "test -x $d/$BIN" || { log "missing $d/$BIN on gx10 or gx11"; exit 1; }
done
cp -n $HOME/ling32-exact/rank.secret $M/; ssh -n $P1 "mkdir -p $M; cp -n ~/ling32-exact/rank.secret $M/"
cp -n $HOME/ling32-exact/rank.secret $HOME/ling32-prefill/ 2>/dev/null
ssh -n $P1 "cp -n ~/ling32-exact/rank.secret ~/ling32-prefill/" 2>/dev/null

arm() {  # NAME DIR EXTRA_ENV
  local o=$O/$1; mkdir -p $o
  log "arm $1: W=$2 $3"
  W=$2 PACK=$PK EXTRA_ENV="$ENV $3" $HOME/ling32-exact/serve4.sh start 131072 8 > $o/serve.txt 2>&1
  if ! curl -sf http://127.0.0.1:8921/v1/models > /dev/null; then
    log "arm $1: serve failed"; tail -5 $o/serve.txt >> $S; $HOME/ling32-exact/serve4.sh stop; return 1
  fi
  timeout 5400 python3 $M/multi_probe.py http://127.0.0.1:8921 $o/probe.json > $o/probe.txt 2>&1
  log "arm $1: probe rc=$?"
  grep -E "^x[0-9]|GATE" $o/probe.txt | cut -c1-240 >> $S
  grep -E "ling mtp timing|windows by drafts" $2/serve-r0.log | tail -20 > $o/timing.txt
  cp $2/serve-r0.log $o/serve-r0.log
  $HOME/ling32-exact/serve4.sh stop > /dev/null
  sleep 5
}

arm off $M "-e TF_LING_MULTI=off" || exit 1
arm draft $M "-e TF_LING_MULTI=draft"
arm rows $M "-e TF_LING_MULTI=rows"
arm base $HOME/ling32-prefill ""
log "shas: off against base, per prompt and stream count"
python3 - $O >> $S << 'EOF'
import json, sys
o = sys.argv[1]
def load(a):
    try: return {(r["prompt"], r["streams"], r["arm"]): r["sha"] for r in json.load(open(f"{o}/{a}/probe.json"))}
    except Exception as e: return {}
b = load("base")
for a in ("off", "draft", "rows"):
    x = load(a)
    same = sum(1 for k in x if b.get(k) == x[k])
    print(f"{a}: {same} of {len(x)} replies equal the release build's")
EOF
