#!/bin/bash
# Bisect of PR 13's lost needle on the release image (lingspark32:401e05f0379f-video) through gx10:~/ling32-recipe's
# start.sh and stop.sh, each step the 13 receipt's run: lcd.py deep at 128K, 256K and 512K in one conversation, its
# fixed seed (needle at 75% of the document, ~393K tokens; second fact at 10%). The copy here also prints the needle
# reply. Steps (args, in order; default b c a):
#   a: shipped settings, 1M: TF_LING_KV8=on TF_LING_KV_SPLIT=off
#   b: 1M with the release's own split: TF_LING_KV8=off TF_LING_KV_SPLIT=on
#   c: no split, bf16 cache, YaRN on: TF_LING_KV8=off TF_LING_KV_SPLIT=off at --context 540672 (a whole bf16 cache
#      at 1M does not fit)
# Run from gx10: setsid nohup ~/up-tp2/b13/run.sh [a|b|c]... > ~/up-tp2/b13/out/run.nohup 2>&1 < /dev/null &
set -u
W=$HOME/up-tp2/b13; O=$W/out; R=$HOME/ling32-recipe; U=http://127.0.0.1:8888
mkdir -p $O
log() { echo "$(date +%T) $*" | tee -a $O/run.log; }
trap '(cd $R && ./stop.sh) > /dev/null 2>&1; log B13-DONE' EXIT
python3 - "$HOME/ling32-d3/lcd.py" "$W/lc.py" <<'EOF'
import sys
s = open(sys.argv[1]).read()
old = "print(f\"needle: {'FOUND' if cell['needle_found'] else 'NOT FOUND'} (expected {code})\", flush=True)"
assert s.count(old) == 1
s = s.replace(old, old[:-14] + " | {n1['text'][:120]!r}\", flush=True)")
open(sys.argv[2], "w").write(s)
EOF
base="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_MULTI=draft"
step() {  # TAG CONTEXT KV8 SPLIT
  log "$1: start --context $2 TF_LING_KV8=$3 TF_LING_KV_SPLIT=$4"
  if ! (cd $R && CONTEXT=$2 LING_ENV="$base -e TF_LING_KV8=$3 -e TF_LING_KV_SPLIT=$4" ./start.sh) > $O/$1-start.txt 2>&1
  then log "$1: start failed"; tail -5 $O/$1-start.txt >> $O/run.log; (cd $R && ./stop.sh) > /dev/null 2>&1; return; fi
  grep -h "up after\|positions\|stream" $O/$1-start.txt | tail -3 >> $O/run.log
  docker logs lingspark32 2>&1 | grep -i "positions\|yarn\|split\|stream" | head -5 >> $O/run.log
  timeout 14400 python3 $W/lc.py deep $U $O/$1.json --sizes 131072,262144,524288 --tokens 512 \
    --root $HOME/ling32-long/tf > $O/$1.txt 2>&1
  log "$1: deep rc=$?"; grep -h "MEAN\|needle\|follow-up\|FAIL" $O/$1.txt >> $O/run.log
  docker logs lingspark32 > $O/$1-r0.log 2>&1
  (cd $R && ./stop.sh) > $O/$1-stop.txt 2>&1
}
a() { step a 1048576 on off; }
b() { step b 1048576 off on; }
c() { step c 540672 off off; }
for s in ${@:-b c a}; do $s; done
