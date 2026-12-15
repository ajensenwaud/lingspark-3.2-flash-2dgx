#!/bin/bash
# Neutral needle at ~393K (lc_neutral.py: a shelf number, not a "secret launch code"), one cold 512K prompt (lcd.py deep
# --sizes 524288, the receipt's document and seed), drafted against plain, then the needle and follow-up turns:
#   u: PR 13's split cache: the up-ling-17 build in ~/up-tp2/t17 through serve-t17.sh, --rope-yarn 4 --context 1048576
#   r: the release image with the split off and a bf16 cache: ~/ling32-recipe CONTEXT=540672 TF_LING_KV8=off
#      TF_LING_KV_SPLIT=off (YaRN on past 262,144 as at 1M; a whole bf16 cache at 1M does not fit)
# Waits for rerun.sh's RERUN-DONE. Run from gx10:
#   setsid nohup ~/up-tp2/n13/run.sh [u|r]... > ~/up-tp2/n13/out/run.nohup 2>&1 < /dev/null &
set -u
N=$HOME/up-tp2/n13; O=$N/out; W=$HOME/up-tp2/t17; R=$HOME/ling32-recipe; C=$HOME/ling32-long/tf
mkdir -p $O
log() { echo "$(date +%T) $*" | tee -a $O/run.log; }
trap '$W/serve-t17.sh stop > /dev/null 2>&1; (cd $R && ./stop.sh) > /dev/null 2>&1; log N13-DONE' EXIT
grep -m1 -q RERUN-DONE <(timeout 18000 tail -n +1 -F $W/out2/run.log)
cp $W/serve-r0.log $W/out2/long2-r0.log
python3 $N/lc_neutral.py $HOME/ling32-d3/lcd.py $N/lcu.py ling >> $O/run.log 2>&1 || exit 1
python3 $N/lc_neutral.py $HOME/ling32-d3/lcd.py $N/lcr.py >> $O/run.log 2>&1 || exit 1
deep() {  # TAG CLIENT URL
  timeout 10800 python3 $2 deep $3 $O/$1.json --sizes 524288 --tokens 128 --root $C > $O/$1.txt 2>&1
  log "$1: deep rc=$?"; grep -h "MEAN\|needle\|follow-up\|FAIL" $O/$1.txt >> $O/run.log
}
u() {
  log "u: serve-t17.sh start 1048576 1 --rope-yarn 4 --mtp-drafts 2"
  EXTRA_ARGS="--rope-yarn 4 --mtp-drafts 2" $W/serve-t17.sh start 1048576 1 > $O/u-start.txt 2>&1 \
    || { log "u: start failed"; $W/serve-t17.sh stop > /dev/null; return; }
  deep u $N/lcu.py http://127.0.0.1:8921
  cp $W/serve-r0.log $O/u-r0.log; $W/serve-t17.sh stop > /dev/null
}
r() {
  log "r: recipe CONTEXT=540672 TF_LING_KV8=off TF_LING_KV_SPLIT=off"
  if ! (cd $R && CONTEXT=540672 LING_ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_MULTI=draft \
      -e TF_LING_KV8=off -e TF_LING_KV_SPLIT=off" ./start.sh) > $O/r-start.txt 2>&1
  then log "r: start failed"; (cd $R && ./stop.sh) > /dev/null 2>&1; return; fi
  docker logs lingspark32 2>&1 | grep "positions" | head -1 >> $O/run.log
  deep r $N/lcr.py http://127.0.0.1:8888
  docker logs lingspark32 > $O/r-r0.log 2>&1; (cd $R && ./stop.sh) > /dev/null 2>&1
}
for s in ${@:-u r}; do $s; done
