#!/bin/bash
# After the release bisect (bisect13-gx10.sh writes B13-DONE), on the up-ling-17 build in ~/up-tp2/t17 (24eab2f9d; the
# head 30e62648f adds only a gate test) through serve-t17.sh, both GPU locks:
#   long2:   13 again: --rope-yarn 4 --context 1048576, lcd.py deep at 128K, 256K and 512K, the receipt's seed, with the
#            needle reply kept and lc_probe.py's extra turn (the code called made up, its line quoted)
#   multi64: 15: --context 65536 --parallel 8 --decode-share 0.5, lc8.py at 64K (fill, plain, drafted, read beside),
#            fixed nonce
# Run from gx10: setsid nohup ~/up-tp2/t17/rerun.sh [long2|multi64]... > ~/up-tp2/t17/out2/run.nohup 2>&1 < /dev/null &
set -u
W=$HOME/up-tp2/t17; O=$W/out2; P1=10.100.240.2; S=$W/serve-t17.sh; U=http://127.0.0.1:8921; C=$HOME/ling32-long/tf
mkdir -p $O
log() { echo "$(date +%T) $*" | tee -a $O/run.log; }
trap '$S stop > /dev/null 2>&1; log RERUN-DONE' EXIT
grep -m1 -q B13-DONE <(timeout 18000 tail -n +1 -F $HOME/up-tp2/b13/out/run.log)
python3 $W/lc_probe.py $HOME/ling32-d3/lcd.py $W/lcq.py ling >> $O/run.log 2>&1 || { log "lcq.py failed"; exit 1; }
up() {  # TAG CONTEXT PARALLEL FLAGS
  log "$1: start --context $2 --parallel $3 $4"
  EXTRA_ARGS="$4" $S start $2 $3 > $O/$1-start.txt 2>&1
  local rc=$?
  log "$1: start rc=$rc; $(tr '\n' ' ' < $W/serve.mem)$(grep -h 'up after\|exited\|not up' $O/$1-start.txt)"
  return $rc
}
down() {  # TAG
  cp $W/serve-r0.log $O/$1-r0.log; cp $W/serve.memlog $O/$1.memlog
  $S stop > /dev/null; scp -q $P1:$W/serve-r1.log $O/$1-r1.log
  log "$1: stopped; low MemAvailable $(awk 'NR==1{a=$2;b=$3} $2<a{a=$2} $3<b{b=$3} END{print "gx10 " a " gx11 " b " MiB"}' $O/$1.memlog)"
}
long2() {
  up long2 1048576 1 "--rope-yarn 4 --mtp-drafts 2" || { down long2; return; }
  timeout 14400 python3 $W/lcq.py deep $U $O/long2.json --sizes 131072,262144,524288 --tokens 512 --root $C \
    > $O/long2.txt 2>&1
  log "long2: deep rc=$?"; grep -h "MEAN\|needle\|follow-up\|probe\|FAIL" $O/long2.txt >> $O/run.log
  down long2
}
multi64() {
  up multi64 65536 8 "--mtp-drafts 2 --decode-share 0.5" || { down multi64; return; }
  timeout 14400 python3 $W/lc8.py $U $O/a64.json --mem $W/serve.memlog --tokens 512 --root $C --nonce up17fixed64 \
    --context 65536 > $O/a64.txt 2>&1
  log "multi64: lc8 rc=$?"; grep -E "TOTAL|reused|beside|LOW|==|AGENTS8" $O/a64.txt >> $O/run.log
  down multi64
}
log "head $(cat $W/HEAD); $(sha256sum $W/tf/zig-out/native/bin/tensorfold-native | cut -c1-16)"
for step in ${@:-long2 multi64}; do $step; done
