#!/bin/bash
# prof-p14fix.sh TAG BIN [STREAMS]: serve BIN (under ~/up-tp2/p14fix) with TF_SHARED_PRICE_LOG=1 at
# --parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5, run multi_probe, keep logs in out/TAG; ends TAG-DONE.
set -u
W=$HOME/up-tp2/p14fix; T=$1; O=$W/out/$T; P1=10.100.240.2; mkdir -p $O; cd $W
log() { echo "$(date +%T) $*" | tee -a $O/run.log; }
trap 'BIN=$2 ./serve-p14fix.sh stop > /dev/null; log $T-DONE' EXIT
BIN=$2 EXTRA_ENV="-e TF_SHARED_PRICE_LOG=1 ${XENV:-}" EXTRA_ARGS="--mtp-drafts 2 --decode-share 0.5" ./serve-p14fix.sh start > $O/start.txt 2>&1
log "start rc=$? $(cat $O/start.txt | tail -1)"
timeout 5400 python3 $HOME/ling32-graphs/multi_probe.py http://127.0.0.1:8921 $O/multi.json --streams ${3:-1,2,4,8} > $O/multi.txt 2>&1
log "probe rc=$?"; grep -E "^x|GATE" $O/multi.txt | sed 's/; spec.*//' >> $O/run.log
cp serve-r0.log $O/r0.log; scp -q $P1:$W/serve-r1.log $O/r1.log
