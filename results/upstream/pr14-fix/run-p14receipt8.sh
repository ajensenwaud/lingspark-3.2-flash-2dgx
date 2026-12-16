#!/bin/bash
# run-p14receipt8.sh: the perf receipt part of run-p14fix8.sh again, with tf/tools whole (perf_receipt.py imports
# bench_evidence.py). Launchers bin/w13.sh and bin/w14.sh as run-p14fix8.sh left them. Ends RECEIPT8-DONE in round.log.
set -u
W=$HOME/up-tp2/p14fix; O=$W/out/fix8r; cd $W
B13=$(cat sha13); B14=$(cat sha14)
CK=ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0
PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
log() { echo "$(date +%T) $*" | tee -a $O/round.log; }
trap 'log RECEIPT8-DONE' EXIT
rm -rf rx/tf; tar -xf fix8.tar -C rx tf/tools
d=$O/receipt; rm -rf $d; mkdir -p $d; log "receipt 13 -> 14"
python3 rx/tf/tools/perf_receipt.py run --base-bin $W/bin/w13.sh --head-bin $W/bin/w14.sh --model $PACK --served-model ling \
  --serve-arg=--name --serve-arg=ling --serve-arg=--context --serve-arg=32768 --serve-arg=--max-tokens \
  --serve-arg=16384 --checkpoint-id $CK --chip gb10 --base-sha $B13 --head-sha $B14 \
  --claim "On two GB10s at TP=2, drafted decode with several streams verifies every draft Ling sets and decodes at least as fast as #13 with identical tokens." \
  --draft --check-draft --out $d/perf-receipt.json > $d/run.log 2>&1
log "receipt rc=$?"; tail -6 $d/run.log >> $O/round.log
for x in "--expect-base $B13" "--expect-base $B13 --allow-no-speedup"; do
  echo "== verify $x" >> $d/verify.txt
  python3 rx/tf/tools/perf_receipt.py verify $d/perf-receipt.json $x >> $d/verify.txt 2>&1; echo "rc=$?" >> $d/verify.txt
done
grep -E "^==|^rc=" $d/verify.txt | paste - - >> $O/round.log
