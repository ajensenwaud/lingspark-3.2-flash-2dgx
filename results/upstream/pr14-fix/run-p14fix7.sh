#!/bin/bash
# run-p14fix7.sh: PR 14 with every draft of a shared round verified, far slower depths probed rarely, no shared pass, on gx10 + gx11 from
# ~/up-tp2/p14fix. Builds fix7.tar (new 14) through build-p14fix.sh, multi_probe at 1,2,4,8, then 1,8 twice more
# (prof-p14fix.sh; the 1-stream arm gives the 8-stream runs their gates), builds b13.tar (13's head, one retry), then the
# perf receipt base 13 head 14 through tp2-wrap.sh launchers and verify --expect-base 13.
# Run: setsid nohup ./run-p14fix7.sh > launch-fix7.log 2>&1 < /dev/null &   Ends FIX7-DONE in out/fix7r/round.log.
set -u
W=$HOME/up-tp2/p14fix; P1=10.100.240.2; O=$W/out/fix7r; mkdir -p $O; cd $W
B13=$(cat sha13); B14=$(cat sha14)
CK=ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0
PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
log() { echo "$(date +%T) $*" | tee -a $O/round.log; }
trap 'log FIX7-DONE' EXIT
built() { NOPROF=1 ./build-p14fix.sh $1 > /dev/null 2>&1; grep -q "hash check OK" out/$1/build-run.log || return 1
  log "$1 built: $(grep 'hash check OK' out/$1/build-run.log | cut -c10-)"; }
probe() { ./prof-p14fix.sh $1 $2 $3 > /dev/null 2>&1
  log "$1: $(grep -E '^x.*aggregate|GATE' out/$1/multi.txt | sed 's/ (groups.*//; s/ *aggregate *//' | tr '\n' '|')"; }
log "fix7 run: 13 $B13, 14 $B14"
rm -rf out/fix7 out/fix7b out/fix7c out/b13
built fix7 || { log "fix7 build failed"; exit 1; }
probe fix7 z-fix7 1,2,4,8
probe fix7b z-fix7 1,8
probe fix7c z-fix7 1,8
built b13 || { rm -rf out/b13; built b13; } || { log "b13 build failed"; exit 1; }
mkdir -p rx bin; tar -xf fix7.tar -C rx tf/tools/perf_receipt.py
for n in 13:b13 14:fix7; do
  k=${n%%:*}; t=${n#*:}
  rm -rf rx/$k; mkdir -p rx/$k; cp -a z-$t rx/$k/zig-out; cp rank.secret rx/$k/
  ssh -n $P1 "rm -rf $W/rx/$k; mkdir -p $W/rx/$k; cp -a $W/z-$t $W/rx/$k/zig-out; cp $W/rank.secret $W/rx/$k/"
  h=$(sha256sum rx/$k/zig-out/native/bin/tensorfold-native | cut -d' ' -f1)
  printf '#!/bin/bash\n# TP=2 launcher of tensorfold-native sha256 %s (PR %s head)\nexec %s/tp2-wrap.sh %s/rx/%s "" "$@"\n' \
    "$h" "$k" "$W" "$W" "$k" > bin/w$k.sh
  chmod +x bin/w$k.sh
done
sha256sum bin/*.sh rx/*/zig-out/native/bin/tensorfold-native > $O/binaries.sha256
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
