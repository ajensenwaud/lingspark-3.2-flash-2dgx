#!/bin/bash
# p14-tp2-gx10.sh: PR 14 re-cut (each stream's own timing sets its draft depth in shared rounds), TP=2 on gx10 + gx11.
# Run on gx10 from W=~/up-tp2/p14 with src/13 and src/14 (git archive of each head) in place:
#   setsid nohup ~/up-tp2/p14/run.sh [builds multi receipt]... > ~/up-tp2/p14/run.nohup 2>&1 < /dev/null &
# builds:  13 and 14 built side by side in Docker under one hold of gx10's GPU lock (rc's caches), zig-out to
#          out/<PR> on both nodes with sha256 (host tests run on nv01). multi: serve.sh (serve-t17.sh renamed) --parallel 8 --context 129024 --decode-share 0.5,
#          multi_probe at 1/2/4/8 streams plain and drafted. receipt: tools/perf_receipt.py run, base 13 and head
#          14 through tp2-wrap.sh launchers (receipts-gx10.sh), then verify --expect-base 13. Ends P14-DONE in run.log.
set -u
W=$HOME/up-tp2/p14; P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock; O=$W/res
PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
CK=ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0
declare -A SHA=([13]=68fd300e5bc944de0c9bbd05dda4bd1829ce8222 [14]=c5ed43b7288c82cd65fbb0f49b5ba7744fb2d0ae)
IMG=qwen4spark-zig:0.17.0
log() { echo "$(date +%T) $*" | tee -a $O/run.log; }
trap 'docker rm -f p14-build13 p14-build14 > /dev/null 2>&1; $W/serve.sh stop > /dev/null 2>&1; log P14-DONE' EXIT
cd $W; mkdir -p $O bin out

tree() {  # PR: tf<PR>/ holds src/<PR> over rc's caches
  local t=$W/tf$1; [ -d $t ] || cp -a $HOME/up-tp2/rc/tf $t
  rsync -a --delete --exclude /.zig-cache --exclude /.zig-global --exclude '/zig-out*' src/$1/ $t/; rm -rf $t/zig-out
}
ship() {  # PR: zig-out to out/<PR> on both nodes, sha256 checked on gx11
  local n=$1
  rm -rf out/$n; mkdir -p out/$n; cp -a tf$n/zig-out out/$n/; cp $HOME/up-tp2/t17/rank.secret out/$n/
  ssh -n $P1 "mkdir -p $W/out/$n"; rsync -a --delete out/$n/ $P1:$W/out/$n/
  (cd out/$n && find zig-out -type f | sort | xargs sha256sum) > $O/zig-out-$n.sha256
  ssh $P1 "cd $W/out/$n && sha256sum -c --quiet -" < $O/zig-out-$n.sha256 || { log "gx11 hash check $n FAILED"; return 1; }
  log "gx11 hash check $n OK, $(wc -l < $O/zig-out-$n.sha256) files; native $(sha256sum out/$n/zig-out/native/bin/tensorfold-native | cut -c1-16)"
}
builds() {  # 13 and 14 side by side in one hold of gx10's GPU lock
  local s; s=$(date +%s); tree 13; tree 14
  flock $L bash -c "for n in 13 14; do docker run --rm --name p14-build\$n --user $(id -u):$(id -g) -e HOME=/tmp \
    -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=10 --memory=40g -v $W/tf\$n:/work -w /work $IMG bash -c \
    'NVCC=\$(which nvcc); zig build install native -j10 -Dnvcc=\$NVCC -Dtp-nvcc=\$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
    > $O/build-\$n.log 2>&1 & done; wait"
  for n in 13 14; do
    log "build $n: $(tail -1 $O/build-$n.log); zig-out $(ls tf$n/zig-out/native/bin/tensorfold-native 2>&1)"
    [ -x tf$n/zig-out/native/bin/tensorfold-native ] || exit 1
  done
  log "builds in $(( $(date +%s) - s )) s"; ship 14 || exit 1; ship 13 || exit 1
}
multi() {
  log "multi: start"; W=$W/out/14 EXTRA_ARGS="--mtp-drafts 2 --decode-share 0.5" $W/serve.sh start 129024 8 > $O/multi-start.txt 2>&1
  local rc=$?; log "multi: start rc=$rc; $(tr '\n' ' ' < $W/out/14/serve.mem) $(grep -h 'up after\|exited\|not up' $O/multi-start.txt)"
  if [ $rc = 0 ]; then
    timeout 7200 python3 $HOME/ling32-graphs/multi_probe.py http://127.0.0.1:8921 $O/multi.json --streams 1,2,4,8 > $O/multi.txt 2>&1 &
    local p=$!; wait $p; log "multi: probe rc=$?"; grep -E "^x|GATE" $O/multi.txt >> $O/run.log
  fi
  cp $W/out/14/serve-r0.log $O/multi-r0.log; $W/serve.sh stop > /dev/null; scp -q $P1:$W/out/14/serve-r1.log $O/multi-r1.log
  log "multi: stopped"; echo MULTI-DONE >> $O/run.log
}
mkwrap() {  # NAME PR
  local h; h=$(sha256sum out/$2/zig-out/native/bin/tensorfold-native | cut -d' ' -f1)
  printf '#!/bin/bash\n# TP=2 launcher of tensorfold-native sha256 %s (PR %s head)\nexec %s/tp2-wrap.sh %s/out/%s "" "$@"\n' \
    "$h" "$2" "$W" "$W" "$2" > bin/$1.sh
  chmod +x bin/$1.sh
}
receipt() {
  local d=$O/receipt; mkdir -p $d
  mkwrap w13 13; mkwrap w14 14; sha256sum bin/*.sh out/*/zig-out/native/bin/tensorfold-native > $O/binaries.sha256
  log "receipt 13 -> 14"
  python3 $W/tools/perf_receipt.py run --base-bin $W/bin/w13.sh --head-bin $W/bin/w14.sh --model $PACK --served-model ling \
    --serve-arg=--name --serve-arg=ling --serve-arg=--context --serve-arg=32768 --serve-arg=--max-tokens \
    --serve-arg=16384 --checkpoint-id $CK --chip gb10 --base-sha ${SHA[13]} --head-sha ${SHA[14]} \
    --claim "On two GB10s at TP=2, drafting in every stream of a shared round decodes at least as fast as #13 with identical tokens." \
    --draft --check-draft --out $d/perf-receipt.json > $d/run.log 2>&1
  log "receipt rc=$?"; tail -6 $d/run.log >> $O/run.log
  for x in "--expect-base ${SHA[13]}" "--expect-base ${SHA[13]} --allow-no-speedup"; do
    echo "== verify $x" >> $d/verify.txt
    python3 $W/tools/perf_receipt.py verify $d/perf-receipt.json $x >> $d/verify.txt 2>&1; echo "rc=$?" >> $d/verify.txt
  done
  grep -E "^==|^rc=" $d/verify.txt | paste - - >> $O/run.log
  flock -w 300 $L true; ssh -n $P1 "flock -w 300 ~/ling32/locks/gpu.lock true"; log "receipt: locks free"
}
log "p14 run: ${*:-builds multi receipt}; waiting for RC-DONE"
timeout 10800 tail -n +1 -F $HOME/up-tp2/rc/receipts.log | grep -m1 -q RC-DONE || { log "no RC-DONE"; exit 1; }
flock -n $L true && ssh -n $P1 "flock -n ~/ling32/locks/gpu.lock true" || { log "a GPU lock is held after RC-DONE"; exit 1; }
log "RC-DONE seen, both GPU locks free"
for step in ${@:-builds multi receipt}; do $step; done
