#!/bin/bash
# receipts2-gx10.sh: PR 12's default against PR 11, PR 12's perf receipt and TF_LING_MLA_FAST opt-in, and PR 13's 1M
# neutral needle, TP=2 on gx10 (rank 0) + gx11 (rank 1). Reuses receipts-gx10.sh's tree in W=~/up-tp2/rc (src/11 and
# out/11 for PR 11, tools/ = origin/main's tools, lc.py, tp2-wrap.sh, res/p32k.json) and ~/up-tp2/n13/lcu.py
# (lc_neutral.py's copy of lcd.py, served name "ling"). src/12f and src/13 are git archives of the new heads. Run:
#   setsid nohup ~/up-tp2/rc/receipts2.sh > ~/up-tp2/rc/receipts2.log 2>&1 < /dev/null &
# 1. Builds 12f (34622d73a0) and 13 (b70cb49a37) in Docker under gx10's GPU lock, zig-out to both nodes, sha256.
#    Only the native step: `install` stops on contract_ling_kvb.zig, whose `const half` shadows its `fn half`.
# 2. perf_receipt.py base 11, head 12f with TF_LING_MLA_FAST unset.
# 3. Arms at --context 262144: 11, 12f unset, 12f =0, 12f =1, 12f unset: bench_concurrent --alone --serial and
#    lc.py short (default check, opt-in short decode), lc.py deep at 128K with its needle, bench_cache cold 32K.
# 4. PR 13 at --rope-yarn 4 --context 1048576 (serve-t17.sh): lcu.py deep at 128K, 256K and 512K, neutral needle.
# 5. perf_receipt.py base 12f unset, head 12f with TF_LING_MLA_FAST=1 (the opt-in's speed against the exact default).
# Phases leave res2/.<name> markers; ends R2-DONE.
set -u
W=$HOME/up-tp2/rc; R=$W/res2; P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock
PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
CK=ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0
declare -A SHA=([11]=2d6f60bd861eb968d6c168e3f0790792ca8e592d [12f]=34622d73a099a9e38d50b0d0237edde3eacceeaf
  [13]=b70cb49a376e4324694970322c3e9892e81a1f1e)
S13=$HOME/up-tp2/t17/serve-t17.sh
log() { echo "$(date +%T) $*"; }
trap 'docker rm -f rc-build > /dev/null 2>&1; W=$W/out/13 $S13 stop > /dev/null 2>&1; log R2-DONE' EXIT
cd $W; mkdir -p $R/opt $R/receipts $R/n13

build() {  # PR
  local n=$1 s; s=$(date +%s)
  rsync -a --delete --exclude /.zig-cache --exclude /.zig-global --exclude '/zig-out*' src/$n/ tf/
  rm -rf tf/zig-out
  flock $L docker run --rm --name rc-build --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global \
    --cpus=16 --memory=48g -v $W/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
    'NVCC=$(which nvcc); zig build native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
    > $R/build-$n.log 2>&1
  local rc=$?; log "build $n rc=$rc in $(( $(date +%s) - s )) s"; [ $rc = 0 ] || return 1
  rm -rf out/$n; mkdir -p out/$n; cp -a tf/zig-out out/$n/; cp $HOME/up-tp2/t17/rank.secret out/$n/
  ln -s . out/$n/tf  # serve-t17.sh runs /w/tf/zig-out
  ssh -n $P1 "mkdir -p $W/out/$n"; rsync -a --delete out/$n/ $P1:$W/out/$n/
  (cd out/$n && find zig-out -type f | sort | xargs sha256sum) > $R/zig-out-$n.sha256
  ssh $P1 "cd $W/out/$n && sha256sum -c --quiet -" < $R/zig-out-$n.sha256 || { log "gx11 hash check $n FAILED"; return 1; }
  log "gx11 hash check $n OK, $(wc -l < $R/zig-out-$n.sha256) files; native $(sha256sum out/$n/zig-out/native/bin/tensorfold-native | cut -c1-16)"
  touch $R/.build$n
}
for n in 12f 13; do [ -f $R/.build$n ] || build $n || exit 1; done
ssh $P1 "cd $W/out/11 && sha256sum -c --quiet -" < res/zig-out-11.sha256 && log "gx11 out/11 still matches res/zig-out-11.sha256" \
  || { log "gx11 out/11 hash check FAILED"; exit 1; }

mkwrap() {  # NAME PR XENV LABEL
  local h; h=$(sha256sum out/$2/zig-out/native/bin/tensorfold-native | cut -d' ' -f1)
  printf '#!/bin/bash\n# TP=2 launcher of tensorfold-native sha256 %s (%s)\nexec %s/tp2-wrap.sh %s/out/%s "%s" "$@"\n' \
    "$h" "$4" "$W" "$W" "$2" "$3" > bin/$1.sh
  chmod +x bin/$1.sh
}
mkwrap w11 11 "" "PR 11 head"; mkwrap w12f 12f "" "PR 12 head 34622d73a0, TF_LING_MLA_FAST unset"
mkwrap w12f0 12f "-e TF_LING_MLA_FAST=0" "PR 12 head 34622d73a0, TF_LING_MLA_FAST=0"
mkwrap w12f1 12f "-e TF_LING_MLA_FAST=1" "PR 12 head 34622d73a0, TF_LING_MLA_FAST=1"
sha256sum bin/w11.sh bin/w12f*.sh out/{11,12f,13}/zig-out/native/bin/tensorfold-native > $R/binaries.sha256

receipt() {  # SLUG BASE_WRAP HEAD_WRAP BASE_PR HEAD_PR CLAIM
  local d=$R/receipts/$1 T=tools rc
  [ -f $d/.ok ] && return 0; mkdir -p $d
  for try in 1 2; do
    log "receipt $1 with $T"
    python3 $W/$T/perf_receipt.py run --base-bin $W/bin/$2.sh --head-bin $W/bin/$3.sh --model $PACK --served-model ling \
      --serve-arg=--name --serve-arg=ling --serve-arg=--context --serve-arg=32768 --serve-arg=--max-tokens \
      --serve-arg=16384 --checkpoint-id $CK --chip gb10 --base-sha ${SHA[$4]} --head-sha ${SHA[$5]} --claim "$6" \
      --draft --check-draft --out $d/perf-receipt.json > $d/run.log 2>&1
    rc=$?; log "receipt $1 rc=$rc"; tail -6 $d/run.log
    [ $rc = 0 ] && { echo $T > $d/tool; touch $d/.ok; return 0; }
    grep -q "did not become healthy within 300s" $d/run.log || return 1
    [ -d tools900 ] || { cp -a tools tools900; sed -i 's/time.monotonic() + 300$/time.monotonic() + 900/' tools900/perf_receipt.py; }
    mv $d/run.log $d/run-300s.log; T=tools900
  done
  return 1
}
receipt ling-pr12-default w11 w12f 11 12f \
  "On two GB10s at TP=2, PR 12 with TF_LING_MLA_FAST unset gives #11's tokens; its faster kernels are opt-in."

U=http://127.0.0.1:8931; SPID=
srv() {  # WRAP
  log "serve $1"; $W/bin/$1.sh serve x --host 127.0.0.1 --port 8931 --name ling --context 262144 > /dev/null 2>&1 &
  SPID=$!
  for i in $(seq 1 90); do
    curl -sf $U/v1/models > /dev/null && { log "up after $((i * 10)) s; free gx10 $(free -g | awk '/Mem/ {print $7}') GiB"; return 0; }
    kill -0 $SPID 2> /dev/null || { log "serve $1 exited"; return 1; }; sleep 10
  done; log "serve $1 not up"; return 1
}
unsrv() {
  kill -TERM $SPID 2> /dev/null; wait $SPID
  flock -w 300 $L true; ssh -n $P1 "flock -w 300 ~/ling32/locks/gpu.lock true"; log "stopped"
}
common() {
  python3 tools/bench_concurrent.py $U ling --tokens 256 --reps 1 --temperatures 0 --levels 1 --alone --serial \
    --label $1 --output $R/opt/bc-$1.json > $R/opt/bc-$1.log 2>&1; log "bench_concurrent $1 rc=$?"
  python3 lc.py short $U $R/opt/short-$1.json --only chat,code,agent,report,math,zh,sql,story --tokens 256 \
    > $R/opt/short-$1.log 2>&1; log "short $1 rc=$?"
}
cold() {
  python3 tools/bench_cache.py $U ling --prompt-file res/p32k.json --expected-prompt-tokens 32768 --require-cold \
    --tokens 32 --repeats 1 --streams 1 --output $R/opt/cold-$1.json > $R/opt/cold-$1.log 2>&1
  log "cold $1 rc=$? first ttft_s $(python3 -c "import json; print(json.load(open('$R/opt/cold-$1.json'))['rows'][0]['ttft_s'])" 2>&1)"
}
deep() {
  timeout 3600 python3 lc.py deep $U $R/opt/deep-$1.json --sizes 131072 --tokens 256 > $R/opt/deep-$1.log 2>&1
  log "deep $1 rc=$?: $(grep MEAN $R/opt/deep-$1.log)"
}
if [ ! -f $R/.opt ]; then
  srv w11 && { cold a; common a; }; unsrv
  srv w12f && { cold b; common b; deep b; }; unsrv
  srv w12f0 && { common z; }; unsrv
  srv w12f1 && { cold f; common f; deep f; }; unsrv
  srv w12f && { cold b2; common b2; }; unsrv
  touch $R/.opt
fi

if [ ! -f $R/.n13 ]; then
  O=$R/n13
  log "13: serve-t17.sh start 1048576 1 --rope-yarn 4 --mtp-drafts 2 from out/13"
  if W=$W/out/13 EXTRA_ARGS="--rope-yarn 4 --mtp-drafts 2" $S13 start 1048576 1 > $O/start.txt 2>&1; then
    cat $O/start.txt
    timeout 14400 python3 $HOME/up-tp2/n13/lcu.py deep http://127.0.0.1:8921 $O/long.json --sizes 131072,262144,524288 \
      --tokens 512 --root $HOME/ling32-long/tf > $O/long.txt 2>&1
    log "13: deep rc=$?"; grep -h "MEAN\|needle\|follow-up\|FAIL" $O/long.txt
    cp $W/out/13/serve-r0.log $O/r0.log; cp $W/out/13/serve.memlog $O/memlog 2> /dev/null
    awk 'NR == 1 || $2 < a {a = $2} NR == 1 || $3 < b {b = $3} END {print "lowest free MiB: gx10", a, "gx11", b}' \
      $O/memlog | tee $O/mem.txt
    touch $R/.n13
  else
    log "13: start failed"; tail -5 $O/start.txt
  fi
  W=$W/out/13 $S13 stop > /dev/null 2>&1
  flock -w 300 $L true; ssh -n $P1 "flock -w 300 ~/ling32/locks/gpu.lock true"; log "13: stopped"
fi

receipt ling-pr12-fast w12f w12f1 12f 12f \
  "On two GB10s at TP=2, TF_LING_MLA_FAST=1 against PR 12's default; its attention sums run in another order."
log "all phases done"
