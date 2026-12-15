#!/bin/bash
# receipts-gx10.sh: CONTRIBUTING receipts for Ling PRs 10, 11 and 12 and PR 12's TF_LING_MLA_K16W opt-in, TP=2 on
# gx10 + gx11. Run on gx10 from W=~/up-tp2/rc after src/<pr>/ (git archive of each head), tools/ (origin/main's tools),
# lc.py, tp2-wrap.sh and mkp32k.py are in place:
#   setsid nohup ~/up-tp2/rc/receipts.sh > ~/up-tp2/rc/receipts.log 2>&1 < /dev/null &
# 1. Builds 9, 10, 11, 12 in Docker under gx10's GPU lock (t17's caches), zig-out to out/<pr>/ on both nodes, sha256.
# 2. tools/perf_receipt.py run with tp2-wrap.sh as --base-bin/--head-bin (one wrapper per arm). If the tool's 300 s
#    health wait is too short for a TP=2 load, reruns once with that one number raised to 900 (tools900/).
# 3. Opt-in on PR 12: arms 11, 12, 12k (K16W=1), 12 at --context 262144: bench_concurrent --alone --serial,
#    lc.py short and deep (128K), bench_cache --require-cold on a 32K prompt, tools/quality_receipt pin/collect/fill.
# Phases leave res/.<name> markers; ends RC-DONE.
set -u
W=$HOME/up-tp2/rc; P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock
PACK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
CK=ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0
declare -A SHA=([9]=6593fe8febeb6b1c8503402b046c80ac0e5a7b08 [10]=66f3747a935609933a6f8ea87fcd47dd1f64a208
  [11]=2d6f60bd861eb968d6c168e3f0790792ca8e592d [12]=37b8b4146fec80339229847a9728c1c709526b33)
log() { echo "$(date +%T) $*"; }
trap 'docker rm -f rc-build > /dev/null 2>&1; log RC-DONE' EXIT
cd $W; mkdir -p res/opt res/q res/receipts bin

build() {  # PR
  local n=$1 s; s=$(date +%s)
  rsync -a --delete --exclude /.zig-cache --exclude /.zig-global --exclude '/zig-out*' src/$n/ tf/
  rm -rf tf/zig-out
  flock $L docker run --rm --name rc-build --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global \
    --cpus=16 --memory=48g -v $W/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
    'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
    > res/build-$n.log 2>&1
  local rc=$?; log "build $n rc=$rc in $(( $(date +%s) - s )) s"; [ $rc = 0 ] || return 1
  rm -rf out/$n; mkdir -p out/$n; cp -a tf/zig-out out/$n/; cp $HOME/up-tp2/t17/rank.secret out/$n/
  ssh -n $P1 "mkdir -p $W/out/$n"; rsync -a --delete out/$n/ $P1:$W/out/$n/
  (cd out/$n && find zig-out -type f | sort | xargs sha256sum) > res/zig-out-$n.sha256
  ssh $P1 "cd $W/out/$n && sha256sum -c --quiet -" < res/zig-out-$n.sha256 || { log "gx11 hash check $n FAILED"; return 1; }
  log "gx11 hash check $n OK, $(wc -l < res/zig-out-$n.sha256) files; native $(sha256sum out/$n/zig-out/native/bin/tensorfold-native | cut -c1-16)"
  touch res/.build$n
}
for n in 9 10 11 12; do [ -f res/.build$n ] || build $n || exit 1; done

mkwrap() {  # NAME PR XENV LABEL
  local h; h=$(sha256sum out/$2/zig-out/native/bin/tensorfold-native | cut -d' ' -f1)
  printf '#!/bin/bash\n# TP=2 launcher of tensorfold-native sha256 %s (%s)\nexec %s/tp2-wrap.sh %s/out/%s "%s" "$@"\n' \
    "$h" "$4" "$W" "$W" "$2" "$3" > bin/$1.sh
  chmod +x bin/$1.sh
}
mkwrap w9 9 "" "PR 9 head"; mkwrap w10 10 "" "PR 10 head"; mkwrap w11 11 "" "PR 11 head"
mkwrap w12 12 "" "PR 12 head, TF_LING_MLA_K16W unset"; mkwrap w12k 12 "-e TF_LING_MLA_K16W=1" "PR 12 head, TF_LING_MLA_K16W=1"
sha256sum bin/*.sh out/*/zig-out/native/bin/tensorfold-native > res/binaries.sha256

receipt() {  # SLUG BASE_WRAP HEAD_WRAP BASE_PR HEAD_PR CLAIM
  local d=res/receipts/$1 T=tools rc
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
receipt ling-pr10-verify-window w9 w10 9 10 \
  "On two GB10s at TP=2, drafted decode reads each TFQ6 matrix once a window and runs faster than #9 with identical tokens."
receipt ling-pr11-mtp-drafter w10 w11 10 11 \
  "On two GB10s at TP=2, drafting with the MTP layer decodes faster than #10's context drafts with identical tokens."
receipt ling-pr12-k16w w11 w12k 11 12 \
  "On two GB10s at TP=2, TF_LING_MLA_K16W=1 decodes faster than #11; its attention sums run in another order."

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
    --label $1 --output res/opt/bc-$1.json > res/opt/bc-$1.log 2>&1; log "bench_concurrent $1 rc=$?"
  python3 lc.py short $U res/opt/short-$1.json --only chat,code,agent,report,math,zh,sql,story --tokens 256 \
    > res/opt/short-$1.log 2>&1; log "short $1 rc=$?"
}
cold() {
  python3 tools/bench_cache.py $U ling --prompt-file res/p32k.json --expected-prompt-tokens 32768 --require-cold \
    --tokens 32 --repeats 1 --streams 1 --output res/opt/cold-$1.json > res/opt/cold-$1.log 2>&1
  log "cold $1 rc=$? first ttft_s $(python3 -c "import json; print(json.load(open('res/opt/cold-$1.json'))['rows'][0]['ttft_s'])" 2>&1)"
}
deep() {
  timeout 3600 python3 lc.py deep $U res/opt/deep-$1.json --sizes 131072 --tokens 256 > res/opt/deep-$1.log 2>&1
  log "deep $1 rc=$?: $(grep MEAN res/opt/deep-$1.log)"
}
H12=$(sha256sum out/12/zig-out/native/bin/tensorfold-native | cut -d' ' -f1)
QA="--head ${SHA[12]} --device gb10x2-tp2 --checkpoint $CK"
qr() {  # STEP ARGS...
  local s=$1; shift
  timeout 7200 python3 tools/quality_receipt "$@" > res/q/$s.log 2>&1; log "quality $s rc=$?: $(tail -1 res/q/$s.log)"
}
REF="--ref-url $U --ref-binary-sha256 $H12 --ref-switch default --ref-body {\"draft\":false}"
OPT="--opt-url $U --opt-binary-sha256 $H12 --opt-switch TF_LING_MLA_K16W=1 --opt-body {\"draft\":false}"
if [ ! -f res/.opt ]; then
  srv w11 && { python3 mkp32k.py $U src/12 res/p32k.json 32768 > res/opt/mkp.log 2>&1; log "$(cat res/opt/mkp.log)"
    cold a1; common a1; }; unsrv
  srv w12 && { cold b1; common b1; deep b1
    qr pin pin --url $U --out res/q/pack.json
    qr ref collect --arm ref --pack res/q/pack.json $REF $QA --out res/q/reference.json; }; unsrv
  srv w12k && { common c1; deep c1
    qr opt collect --arm opt --pack res/q/pack.json --reference res/q/reference.json $OPT $QA --out res/q/optin.json; }; unsrv
  srv w12 && { cold b2; common b2; deep b2
    qr fill fill --arm ref --pack res/q/pack.json --in res/q/reference.json --against res/q/optin.json $REF $QA \
      --out res/q/reference.json; }; unsrv
  qr compare compare --pack res/q/pack.json res/q/reference.json res/q/optin.json --out res/q/receipt
  touch res/.opt
fi
log "all phases done"
