#!/bin/bash
# The final up-ling-17 head after recut-doc13.py, built and served at TP=2 with default settings (TF_LING_MLA_FAST
# unset). Run from gx10 after `git archive up-ling-17` was unpacked into ~/up-tp2/t17/src18 and its head written to
# src18.HEAD:
#   setsid nohup ~/up-tp2/t17/final18.sh > ~/up-tp2/t17/final18.log 2>&1 < /dev/null &
# Waits for R2-DONE (receipts2.sh holds the GPU locks), keeps the old zig-out as zig-out-<old head> on both nodes,
# builds in Docker under gx10's GPU lock as final17-gx10.sh did (libtfvideo.so stays in zig-out/native/lib), copies
# zig-out to gx11 with a sha256 check, then through serve-t17.sh (both GPU locks):
#   p14:    --parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5, multi_probe at 1/2/4/8 streams, plain and
#           drafted: concurrent == solo, drafted == plain
#   p15:    the same flags, lc8.py at 64K with the fixed nonce: 8/8 kept caches reused, decode beside a read, drafted ==
#           plain, lowest free memory
#   vision: 17: --vision --context 32768, vision_served.py's red picture, invoice and clip: prompt tokens against the
#           processor's, answers, drafted == plain
# Results in out3/ (run.log); ends FINAL18-DONE.
set -u
W=$HOME/up-tp2/t17; O=$W/out3; P1=10.100.240.2; S=$W/serve-t17.sh; U=http://127.0.0.1:8921; C=$HOME/ling32-long/tf
mkdir -p $O; cd $W
log() { echo "$(date +%T) $*" | tee -a $O/run.log; }
trap 'log FINAL18-DONE' EXIT
unset TF_LING_MLA_FAST
grep -m1 -q R2-DONE <(timeout 21600 tail -n +1 -F $HOME/up-tp2/rc/receipts2.log) || { log "no R2-DONE"; exit 1; }
log "R2-DONE seen"
OLD=$(cat HEAD)
[ -d tf/zig-out-$OLD ] || cp -a tf/zig-out tf/zig-out-$OLD
ssh -n $P1 "cd $W/tf && { [ -d zig-out-$OLD ] || cp -a zig-out zig-out-$OLD; }"
rsync -a --delete --exclude /.zig-cache --exclude /.zig-global --exclude '/zig-out*' src18/ tf/
log "sources $(cat src18.HEAD) in tf; old zig-out kept as zig-out-$OLD"
s=$(date +%s)
flock $HOME/ling32/locks/gpu.lock docker run --rm --name up-t18-build --user $(id -u):$(id -g) -e HOME=/tmp \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v $W/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
  'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
  > $O/build.log 2>&1
rc=$?; log "build rc=$rc in $(( $(date +%s) - s )) s"; [ $rc = 0 ] || exit 1
[ -f tf/zig-out/native/lib/libtfvideo.so ] || { log "libtfvideo.so missing"; exit 1; }
rsync -a --delete tf/zig-out/ $P1:$W/tf/zig-out/
(cd tf && find zig-out -type f | sort | xargs sha256sum) > $O/zig-out.sha256
ssh $P1 "cd $W/tf && sha256sum -c --quiet -" < $O/zig-out.sha256 || { log "gx11 hash check FAILED"; exit 1; }
log "gx11 hash check OK, $(wc -l < $O/zig-out.sha256) files; native $(sha256sum tf/zig-out/native/bin/tensorfold-native | cut -c1-16); libtfvideo $(sha256sum tf/zig-out/native/lib/libtfvideo.so | cut -c1-16)"
cp src18.HEAD HEAD
trap '$S stop > /dev/null 2>&1; log FINAL18-DONE' EXIT
up() {  # TAG CONTEXT PARALLEL FLAGS
  log "$1: start --context $2 --parallel $3 $4"
  EXTRA_ARGS="$4" $S start $2 $3 > $O/$1-start.txt 2>&1
  local rc=$?
  log "$1: start rc=$rc; $(tr '\n' ' ' < $W/serve.mem)$(grep -h 'up after\|exited\|not up' $O/$1-start.txt)"
  log "$1: TF_LING_MLA_FAST in rank envs: r0 $(docker inspect up-t17-r0 --format '{{.Config.Env}}' | grep -c TF_LING_MLA_FAST) r1 $(ssh -n $P1 "docker inspect up-t17-r1 --format '{{.Config.Env}}'" | grep -c TF_LING_MLA_FAST)"
  return $rc
}
down() {  # TAG
  cp $W/serve-r0.log $O/$1-r0.log; cp $W/serve.memlog $O/$1.memlog
  $S stop > /dev/null; scp -q $P1:$W/serve-r1.log $O/$1-r1.log
  log "$1: stopped; low MemAvailable $(awk 'NR==1{a=$2;b=$3} $2<a{a=$2} $3<b{b=$3} END{print "gx10 " a " gx11 " b " MiB"}' $O/$1.memlog)"
}
p14() {
  up p14 65536 8 "--mtp-drafts 2 --decode-share 0.5" || { down p14; return; }
  timeout 7200 python3 $HOME/ling32-graphs/multi_probe.py $U $O/multi.json --streams 1,2,4,8 > $O/multi.txt 2>&1
  log "p14: probe rc=$?"; grep -E "^x|GATE" $O/multi.txt | sed 's/; spec.*//' >> $O/run.log
  down p14
}
p15() {
  up p15 65536 8 "--mtp-drafts 2 --decode-share 0.5" || { down p15; return; }
  timeout 14400 python3 $W/lc8.py $U $O/a64.json --mem $W/serve.memlog --tokens 512 --root $C --nonce up17fixed64 \
    --context 65536 > $O/a64.txt 2>&1
  log "p15: lc8 rc=$?"; grep -E "TOTAL|reused|beside|LOW|==|AGENTS8" $O/a64.txt >> $O/run.log
  down p15
}
vision() {
  up vision 32768 1 "--vision --mtp-drafts 2" || { down vision; return; }
  timeout 3600 python3 $W/vision_served.py $U $HOME/ling32-vision/ref $O/vision.json > $O/vision.txt 2>&1
  log "vision: rc=$?"; cat $O/vision.txt >> $O/run.log
  down vision
}
log "head $(cat HEAD); serving p14 p15 vision"
for step in ${@:-p14 p15 vision}; do $step; done
