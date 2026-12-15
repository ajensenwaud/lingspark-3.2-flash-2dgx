#!/bin/bash
# PRs 13-17 served at TP=2 from up-ling-17 (24eab2f9d). The tree is built on gx10 into ~/up-tp2/t17/tf under gx10's GPU
# lock (the build line in docs/UPSTREAM.md), with libtfvideo.so in zig-out/native/lib and zig-out copied to gx11 with
# a hash check. Rank 0 gx10, rank 1 gx11, through serve-t17.sh (both GPU locks, 2 MTP drafts). Steps:
#   vision: 16-17: --vision, vision_served.py's red picture, invoice and clip; drafted == plain
#   long:   13: --rope-yarn 4 --context 1048576 (the split cache past 262,144): lcd.py deep at 128K, 256K and 512K
#           in one conversation, plain and drafted at each depth, the needle asked at 512K
#   multi:  14 and 15: --parallel 8 --decode-share 0.5 at --context 129024: multi_probe at 1/2/4/8 streams, then lc8.py
#           (8 streams filled to their window, fixed nonce). 8 x 131072 in bf16 needs 12.03 GiB on each rank and
#           gx11 has 12.00 GiB after the 5 GiB reserve, so the window is 2,048 tokens short of 128K
#   vfix:   17 with cuda_vision_offer.zig's video_time_first line from 5c01847cd5, which the cut left out (the clip read
#           310 prompt tokens against the processor's 318): built in ~/up-tp2/t17v as the build line, then vision
# Run from gx10: setsid nohup ~/up-tp2/t17/run.sh [vision|long|multi]... > ~/up-tp2/t17/out/run.nohup 2>&1 < /dev/null &
set -u
W=$HOME/up-tp2/t17; O=$W/out; P1=10.100.240.2; S=$W/serve-t17.sh; U=http://127.0.0.1:8921; C=$HOME/ling32-long/tf
mkdir -p $O
log() { echo "$(date +%T) $*" | tee -a $O/run.log; }
trap '$S stop > /dev/null 2>&1; log T17-DONE' EXIT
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
vision() {  # [TAG]
  local t=${1:-vision}
  up $t 32768 1 "--vision --mtp-drafts 2" || { down $t; return; }
  timeout 3600 python3 $HOME/up-tp2/t17/vision_served.py $U $HOME/ling32-vision/ref $O/$t.json > $O/$t.txt 2>&1 &
  local p=$!; wait $p; log "$t: rc=$?"; cat $O/$t.txt >> $O/run.log
  down $t
}
long() {
  up long 1048576 1 "--rope-yarn 4 --mtp-drafts 2" || { down long; return; }
  timeout 14400 python3 $W/lc.py deep $U $O/long.json --sizes 131072,262144,524288 --tokens 512 --root $C > $O/long.txt 2>&1 &
  local p=$!; wait $p; log "long: deep rc=$?"; grep -h "MEAN\|needle\|follow-up\|FAIL" $O/long.txt >> $O/run.log
  down long
}
multi() {
  up multi 129024 8 "--mtp-drafts 2 --decode-share 0.5" || { down multi; return; }
  timeout 7200 python3 $HOME/ling32-graphs/multi_probe.py $U $O/multi.json --streams 1,2,4,8 > $O/multi.txt 2>&1 &
  local p=$!; wait $p; log "multi: probe rc=$?"; grep -E "^x|GATE" $O/multi.txt >> $O/run.log
  timeout 14400 python3 $W/lc8.py $U $O/a8.json --mem $W/serve.memlog --tokens 512 --root $C --nonce up17fixed01 \
    --context 129024 \
    > $O/a8.txt 2>&1 &
  p=$!; wait $p; log "multi: lc8 rc=$?"; grep -E "TOTAL|reused|beside|LOW|==|AGENTS8" $O/a8.txt >> $O/run.log
  down multi
}
vfix() {
  local V=$HOME/up-tp2/t17v f=zig/src/native/cuda_vision_offer.zig rc
  rm -rf $V; mkdir -p $V; cp -a $W/tf $W/rank.secret $W/HEAD $V/
  sed -i '/out.video.?.part_type = T.video_part_type;/a\        if (comptime @hasDecl(T, "video_time_first")) out.video.?.time_first = vm[1];' $V/tf/$f
  [ "$(grep -c 'video.?.time_first = vm\[1\]' $V/tf/$f)" = 1 ] || { log "vfix: patch failed"; return; }
  (cd $V/tf && diff -u $W/tf/$f $f > $O/vfix.diff)
  flock $HOME/ling32/locks/gpu.lock docker run --rm --name up-t17v-build --user $(id -u):$(id -g) -e HOME=/tmp \
    -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v $V/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
    'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
    > $O/vfix-build.log 2>&1
  rc=$?; log "vfix: build rc=$rc"; [ $rc = 0 ] || return
  ssh -n $P1 "mkdir -p $V/tf && cp ~/up-tp2/rank.secret $V/ && chmod 600 $V/rank.secret"
  rsync -a --delete $V/tf/zig-out/ $P1:$V/tf/zig-out/
  (cd $V/tf && find zig-out -type f | sort | xargs sha256sum) > $O/vfix-zig-out.sha256
  ssh $P1 "cd $V/tf && sha256sum -c --quiet -" < $O/vfix-zig-out.sha256 || { log "vfix: gx11 hash check FAILED"; return; }
  log "vfix: gx11 hash check OK, $(wc -l < $O/vfix-zig-out.sha256) files; $(sha256sum $V/tf/zig-out/native/bin/tensorfold-native | cut -c1-16)"
  export W=$V; vision vfix; export W=$HOME/up-tp2/t17
}
sed 's/^MODEL = "Ling-3.2-flash"$/MODEL = "ling"/' $HOME/ling32-d3/lcd.py > $W/lc.py
grep -q '^MODEL = "ling"$' $W/lc.py || { log "lc.py copy failed"; exit 1; }
log "head $(cat $W/HEAD); $(sha256sum $W/tf/zig-out/native/bin/tensorfold-native | cut -c1-16)"
for step in ${@:-vision long multi}; do $step; done
