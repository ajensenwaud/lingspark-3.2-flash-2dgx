#!/bin/bash
# The final up-ling-17 head (after recut-comments.py) served at TP=2 for PR 15's 8 x 64K receipt. Run from gx10 after
# `git archive up-ling-17` was unpacked into ~/up-tp2/t17/src17 and its head written to src17.HEAD:
#   setsid nohup ~/up-tp2/t17/final17.sh > ~/up-tp2/t17/final17.log 2>&1 < /dev/null &
# Steps: the old zig-out is kept as zig-out-24eab2f9d on both nodes; the sources replace t17/tf's (build caches and
# zig-out stay, so libtfvideo.so stays in zig-out/native/lib); the build runs in Docker under gx10's GPU lock as the
# vfix build did; zig-out goes to gx11 with a sha256 check; then rerun.sh multi64 (rerun13-15-gx10.sh). Ends FINAL17-DONE.
set -u
W=$HOME/up-tp2/t17; P1=10.100.240.2
log() { echo "$(date +%T) $*"; }
trap 'log FINAL17-DONE' EXIT
cd $W
[ -d tf/zig-out-24eab2f9d ] || cp -a tf/zig-out tf/zig-out-24eab2f9d
ssh -n $P1 "cd $W/tf && { [ -d zig-out-24eab2f9d ] || cp -a zig-out zig-out-24eab2f9d; }"
rsync -a --delete --exclude /.zig-cache --exclude /.zig-global --exclude '/zig-out*' src17/ tf/
log "sources $(cat src17.HEAD) in tf"
s=$(date +%s)
flock $HOME/ling32/locks/gpu.lock docker run --rm --name up-t17f-build --user $(id -u):$(id -g) -e HOME=/tmp \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v $W/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
  'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
  > $W/build-final.log 2>&1
rc=$?; log "build rc=$rc in $(( $(date +%s) - s )) s"; [ $rc = 0 ] || exit 1
[ -f tf/zig-out/native/lib/libtfvideo.so ] || { log "libtfvideo.so missing"; exit 1; }
rsync -a --delete tf/zig-out/ $P1:$W/tf/zig-out/
(cd tf && find zig-out -type f | sort | xargs sha256sum) > $W/final-zig-out.sha256
ssh $P1 "cd $W/tf && sha256sum -c --quiet -" < $W/final-zig-out.sha256 || { log "gx11 hash check FAILED"; exit 1; }
log "gx11 hash check OK, $(wc -l < $W/final-zig-out.sha256) files; $(sha256sum tf/zig-out/native/bin/tensorfold-native | cut -c1-16)"
cp HEAD HEAD.24eab2f9d 2>/dev/null; cp src17.HEAD HEAD
$W/rerun.sh multi64 > $W/out2/run-final.nohup 2>&1 < /dev/null
log "rerun rc=$?"
