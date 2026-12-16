#!/bin/bash
# build-p14fix.sh TAG: unpack ~/up-tp2/p14fix/TAG.tar (git archive of the head, prefix tf/) over ~/up-tp2/p14fix/tf,
# build in Docker under gx10's GPU lock (as final18-gx10.sh), copy zig-out to gx11 with a sha256 check, keep it as
# z-TAG on both nodes, then serve and profile it through prof-p14fix.sh (STREAMS, default 1,2,4,8; NOPROF=1 skips).
# Ends TAG-BUILT-DONE in out/TAG/build-run.log.
set -u
W=$HOME/up-tp2/p14fix; T=$1; O=$W/out/$T; P1=10.100.240.2; mkdir -p $O; cd $W
log() { echo "$(date +%T) $*" | tee -a $O/build-run.log; }
trap 'log $T-BUILT-DONE' EXIT
[ -d tf ] || cp -a $HOME/up-tp2/t17/tf tf
rm -rf src && mkdir src && tar -xf $T.tar -C src
rsync -a --delete --exclude /.zig-cache --exclude /.zig-global --exclude '/zig-out*' src/tf/ tf/
s=$(date +%s)
flock $HOME/ling32/locks/gpu.lock docker run --rm --name p14fix-build --user $(id -u):$(id -g) -e HOME=/tmp \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v $W/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
  'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
  > $O/build.log 2>&1
rc=$?; log "build rc=$rc in $(( $(date +%s) - s )) s"; [ $rc = 0 ] || exit 1
[ -f tf/zig-out/native/lib/libtfvideo.so ] || { log "libtfvideo.so missing"; exit 1; }
rm -rf z-$T && cp -a tf/zig-out z-$T
ssh -n $P1 "mkdir -p $W/z-$T"; rsync -a --delete z-$T/ $P1:$W/z-$T/
(cd z-$T && find . -type f | sort | xargs sha256sum) > $O/zig-out.sha256
ssh $P1 "cd $W/z-$T && sha256sum -c --quiet -" < $O/zig-out.sha256 || { log "gx11 hash check FAILED"; exit 1; }
log "gx11 hash check OK, $(wc -l < $O/zig-out.sha256) files; native $(sha256sum z-$T/native/bin/tensorfold-native | cut -c1-16)"
[ -n "${NOPROF:-}" ] || ./prof-p14fix.sh $T z-$T ${STREAMS:-1,2,4,8}
