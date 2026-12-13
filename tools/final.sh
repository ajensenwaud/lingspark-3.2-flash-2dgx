#!/bin/bash
# final.sh (gx10): the overall figure. Build ling32-final on nv01, copy it to gx10 and gx11, wait for the quality run,
# then the short battery and 128K/256K (three new requests a depth) on Ling-3.2-flash-TFQ6-xt with every exact lever
# on: wider-chunk attention and dexact experts (defaults), MTP window 8192, experts grouped across a window.
# KV=1 adds the 8-bit latent cache. Results ~/ling32-final/out/final.txt, FINAL-DONE last.
set -u
F=$HOME/ling32-final; O=$F/out; NV=10.100.242.2; P1=10.100.240.2; XT=$HOME/models/Ling-3.2-flash-TFQ6-xt
mkdir -p $O; S=$O/final.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) FINAL-DONE" >> $S' EXIT
ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group"
[ "${KV:-0}" = 1 ] && ENV="$ENV -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"

log "build on nv01"
ssh -n $NV "cd ~/ling32-final/tf && docker run --rm --name ling32build-final --user \$(id -u):\$(id -g) -e HOME=/tmp \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=64g -v \$HOME/ling32-final/tf:/work -w /work \
  qwen4spark-zig:0.17.0 bash -c 'NVCC=\$(which nvcc); zig build install native test-ling test-ling-host \
  test-environment-host -j16 -Dnvcc=\$NVCC -Dtp-nvcc=\$NVCC -Dsm=121 --prefix /work/zig-out --summary failures'" \
  > $O/build.log 2>&1; rc=$?; log "build and host tests rc=$rc"; [ $rc = 0 ] || exit 1
mkdir -p $F/tf; rsync -a --delete $NV:ling32-final/tf/zig-out/ $F/tf/zig-out/ && cp $HOME/ling32-attn2/rank.secret $F/ \
  && ssh -n $P1 "mkdir -p ~/ling32-final/tf" && rsync -a --delete $F/tf/zig-out/ $P1:ling32-final/tf/zig-out/ \
  && rsync -a $F/rank.secret $P1:ling32-final/ || { log "copy failed"; exit 1; }
sed 's|^W=\$HOME/ling32-attn2$|W=$HOME/ling32-final|' $HOME/ling32-attn2/ldeep.sh > $F/ldeep.sh
cp $HOME/ling32-attn2/lc.py $F/

log "waiting for the quality run"
while [ "$(grep -c ALL-DONE $HOME/ling32-attn2/out/all.txt)" -lt 2 ]; do sleep 120; done

log "1 short battery ($ENV)"
(cd $HOME/ling32-exact && W=$F PACK=$XT XENV="$ENV" ./bat.sh vfinal > $O/bat.log 2>&1); log "battery rc=$?"
log "2 128K and 256K"
(cd $F && PACK=$XT EXTRA_ENV="$ENV" bash ldeep.sh start final 262144 1) || log "serve failed"
if curl -sf http://127.0.0.1:8897/v1/models > /dev/null; then
  python3 $F/lc.py deep http://127.0.0.1:8897 $O/deep.json --sizes 131072,258048 --tokens 512 \
    --root $HOME/ling32-long/tf > $O/deep.txt 2>&1 &
  P=$!; wait $P; log "deep rc=$?"
fi
(cd $F && bash ldeep.sh stop final)
grep -E "MEAN|plain decode|drafted ttft|needle|follow-up" $O/deep.txt | cut -c1-200 >> $S
