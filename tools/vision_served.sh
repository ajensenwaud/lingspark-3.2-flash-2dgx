#!/bin/bash
# vision_served.sh (gx10): Ling-3.2-flash with --vision at TP=2 on the release settings (S11/G6). Builds
# ~/ling32-vision/tf, copies it to gx11, serves it through ling32-exact/serve4.sh (which takes both GPU locks), runs
# tools/vision_served.py (red picture, invoice total, clip, drafted == plain) and the short text battery, then the
# same battery on the release build (~/ling32-prefill) and compares replies. The clip is ~/ling32-vision/ref/clip.mp4
# and the video library ~/ling32-vision/lib/libtfvideo.so (both made on nv01 in Docker); the build copies the library
# into zig-out. Results ~/ling32-vision/out/served.txt, VISION-DONE last.
set -u
V=$HOME/ling32-vision; O=$V/out; P1=10.100.240.2; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
U=http://127.0.0.1:8921; S=$O/served.txt; BAT="chat,code,agent,report"
mkdir -p $O; : > $S
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) VISION-DONE" >> $S' EXIT
ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"

log "build"
docker run --rm --name ling32-vsbuild --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global \
  --cpus=16 --memory=48g -v $V/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
  'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
  > $O/build.log 2>&1 &
B=$!; wait $B; rc=$?; log "build rc=$rc"; [ $rc -eq 0 ] || exit 1
mkdir -p $V/tf/zig-out/native/lib
cp $V/lib/libtfvideo.so $V/tf/zig-out/native/lib/ || log "no video library: the clip will be skipped"
ssh -n $P1 "mkdir -p ling32-vision/tf"
rsync -a --delete $V/tf/zig-out/ $P1:ling32-vision/tf/zig-out/ || { log "copy to gx11 failed"; exit 1; }
cp ~/ling32-exact/rank.secret $V/rank.secret; ssh -n $P1 "cp ~/ling32-exact/rank.secret ~/ling32-vision/rank.secret"
[ -f $V/ref/red.png ] || rsync -a $P1:ling32-vision/ref/ $V/ref/
[ -f $V/ref/clip.mp4 ] || log "no ref/clip.mp4: the clip will be skipped"
ls $PK/preprocessor_config.json $PK/vision/model.safetensors >> $S 2>&1 || { log "pack lacks the tower"; exit 1; }

log "1 vision build with --vision ($ENV)"
W=$V EXTRA_ENV="$ENV" EXTRA_ARGS="--prompt-cache-gib 8 --vision" PACK=$PK $HOME/ling32-exact/serve4.sh start 262144 2 \
  > $O/serve-vision.txt 2>&1 || log "serve failed: $(tail -3 $O/serve-vision.txt)"
if curl -sf $U/v1/models > $O/models.json; then
  grep -q video $O/models.json || log "the server lists no video input (no video library in the image)"
  python3 $V/vision_served.py $U $V/ref $O/vision.json > $O/vision.txt 2>&1 &
  P=$!; wait $P; log "vision rc=$?"; cat $O/vision.txt >> $S
  python3 $HOME/ling32-exact/mtp_probe.py $U $O/bat-vision.json --prompts $BAT > $O/bat-vision.txt 2>&1 &
  P=$!; wait $P; log "battery (vision build) rc=$?"
fi
cp $V/serve-r0.log $O/serve-vision-r0.log; ssh -n $P1 cat ling32-vision/serve-r1.log > $O/serve-vision-r1.log
$HOME/ling32-exact/serve4.sh stop; sleep 5

log "2 release build (ling32-prefill), same battery"
W=$HOME/ling32-prefill EXTRA_ENV="$ENV" EXTRA_ARGS="--prompt-cache-gib 8" PACK=$PK \
  $HOME/ling32-exact/serve4.sh start 262144 2 > $O/serve-release.txt 2>&1 || log "serve failed"
if curl -sf $U/v1/models > /dev/null; then
  python3 $HOME/ling32-exact/mtp_probe.py $U $O/bat-release.json --prompts $BAT > $O/bat-release.txt 2>&1 &
  P=$!; wait $P; log "battery (release) rc=$?"
fi
$HOME/ling32-exact/serve4.sh stop
python3 - $O/bat-vision.json $O/bat-release.json >> $S 2>&1 <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
key = lambda r: (r["prompt"], r["arm"], r["streams"])
sb = {key(r): r["sha"] for r in b}
same = [sb.get(key(r)) == r["sha"] for r in a]
print(f"text battery: {sum(same)} of {len(same)} replies equal to the release build's",
      "PASS" if same and all(same) else "FAIL")
EOF
