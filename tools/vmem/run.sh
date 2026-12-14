#!/bin/bash
# run.sh (gx10, ~/ling32-vmem): the G6 picture and video samples on TensorFold ling32-vmem, whose rank 0 counts the
# vision tower's driver memory and the largest request's pixels (results/s13-vision-memory.md). 1M window, --vision,
# the recipe's settings. Waits until both GPU locks are free, builds ~/ling32-vmem/tf here holding gx10's GPU lock (so
# no serve starts meanwhile), copies it to gx11, serves through serve4.sh (both GPU locks, the 4 GiB guard), sends the
# 100 pages and 100 clips with g6.py, records both nodes' lowest MemAvailable, scores, stops. VMEM-DONE is the last
# line of out/summary.txt.
#   setsid nohup ~/ling32-vmem/run.sh > ~/ling32-vmem/run.out 2>&1 < /dev/null &
set -u
V=$HOME/ling32-vmem; O=$V/out; S=$O/summary.txt; G=$HOME/ling32-g6; P1=10.100.240.2
PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft; U=http://127.0.0.1:8921; L=$HOME/ling32/locks/gpu.lock
mkdir -p $O; : > $S
log() { echo "$(date '+%F %T') $*" | tee -a $S; }
sampler=""
finish() {
  [ -n "$sampler" ] && kill $sampler 2> /dev/null
  [ -x $V/serve4.sh ] && $V/serve4.sh stop >> $O/serve.txt 2>&1
  [ -f $O/low.txt ] && log "lowest MemAvailable while serving: $(cat $O/low.txt) (guard trips under 4096 MiB)"
  [ -f $V/guard.log ] && log "guard: $(cat $V/guard.log)"
  echo "$(date '+%F %T') VMEM-DONE" >> $S
}
trap finish EXIT

# the serve: serve4.sh with the recipe's name, reply budget and 6 GiB reserve, YaRN left to its default
sed -e 's/--name ling /--name Ling-3.2-flash /' -e 's/--max-tokens 2048/--max-tokens 32768/' \
  -e 's/-e TENSORFOLD_MEMORY_RESERVE_GIB=5 -e TF_LING_YARN=off/-e TENSORFOLD_MEMORY_RESERVE_GIB=6/' \
  $HOME/ling32-exact/serve4.sh > $V/serve4.sh; chmod +x $V/serve4.sh
for want in '--name Ling-3.2-flash ' '--max-tokens 32768' 'RESERVE_GIB=6 ${EXTRA_ENV'; do
  grep -qF -- "$want" $V/serve4.sh || { log "serve4.sh copy lacks '$want'"; exit 1; }
done
ENV="-e TF_LING_MTP_DRAFTS=2 -e TF_LING_GRAPHS=1 -e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on"
ENV="$ENV -e TF_LING_KV_SPLIT=off -e TF_LING_MULTI=draft -e TF_LING_MULTI_GRAPHS=on -e TF_LING_MTP_DRAFTS_BUSY=4"
ENV="$ENV -e TF_LING_PAIR_ROWS=on -e TF_LING_KEEP_ROWS=slot"

log "waiting for both GPU locks before the build"
source $HOME/ling32-exact/both.sh
docker ps --format '{{.Names}}' | grep -q 'lingspark32\|ling32ex' && { log "a serve is running: no build"; exit 1; }
[ -d $V/tf/.zig-global ] || cp -a $HOME/ling32-vision/tf/.zig-global $V/tf/
[ -d $V/tf/.zig-cache ] || cp -a $HOME/ling32-vision/tf/.zig-cache $V/tf/ 2> /dev/null
log "build ($(cat $V/tf/BRANCH 2> /dev/null))"
flock $L docker run --rm --name ling32-vmem-build --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global \
  --cpus=16 --memory=48g -v $V/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
  'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
  > $O/build.log 2>&1
rc=$?; log "build rc=$rc"; [ $rc -eq 0 ] || exit 1
mkdir -p $V/tf/zig-out/native/lib
cp $HOME/ling32-vision/lib/libtfvideo.so $V/tf/zig-out/native/lib/ || { log "no video library"; exit 1; }
ssh -n $P1 "mkdir -p ling32-vmem/tf"
rsync -a --delete $V/tf/zig-out/ $P1:ling32-vmem/tf/zig-out/ || { log "copy to gx11 failed"; exit 1; }
cp $HOME/ling32-exact/rank.secret $V/rank.secret; ssh -n $P1 "cp ~/ling32-exact/rank.secret ~/ling32-vmem/rank.secret"
rm -f $V/guard.log

log "serve: 1048576 tokens, 1 stream, --vision --decode-share 0.5"
W=$V PACK=$PK EXTRA_ENV="$ENV" EXTRA_ARGS="--vision --decode-share 0.5" $V/serve4.sh start 1048576 1 > $O/serve.txt 2>&1
curl -sf $U/v1/models > /dev/null || { log "serve failed: $(tail -3 $O/serve.txt)"; exit 1; }
cat $V/serve.mem >> $S
grep -h '\[tensorfold\] CUDA' $V/serve-r0.log | cut -c1-400 >> $S
# both nodes' lowest MemAvailable every 5 s while rank 0 runs
(
  lo0=999999; lo1=999999
  while docker inspect ling32ex-r0 > /dev/null 2>&1; do
    a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    b=$(timeout 5 ssh -n $P1 "awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo" || echo 999999)
    [ "$a" -lt $lo0 ] && lo0=$a; [ "$b" -lt $lo1 ] && lo1=$b
    echo "gx10 $lo0 MiB, gx11 $lo1 MiB, at $(date +%T)" > $O/low.txt
    sleep 5
  done
) &
sampler=$!

log "pages"
python3 $G/g6.py docs $U $G/data $O/docs.jsonl >> $O/g6.log 2>&1; log "pages rc=$? (low so far: $(cat $O/low.txt))"
python3 $G/g6.py video $U $G/data $O/video.jsonl >> $O/g6.log 2>&1; log "clips rc=$? (low so far: $(cat $O/low.txt))"
cp $V/serve-r0.log $O/serve-r0.log; ssh -n $P1 cat ling32-vmem/serve-r1.log > $O/serve-r1.log
grep -h 'prompt cache:' $O/serve-r0.log | tail -1 >> $S
python3 $G/g6.py score $G/data $O >> $S 2>&1
