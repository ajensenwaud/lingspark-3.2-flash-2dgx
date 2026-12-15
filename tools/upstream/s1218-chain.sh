#!/usr/bin/env bash
# nv01 as ~/up-ling/s1218/chain.sh: is PR 12's default bit-exact with PR 11? Waits for R38-DONE, builds ReleaseSafe
# runners for 11 (2d6f60bd86) and the new 12 and runs 12's host checks under the build lock (s1218-build.sh), then
# under the GPU lock runs ling-tp on layers 0-7 (layer 7 is MLA) with a 2,048-id prompt, plain decode, on 11, on 12 by
# default, with TF_LING_MLA_FAST=0 and with =1, and ling-contract on 12. Log run.log, ends S1218-DONE.
# Run: setsid nohup ~/up-ling/s1218/chain.sh > ~/up-ling/s1218/chain.out 2>&1 < /dev/null &
set -u
S=$HOME/up-ling/s1218; L=$HOME/ling32/locks; P=$HOME/models/Ling-3.2-flash-TFQ6-xt; IMG=qwen4spark-zig:0.17.0
O=$S/out; SLICE=0,1,2,3,4,5,6,7; mkdir -p "$O"
log() { echo "$(date +%T) $*" >> "$S/run.log"; }
log "waiting for R38-DONE"
timeout 18000 bash -c "until grep -q R38-DONE ~/up-ling/r38.log 2>/dev/null; do sleep 120; done"; log "R38 wait rc=$?"
flock "$L/build.lock" docker run --rm --name s1218-rt --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work $IMG bash /work/build.sh > "$S/build.log" 2>&1
log "build: $(grep -E 'rc=|runner' "$S/build.log" | tr '\n' ' ')"
t() { # name, head dir, TF_LING_MLA_FAST value or -, command...
  local n=$1 h=$2 f=$3; shift 3; local e=(); [ "$f" = - ] || e=(-e "TF_LING_MLA_FAST=$f")
  docker run --rm --gpus all --name s1218-gpu --user "$(id -u):$(id -g)" -e HOME=/tmp "${e[@]}" -v "$S:$S" \
    -v "$P:$P:ro" -w "$S/$h/tf" $IMG "$@" > "$O/$n.log" 2>&1; log "$n rc=$?"
}
tp() { t "$1" "$2" "$3" ./out/tf-cuda-test ling-tp "$P" "$O/$1.bin" --layers $SLICE --prompt 2048 --capacity 4096 \
  --steps 64 --seed 7; }
export -f t tp log; export S O P IMG SLICE
flock "$L/gpu.lock" bash -c '
log "free before the GPU runs: $(free -g | awk "/Mem/ {print \$7}") GB available"
tp tp11 11 -; tp tp12 12 -; tp tp12_off 12 0; tp tp12_fast 12 1
t contract12 12 - ./out/tf-cuda-test ling-contract'
for n in tp11 tp12 tp12_off tp12_fast; do
  log "$n: $(grep -h 'windows of' "$O/$n.log" | sed 's/.*sha256 //') file $(sha256sum < "$O/$n.bin" | cut -c1-16) $(grep -h 'prompt:' "$O/$n.log" | sed 's/.*in //')"
done
log "contract12: $(grep -hE '^SUMMARY|INFO kvb' "$O/contract12.log" | tr '\n' '|')"
log S1218-DONE
