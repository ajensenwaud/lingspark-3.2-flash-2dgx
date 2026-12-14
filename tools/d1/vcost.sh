#!/bin/bash
# vcost.sh (nv01) PHASE: one stream's verify time at 1-9 rows on a layer slice of TFQ6-xt, one GB10, TP=1.
# PHASE short: slices 0-11 and 0-19, 2,048-id real-text prompt, drafts are the text's next ids.
# PHASE deep: slice 0-11 after a 131,072-id random prompt at 1, 3, 5, 7 and 9 rows, drafts pseudo-random. The caller holds the GPU lock.
set -u
W=$HOME/ling32-d1; O=$W/out; B=$HOME/ling32-release/tf; mkdir -p $O
REL="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"
WINS=1,2,3,4,5,6,7,8,9
A=0,1,2,3,4,5,6,7,8,9,10,11
Bs=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
run() { # TAG LAYERS ARGS...
  local tag=$1 lay=$2; shift 2
  docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp $REL -v $B:/tf:ro -v $W:/w \
    -v $HOME/ling32-prefill/long.ids:/long.ids:ro -v $HOME/models/Ling-3.2-flash-TFQ6-xt:/m:ro -w /w \
    --name d1-$tag qwen4spark-zig:0.17.0 /tf/zig-out/bin/tf-cuda-test ling-tp /m /w/out/$tag.bin \
    --layers $lay --window $WINS "$@" > $O/$tag.log 2>&1
  echo "$tag rc=$?"; grep -E "RESULT ling-tp (verify|prompt|windows of [0-9]+: [0-9]+/)|error|FAIL" $O/$tag.log | cut -c1-160
  rm -f $O/$tag.bin*
}
case $1 in
short)
  run sA $A --ids /long.ids --prompt 2048 --steps 72 --capacity 4096
  run sB $Bs --ids /long.ids --prompt 2048 --steps 72 --capacity 4096
  run rA $A --prompt 2048 --steps 72 --capacity 4096 ;;
deep)
  WINS=1,3,5,7,9 run dA $A --prompt 131072 --steps 40 --capacity 131584 ;;
esac
