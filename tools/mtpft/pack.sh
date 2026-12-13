#!/bin/bash
# pack.sh (gx11): a TFQ6-xt pack with the fine-tuned MTP layer. Untested until a trained run exists.
# 1. An overlay of the FP8 checkpoint: every file hard-linked, the trained layer-72 tensors (mtpft.py's
#    mtp72-trained-fp8.safetensors, the checkpoint's own names and FP8 block scales) in model-mtpft.safetensors, and
#    the index pointing those names at it.
# 2. The dense side converted again from the overlay the way the KDA-3.0 pack was (xt's dense shards are those):
#    eh_proj and the MLA projections are TFQ6 in tfq6-*.tffp6; the norms, router, bias and g_proj go to
#    residual.safetensors.
# 3. moe_L72 encoded again, since it holds the shared expert beside the routed ones (same flags as moe_trace.sh).
# 4. Every other file hard-linked from Ling-3.2-flash-TFQ6-xt, then the pack copied to gx10. Ends with PACK-DONE.
#   TRAINED=~/ling32-mtpft/run1/mtp72-trained-fp8.safetensors setsid nohup pack.sh > ~/ling32-mtpft/pack.out 2>&1 &
set -u
SRC=$HOME/models/Ling-3.2-flash; XT=$HOME/models/Ling-3.2-flash-TFQ6-xt
OV=$HOME/models/Ling-3.2-flash-mtpft-src; NEW=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
TRAINED=${TRAINED:?the trained fp8 file, copied here from nv01}; LOG=$HOME/ling32-mtpft/pack
trap 'echo "$(date +%T) PACK-DONE"' EXIT
mkdir -p $OV $NEW $LOG
for f in $SRC/*; do [ -e $OV/$(basename $f) ] || ln $f $OV/ 2>/dev/null || cp -a $f $OV/; done
rm -f $OV/model.safetensors.index.json; cp $TRAINED $OV/model-mtpft.safetensors
python3 - <<E
import json, struct
f = open("$OV/model-mtpft.safetensors", "rb"); names = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
idx = json.load(open("$SRC/model.safetensors.index.json"))
for k in names:
    if k != "__metadata__":
        assert k in idx["weight_map"], k
        idx["weight_map"][k] = "model-mtpft.safetensors"
json.dump(idx, open("$OV/model.safetensors.index.json", "w"), indent=1)
print(len(names) - ("__metadata__" in names), "tensors now read from model-mtpft.safetensors")
E
cp $XT/ling_dense_rates.json $NEW/
flock $HOME/ling32/locks/gpu.lock $HOME/.local/lib/tfq3/tfq6-convert-cuda --model $OV --out $NEW --bits 4 --head-bits 5 \
  --rate-plan $NEW/ling_dense_rates.json --skip-experts --quality exact --a8 > $LOG/dense.log 2>&1 \
  || { echo "dense convert failed"; tail -5 $LOG/dense.log; exit 1; }
flock $HOME/ling32/locks/gpu.lock $HOME/.local/lib/tfq3/tfq6-moe-convert-cuda --model $OV --out $NEW --layers 72 72 \
  --mode heat43525 --shared-bits 5 --quality fast --eq signs --trace $HOME/ling32qg/ling32-route-trace.txt --a8 \
  > $LOG/moe72.log 2>&1 || { echo "moe_L72 convert failed"; tail -5 $LOG/moe72.log; exit 1; }
for f in $XT/*; do b=$(basename $f); [ -e $NEW/$b ] || ln $f $NEW/; done
$HOME/.local/lib/tfq3/tfq3-inspect $NEW > $LOG/inspect.log 2>&1; echo "inspect rc=$?"
ssh -n 10.100.240.1 "mkdir -p ~/models/Ling-3.2-flash-TFQ6-xt-mtpft"
rsync -a $NEW/tfq6-*.tffp6 $NEW/residual.safetensors $NEW/moe_L72.tffp6 $NEW/ling_dense_rates.json \
  10.100.240.1:models/Ling-3.2-flash-TFQ6-xt-mtpft/
ssh -n 10.100.240.1 'O=~/models/Ling-3.2-flash-TFQ6-xt; N=~/models/Ling-3.2-flash-TFQ6-xt-mtpft
  for f in $O/*; do b=$(basename $f); [ -e $N/$b ] || ln $f $N/; done; ls $N | wc -l'
