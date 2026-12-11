#!/bin/bash
# kda35.sh (gx11): a servable pack with the KDA linears at 3.5 bpw and everything else as in Ling-3.2-flash-TFQ6
# (MLA 5, head 5, dense 4; experts, residuals and configs shared by hard link). Then copies the new dense shards to
# gx10 and builds the same dir there. Detached; ends with KDA35-DONE.
set -u
Q=$HOME/ling32qg; SRC=$HOME/models/Ling-3.2-flash; OLD=$HOME/models/Ling-3.2-flash-TFQ6
NEW=$HOME/models/Ling-3.2-flash-TFQ6-kda35
mkdir -p $NEW
python3 - <<E
import json
p = json.load(open("$OLD/ling_dense_rates.json"))
kda = [n.strip() + ".weight" for n in open("$Q/var/kda/names.txt") if n.strip()]
added = 0
for n in kda:
    if n not in p["tensors"]:
        p["tensors"][n] = {"rate_x2": 7}; added += 1
json.dump(p, open("$NEW/ling_dense_rates.json", "w"), indent=1)
print("plan:", len(p["tensors"]), "entries,", added, "KDA linears at 3.5 bpw")
E
echo "$(date +%T) convert"
flock $HOME/ling32/locks/gpu.lock $HOME/.local/lib/tfq3/tfq6-convert-cuda --model $SRC --out $NEW --bits 4 --head-bits 5 \
  --rate-plan $NEW/ling_dense_rates.json --skip-experts --quality exact --a8 > $Q/kda35-convert.log 2>&1 \
  || { echo "convert failed"; tail -5 $Q/kda35-convert.log; echo KDA35-DONE; exit 1; }
for f in $OLD/*; do b=$(basename $f)
  case $b in tfq6-*.tffp6|ling_dense_rates.json) ;; moe_L*|residual.safetensors) ln -f $f $NEW/ ;;
    *) [ -e $NEW/$b ] || cp -a $f $NEW/ ;; esac; done
$HOME/.local/lib/tfq3/tfq3-inspect $NEW > $Q/kda35-inspect.log 2>&1; echo "inspect rc=$?"
grep -E "tfq6-|lm_head" $Q/kda35-inspect.log | cut -c1-160
ssh -n 10.100.240.1 "mkdir -p ~/models/Ling-3.2-flash-TFQ6-kda35"
rsync -a $NEW/tfq6-*.tffp6 $NEW/ling_dense_rates.json 10.100.240.1:models/Ling-3.2-flash-TFQ6-kda35/
ssh -n 10.100.240.1 'O=~/models/Ling-3.2-flash-TFQ6; N=~/models/Ling-3.2-flash-TFQ6-kda35; for f in $O/*; do b=$(basename $f)
  case $b in tfq6-*.tffp6|ling_dense_rates.json) ;; moe_L*|residual.safetensors) ln -f $f $N/ ;;
    *) [ -e $N/$b ] || cp -a $f $N/ ;; esac; done; ls $N | wc -l'
echo "$(date +%T) KDA35-DONE"
