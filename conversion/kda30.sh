#!/bin/bash
# kda30.sh (gx11): a servable pack with the KDA linears at 3.0 bpw and everything else as in Ling-3.2-flash-TFQ6
# (MLA 5, head 5, dense 4; experts, residuals and configs shared by hard link). Then copies the new dense shards to
# gx10 and builds the same dir there. Detached; ends with KDA30-DONE.
set -u
Q=$HOME/ling32qg; SRC=$HOME/models/Ling-3.2-flash; OLD=$HOME/models/Ling-3.2-flash-TFQ6
NEW=$HOME/models/Ling-3.2-flash-TFQ6-kda30
mkdir -p $NEW
python3 - <<E
import json
p = json.load(open("$OLD/ling_dense_rates.json"))
kda = [n.strip() + ".weight" for n in open("$Q/var/kda/names.txt") if n.strip()]
added = 0
for n in kda:
    if n not in p["tensors"]:
        p["tensors"][n] = {"rate_x2": 6}; added += 1
json.dump(p, open("$NEW/ling_dense_rates.json", "w"), indent=1)
print("plan:", len(p["tensors"]), "entries,", added, "KDA linears at 3.0 bpw")
E
echo "$(date +%T) convert"
flock $HOME/ling32/locks/gpu.lock $HOME/.local/lib/tfq3/tfq6-convert-cuda --model $SRC --out $NEW --bits 4 --head-bits 5 \
  --rate-plan $NEW/ling_dense_rates.json --skip-experts --quality exact --a8 > $Q/kda30-convert.log 2>&1 \
  || { echo "convert failed"; tail -5 $Q/kda30-convert.log; echo KDA30-DONE; exit 1; }
for f in $OLD/*; do b=$(basename $f)
  case $b in tfq6-*.tffp6|ling_dense_rates.json) ;; moe_L*|residual.safetensors) ln -f $f $NEW/ ;;
    *) [ -e $NEW/$b ] || cp -a $f $NEW/ ;; esac; done
$HOME/.local/lib/tfq3/tfq3-inspect $NEW > $Q/kda30-inspect.log 2>&1; echo "inspect rc=$?"
grep -E "tfq6-|lm_head" $Q/kda30-inspect.log | cut -c1-160
ssh -n 10.100.240.1 "mkdir -p ~/models/Ling-3.2-flash-TFQ6-kda30"
rsync -a $NEW/tfq6-*.tffp6 $NEW/ling_dense_rates.json 10.100.240.1:models/Ling-3.2-flash-TFQ6-kda30/
ssh -n 10.100.240.1 'O=~/models/Ling-3.2-flash-TFQ6; N=~/models/Ling-3.2-flash-TFQ6-kda30; for f in $O/*; do b=$(basename $f)
  case $b in tfq6-*.tffp6|ling_dense_rates.json) ;; moe_L*|residual.safetensors) ln -f $f $N/ ;;
    *) [ -e $N/$b ] || cp -a $f $N/ ;; esac; done; ls $N | wc -l'
echo "$(date +%T) KDA30-DONE"
# Score the KDA group at 3.0 alone against the teacher, beside today's 4.0 (arms on the saved teacher).
cd $Q
IMG=inkspark-exl3:latest
DOCK="-u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e TRITON_CACHE_DIR=/tmp/triton"
DOCK="$DOCK -e TORCH_EXTENSIONS_DIR=/tmp/torch_ext -v $HOME/models:$HOME/models:ro -v $Q:$Q -w $Q"
docker run --rm --name ling32qg-dq30 $DOCK --entrypoint python3 $IMG tools/tfq6_dense_dq.py $Q/dq/ref $NEW $Q/dq/kda30 \
  > kda30-dq.log 2>&1 || { echo "dq failed"; tail -3 kda30-dq.log; echo KDA30-SCORED; exit 1; }
docker run --rm --name ling32qg-var30 $DOCK --entrypoint python3 $IMG tools/make_variant.py $Q/dq/kda30 \
  $Q/var/kda/names.txt $SRC/model.safetensors.index.json $Q/var/kda30 > kda30-var.log 2>&1 \
  || { echo "variant failed"; tail -3 kda30-var.log; echo KDA30-SCORED; exit 1; }
flock $HOME/ling32/locks/gpu.lock docker run --rm --name ling32qg-arms30 --gpus all --ipc=host $DOCK --entrypoint python3 \
  $IMG tools/teacher.py $Q/flat rows/rows.jsonl arms-kda30 --arms-only --base-dir $Q/teacher \
  --arms kda30=$Q/var/kda30 > kda30-arms.log 2>&1; echo "arms rc=$?"
python3 -c "
import json; m=json.load(open('$Q/arms-kda30/meta.json'))
for a,e in m['arms'].items():
    print(a, e.get('error'), {d:(round(v['kl_mean'],4), round(v['top1'],4), round(v['ppl_arm']/v['ppl_base']-1,4)) for d,v in e['domains'].items()})
"
echo "$(date +%T) KDA30-SCORED"
