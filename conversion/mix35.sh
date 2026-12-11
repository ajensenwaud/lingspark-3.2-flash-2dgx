#!/bin/bash
# mix35.sh (gx11): the pack's non-expert linears re-encoded with per-128-row-block mixed widths at a 3.5 bpw average
# (TFQ's knapsack, data-free sensitivity), into a new pack dir that shares the expert shards, then scored by group
# against the FP8 teacher: today's KDA / all-dense groups against the mixed ones (teacher.py --arms-only).
# Detached: setsid nohup bash mix35.sh > mix35.out 2>&1 < /dev/null &   Ends with MIX35-DONE.
set -u
Q=$HOME/ling32qg; SRC=$HOME/models/Ling-3.2-flash; OLD=$HOME/models/Ling-3.2-flash-TFQ6
NEW=$HOME/models/Ling-3.2-flash-TFQ6-mix35; T=${TARGET:-3.5}
IMG=inkspark-exl3:latest
DOCK="-u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e TRITON_CACHE_DIR=/tmp/triton"
DOCK="$DOCK -e TORCH_EXTENSIONS_DIR=/tmp/torch_ext -v $HOME/models:$HOME/models:ro -v $Q:$Q -w $Q"
cd $Q
echo "$(date +%T) convert at $T bpw"
mkdir -p $NEW
flock $HOME/ling32/locks/gpu.lock $HOME/.local/lib/tfq3/tfq6-convert-cuda --model $SRC --out $NEW --bits 4 --skip-experts \
  --quality exact --mixed-rowblk --target-bpw $T --min-bits 3 --max-bits 5 --a8 > mix35-convert.log 2>&1 \
  || { echo "convert failed"; tail -5 mix35-convert.log; echo MIX35-DONE; exit 1; }
grep -E "Knapsack|achieved" mix35-convert.log
for f in $OLD/moe_L*.tffp6; do ln -f $f $NEW/; done
for f in $OLD/*; do b=$(basename $f); case $b in *.tffp6|residual.safetensors) ;; *) [ -e $NEW/$b ] || cp -a $f $NEW/ ;; esac; done
$HOME/.local/lib/tfq3/tfq3-inspect $NEW > mix35-inspect.log 2>&1; echo "inspect rc=$?"; tail -2 mix35-inspect.log
echo "$(date +%T) decode the new linears and build the override groups"
docker run --rm --name ling32qg-dq $DOCK --entrypoint python3 $IMG tools/tfq6_dense_dq.py $Q/dq/ref $NEW $Q/dq/mix35 \
  > mix35-dq.log 2>&1 || { echo "dq failed"; tail -5 mix35-dq.log; echo MIX35-DONE; exit 1; }
for g in kda dense; do
  docker run --rm --name ling32qg-var-$g $DOCK --entrypoint python3 $IMG tools/make_variant.py $Q/dq/mix35 \
    $Q/var/$g/names.txt $SRC/model.safetensors.index.json $Q/var/mix35-$g > mix35-var-$g.log 2>&1 \
    || { echo "variant $g failed"; tail -5 mix35-var-$g.log; echo MIX35-DONE; exit 1; }
done
echo "$(date +%T) score the groups against the teacher"
flock $HOME/ling32/locks/gpu.lock docker run --rm --name ling32qg-arms --gpus all --ipc=host $DOCK --entrypoint python3 \
  $IMG tools/teacher.py $Q/flat rows/rows.jsonl arms-mix35 --arms-only --base-dir $Q/teacher \
  --arms now_kda=$Q/var/kda,mix_kda=$Q/var/mix35-kda,now_dense=$Q/var/dense,mix_dense=$Q/var/mix35-dense \
  > mix35-arms.log 2>&1; echo "arms rc=$?"
python3 -c "
import json; m=json.load(open('$Q/arms-mix35/meta.json'))
for a,e in m['arms'].items():
    print(a, e.get('error'), {d:(round(v['kl_mean'],4), round(v['top1'],4), round(v['ppl_arm']/v['ppl_base']-1,4)) for d,v in e['domains'].items()})
"
echo "$(date +%T) MIX35-DONE"
