#!/bin/bash
# mix35_arms.sh (gx11): score today's KDA group against the mixed ~3.5 bpw KDA group, each alone against the FP8
# teacher (teacher.py --arms-only on the saved teacher). Ends with ARMS-DONE.
Q=$HOME/ling32qg; IMG=inkspark-exl3:latest; cd $Q
DOCK="-u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e TRITON_CACHE_DIR=/tmp/triton"
DOCK="$DOCK -e TORCH_EXTENSIONS_DIR=/tmp/torch_ext -v $HOME/models:$HOME/models:ro -v $Q:$Q -w $Q"
flock $HOME/ling32/locks/gpu.lock docker run --rm --name ling32qg-arms --gpus all --ipc=host $DOCK --entrypoint python3 \
  $IMG tools/teacher.py $Q/flat rows/rows.jsonl arms-mix35 --arms-only --base-dir $Q/teacher \
  --arms now_kda=$Q/var/kda,mix_kda=$Q/var/mix35-kda > mix35-arms.log 2>&1; echo "arms rc=$?"
python3 -c "
import json; m=json.load(open('$Q/arms-mix35/meta.json'))
for a,e in m['arms'].items():
    print(a, e.get('error'), {d:(round(v['kl_mean'],4), round(v['top1'],4), round(v['ppl_arm']/v['ppl_base']-1,4)) for d,v in e['domains'].items()})
"
echo "$(date +%T) ARMS-DONE"
