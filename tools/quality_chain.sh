#!/bin/bash
# quality_chain.sh (gx10): the quality step of all_chain.sh alone (whole xt pack; KV8 on jobs 0-1), scored on gx11.
# Ling-3.2-flash-TFQ6-xt: verify (build, host tests, bench), short battery, 128K/256K served, then the quality arms
# (whole pack at shipped defaults; TF_LING_KV8=on on jobs 0-1), scored on gx11 against the FP8 teacher. ALL-DONE last.
set -u
W=$HOME/ling32-attn2; O=$W/out; XT=$HOME/models/Ling-3.2-flash-TFQ6-xt; S=$O/all.txt; P1=10.100.240.2
log() { echo "$(date +%T) $*" | tee -a $S; }
fin() { echo "$(date +%T) ALL-DONE" >> $S; }
trap fin EXIT
log "3 quality arms"
TFD=$W/tf PACKN=Ling-3.2-flash-TFQ6-xt RUN=xt bash ~/ling32qg/tools/pack_tp.sh > ~/ling32qg/pack_xt.out 2>&1
log "xt: $(tail -1 ~/ling32qg/pack_xt.out)"
TFD=$W/tf PACKN=Ling-3.2-flash-TFQ6-xt RUN=xt8 XNC="-e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off" \
  bash ~/ling32qg/tools/pack_tp.sh 0,1 > ~/ling32qg/pack_xt8.out 2>&1
log "xt8: $(tail -1 ~/ling32qg/pack_xt8.out)"
ssh -n $P1 'cd ~/ling32qg && D="docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $HOME/ling32qg:$HOME/ling32qg -w $HOME/ling32qg --entrypoint python3 inkspark-exl3:latest"
  for r in xt xt8; do rsync -a 10.100.240.1:ling32qg/runs/$r/ runs/$r/
    $D tools/score_pack.py teacher rows/rows.jsonl runs/$r score-$r > score-$r.log 2>&1; tail -1 score-$r.log; done
  $D tools/pool2.py score score-xt > pool-xt.txt 2>&1; $D tools/pool2.py score score-xt score-xt8 > pool-xt8.txt 2>&1
  cat pool-xt.txt pool-xt8.txt' >> $S 2>&1
