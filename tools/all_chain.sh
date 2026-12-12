#!/bin/bash
# all_chain.sh (gx10): ling32-all (the attention head plus the dexact expert commits) with the rebuilt expert pack
# Ling-3.2-flash-TFQ6-xt: verify (build, host tests, bench), short battery, 128K/256K served, then the quality arms
# (whole pack at shipped defaults; TF_LING_KV8=on on jobs 0-1), scored on gx11 against the FP8 teacher. ALL-DONE last.
set -u
W=$HOME/ling32-attn2; O=$W/out; XT=$HOME/models/Ling-3.2-flash-TFQ6-xt; S=$O/all.txt; P1=10.100.240.2
log() { echo "$(date +%T) $*" | tee -a $S; }
fin() { echo "$(date +%T) ALL-DONE" >> $S; }
trap fin EXIT
cd $W
./verify.sh; log "verify: $(grep -E 'build rc|host rc|PASS mla|FAIL mla' $O/verify.txt | tr '\n' ' ' | cut -c1-240)"
grep -q "host rc=0" $O/verify.txt || { log "verify failed"; exit 1; }
rsync -a --delete $W/tf/zig-out/ $P1:ling32-attn2/tf/zig-out/ || { log "copy to gx11 failed"; exit 1; }

log "1 short battery"
(cd ~/ling32-exact && W=$W PACK=$XT ./bat.sh vall > $O/bat-all.log 2>&1); log "battery rc=$?"

log "2 served 128K and 256K"
sed -i 's|^PACK=\$HOME/models/Ling-3.2-flash-TFQ6$|PACK=${PACK:-$HOME/models/Ling-3.2-flash-TFQ6}|' ldeep.sh
PACK=$XT bash ldeep.sh start deepall 262144 1 || log "serve failed"
if curl -sf http://127.0.0.1:8897/v1/models > /dev/null; then
  python3 lc.py deep http://127.0.0.1:8897 $O/deepall.json --sizes 131072,258048 --tokens 512 \
    --root $HOME/ling32-long/tf > $O/deepall.txt 2>&1; log "deep rc=$?"
fi
bash ldeep.sh stop deepall
grep -E "plain decode|drafted ttft|needle|follow-up" $O/deepall.txt | cut -c1-200 >> $S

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
