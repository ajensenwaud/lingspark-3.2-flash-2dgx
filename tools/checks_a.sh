#!/bin/bash
# checks_a.sh (gx10): items 2 and 11 on the release build (ling32-prefill + pack xt-mtpft, final settings).
# 2: three MTP drafts, short battery (drafted arm). 11: 1M serve with YaRN, 512K cold then to ~900K with the needle
# and a follow-up (lc.py ext). Results ~/ling32-prefill/out3/checks.txt, CHECKS-A-DONE last.
set -u
F=$HOME/ling32-prefill; O=$F/out3; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
mkdir -p $O; S=$O/checks.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) CHECKS-A-DONE" >> $S' EXIT
ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"

log "2 three drafts, short battery"
R=$HOME/ling32-exact/runs; [ -d $R/d3 ] && mv $R/d3 $R/d3-old-$(date +%s)
(cd $HOME/ling32-exact && W=$F PACK=$PK XENV="$ENV" ./bat.sh d3 > $O/bat-d3.log 2>&1); log "battery rc=$?"
mv $R/d3 $R/d3-mtpft
grep -hE "mtp +x1" $R/d3-mtpft/greedy.txt | cut -c1-60 >> $S

log "11 1M serve, 512K cold then ~900K"
(cd $F && PACK=$PK EXTRA_ENV="$ENV" bash ldeep2.sh start onem 1048576 1) || log "serve failed"
if curl -sf http://127.0.0.1:8897/v1/models > /dev/null; then
  python3 $HOME/ling32-attn2/lc.py ext http://127.0.0.1:8897 $O/ext.json --first 524288 --total 900000 --tokens 512 \
    --root $HOME/ling32-long/tf > $O/ext.txt 2>&1 &
  P=$!; wait $P; log "ext rc=$?"
fi
cp $F/onem.mem $O/ 2>/dev/null; (cd $F && bash ldeep2.sh stop onem)
tail -12 $O/ext.txt | cut -c1-220 >> $S
