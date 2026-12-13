#!/bin/bash
# overall2.sh (gx10): the overall figure on the release base (ling32-prefill build) with the fine-tuned MTP layer
# (pack Ling-3.2-flash-TFQ6-xt-mtpft, built by gx11:~/ling32-mtpft/pack.sh). Short battery, then 128K and 256K with
# three new requests a depth. Results ~/ling32-prefill/out2/overall.txt, OVERALL-DONE last.
set -u
F=$HOME/ling32-prefill; O=$F/out2; P1=10.100.240.2; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
mkdir -p $O; S=$O/overall.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) OVERALL-DONE" >> $S' EXIT
ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"

log "waiting for the pack (gx11)"
until ssh -n $P1 'grep -q PACK-DONE ~/ling32-mtpft/pack.out' 2>/dev/null; do sleep 120; done
ssh -n $P1 'cat ~/ling32-mtpft/pack.out' >> $S
ssh -n $P1 'grep -q "inspect rc=0" ~/ling32-mtpft/pack.out' || { log "pack not valid"; exit 1; }
[ "$(ls $PK | wc -l)" -ge 82 ] || { log "pack on gx10 incomplete: $(ls $PK | wc -l) files"; exit 1; }

log "1 short battery ($ENV)"
(cd $HOME/ling32-exact && W=$F PACK=$PK XENV="$ENV" ./bat.sh vmtpft > $O/bat.log 2>&1); log "battery rc=$?"
log "2 128K and 256K"
sed 's|^W=\$HOME/ling32-attn2$|W=$HOME/ling32-prefill|' $HOME/ling32-attn2/ldeep.sh > $F/ldeep2.sh
(cd $F && PACK=$PK EXTRA_ENV="$ENV" bash ldeep2.sh start mtpft 262144 1) || log "serve failed"
if curl -sf http://127.0.0.1:8897/v1/models > /dev/null; then
  python3 $HOME/ling32-attn2/lc.py deep http://127.0.0.1:8897 $O/deep.json --sizes 131072,258048 --tokens 512 \
    --root $HOME/ling32-long/tf > $O/deep.txt 2>&1 &
  P=$!; wait $P; log "deep rc=$?"
fi
(cd $F && bash ldeep2.sh stop mtpft)
grep -E "MEAN|plain decode|drafted ttft|needle|follow-up" $O/deep.txt | cut -c1-200 >> $S
