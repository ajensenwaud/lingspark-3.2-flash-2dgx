#!/bin/bash
# run.sh (gx10): TP=2 served arms for the cheaper MTP draft step (branch ling32-draft, built on nv01).
# Arms: base (no new settings), win (TF_LING_MTP_WINDOW=8192), voc (TF_LING_DRAFT_VOCAB=32768), each as the short
# battery (bat.sh v phase: greedy and sampled, plain and drafted, 2 streams) and 128K drafted (ldeep.sh + lc.py).
# Results: ~/ling32-exact/runs/vdr-*, ~/ling32-draft/runs/; summary ~/ling32-draft/runs/run.txt; DONE marker last.
# Waits on the GPU locks like every serve here, so it can be started while another job still holds them.
set -u
D=$HOME/ling32-draft; O=$D/runs; XT=$HOME/models/Ling-3.2-flash-TFQ6-xt; P1=10.100.240.2; NV=10.100.242.2
mkdir -p $O $D/tf; S=$O/run.txt; rm -f $D/DONE
log() { echo "$(date +%T) $*" | tee -a $S; }
fin() { echo "$(date +%T) DONE" >> $S; touch $D/DONE; }
trap fin EXIT

log "0 copy the build (nv01) to gx10 and gx11"
rsync -a --delete $NV:ling32-draft/tf/zig-out/ $D/tf/zig-out/ || { log "copy from nv01 failed"; exit 1; }
cp $HOME/ling32-attn2/rank.secret $D/ && chmod 600 $D/rank.secret
ssh -n $P1 "mkdir -p ~/ling32-draft/tf"
rsync -a --delete $D/tf/zig-out/ $P1:ling32-draft/tf/zig-out/ || { log "copy to gx11 failed"; exit 1; }
rsync -a $D/rank.secret $P1:ling32-draft/ || { log "rank.secret to gx11 failed"; exit 1; }
sed 's|^W=\$HOME/ling32-attn2$|W=$HOME/ling32-draft|' $HOME/ling32-attn2/ldeep.sh > $D/ldeep.sh
cp $HOME/ling32-attn2/lc.py $D/
grep -q '^W=$HOME/ling32-draft$' $D/ldeep.sh || { log "ldeep.sh copy did not retarget W"; exit 1; }

ARMS="base win voc"
arm_env() { case $1 in win) echo "-e TF_LING_MTP_WINDOW=8192";; voc) echo "-e TF_LING_DRAFT_VOCAB=32768";; *) echo "";; esac; }

log "1 short battery a arm"
for n in $ARMS; do
  x=$(arm_env $n)
  (cd $HOME/ling32-exact && W=$D PACK=$XT XENV="$x" ./bat.sh vdr-$n > $O/bat-$n.log 2>&1)
  r=$HOME/ling32-exact/runs/vdr-$n
  log "$n ($x): equal $(grep -c 'equal: PASS' $r/*.txt 2>/dev/null | awk -F: '{s+=$2} END {print s}') PASS," \
    "$(grep -h 'equal: FAIL' $r/*.txt 2>/dev/null | wc -l) FAIL"
  grep -h "ling mtp timing: draft depth\|windows by drafts kept" $r/serve-r0.log | tail -4 >> $S
  grep -hE "tok/s" $r/greedy.txt | tail -9 >> $S
done

log "2 served 128K drafted a arm"
for n in $ARMS; do
  x=$(arm_env $n)
  (cd $D && PACK=$XT EXTRA_ENV="$x" bash ldeep.sh start d128-$n 262144 1) || log "$n: serve failed"
  if curl -sf http://127.0.0.1:8897/v1/models > /dev/null; then
    python3 $D/lc.py deep http://127.0.0.1:8897 $O/d128-$n.json --sizes 131072 --tokens 512 \
      --root $HOME/ling32-long/tf > $O/d128-$n.txt 2>&1 &
    P=$!; wait $P; log "$n deep rc=$?"
  fi
  cp $D/d128-$n-r0.log $O/ 2>/dev/null
  (cd $D && bash ldeep.sh stop d128-$n)
  log "$n ($x):"; grep -E "plain decode|drafted ttft|needle" $O/d128-$n.txt | cut -c1-200 >> $S
  grep -h "ling mtp timing: draft depth\|windows by drafts kept" $O/d128-$n-r0.log | tail -4 >> $S
done
