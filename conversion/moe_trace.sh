#!/usr/bin/env bash
# moe_trace.sh (gx11): re-encode Ling-3.2-flash's routed experts with HeatAlloc tiers from the measured routing trace
# (the FP8 source's expert picks over 148 frozen rows), same mode and rates as the first pack (heat43525, shared 5,
# fast, signs, A8), into Ling-3.2-flash-TFQ6-xt. The dense side comes from the KDA-3.0 pack by hard link. Holds gx11's
# GPU lock throughout. Then copies the pack to gx10. Ends with XT-DONE.
set -u
src=$HOME/models/Ling-3.2-flash
out=$HOME/models/Ling-3.2-flash-TFQ6-xt
dense=$HOME/models/Ling-3.2-flash-TFQ6-kda30
trace=$HOME/ling32qg/ling32-route-trace.txt
conv=$HOME/.local/lib/tfq3/tfq6-moe-convert-cuda
mkdir -p $out
for l in $(seq 4 72); do
  name=$(printf "moe_L%02d.tffp6" $l)
  [ -f $out/$name ] && continue
  s=$(date +%s)
  $conv --model $src --out $out --layers $l $l --mode heat43525 --shared-bits 5 --quality fast --eq signs \
    --trace $trace --a8 > $HOME/scratch/xt-L$l.log 2>&1 || { echo "L$l failed"; tail -3 $HOME/scratch/xt-L$l.log; }
  echo "$(date +%T) L$l $(grep -o 'avg=[0-9.]* bpw' $HOME/scratch/xt-L$l.log | tail -1) $(( $(date +%s) - s ))s"
done
for f in $dense/*; do b=$(basename $f); case $b in moe_L*) ;; *) [ -e $out/$b ] || ln -f $f $out/ ;; esac; done
$HOME/.local/lib/tfq3/tfq3-inspect $out > $HOME/ling32qg/xt-inspect.log 2>&1; echo "inspect rc=$?"
grep -c "^OK" $HOME/ling32qg/xt-inspect.log; grep -v "^OK" $HOME/ling32qg/xt-inspect.log | head -5
rsync -a --info=stats1 $out 10.100.240.1:models/ | tail -3
ssh -n 10.100.240.1 "ls ~/models/Ling-3.2-flash-TFQ6-xt | wc -l; du -sh ~/models/Ling-3.2-flash-TFQ6-xt"
echo "$(date +%T) XT-DONE"
