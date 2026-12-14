#!/usr/bin/env bash
# PRs 9-11 on one GB10 (nv01), runners from check.sh: ling-tp at TP=1 on the TFQ6 pack, plain decode and windows
# of 4 rows; PR 10's kernel contracts. Run under the GPU lock: flock ~/ling32/locks/gpu.lock ~/up-ling/s711/gpu.sh
P=~/models/Ling-3.2-flash-TFQ6-xt; S=~/up-ling/s711; O=$S/out; mkdir -p $O
for h in pr9 pr10 pr11; do for w in 1 4; do
  (cd $S/$h/tf && /usr/bin/time -f "wall %e s" ./out/tf-cuda-test ling-tp $P $O/${h}_w$w.bin --steps 64 --seed 7 --window $w > $O/${h}_w$w.log 2>&1; echo "$h window $w rc=$?")
done; done
(cd $S/pr10/tf && for t in tfq6-rows-contract tfq6-expert-rows moe-glue; do ./out/tf-cuda-test $t > $O/pr10_$t.log 2>&1; echo "pr10 $t rc=$?"; done)
grep -H "RESULT\|wall" $O/pr*_w*.log; grep -h "SUMMARY" $O/pr10_*.log; grep -c "^PASS" $O/pr10_moe-glue.log; grep -h "^FAIL" $O/pr10_*.log | head
