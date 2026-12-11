#!/bin/bash
# decode_queue.sh (gx10): after the depth chain, run the exact-kernel tests (ling32-dexact), the mixed-width loader
# tests on the uniform pack (ling32-mixed section 1), and, once the mixed pack exists, ling32-mixed section 2 on it.
# Ends with QUEUE-DONE.
while ! grep -q CHAIN-DONE ~/ling32-deep/chain.out 2>/dev/null; do sleep 120; done
echo "$(date +%T) depth chain done"
(cd ~/ling32-dexact && mkdir -p out && ./run.sh k t p s > out/run.log 2>&1); echo "$(date +%T) dexact rc=$?"
(cd ~/ling32-mixed && mkdir -p out && ./run.sh > out/run.log 2>&1); echo "$(date +%T) mixed uniform rc=$?"
until ssh -n 10.100.240.2 'grep -q MIX35-DONE ~/ling32qg/mix35.out' 2>/dev/null; do sleep 300; done
if ssh -n 10.100.240.2 'grep -q "inspect rc=0" ~/ling32qg/mix35.out'; then
  for f in $(ssh -n 10.100.240.2 'cd ~/models/Ling-3.2-flash-TFQ6-mix35 && ls tfq6-*.tffp6 residual.safetensors'); do
    rsync -a 10.100.240.2:models/Ling-3.2-flash-TFQ6-mix35/$f ~/models/Ling-3.2-flash-TFQ6-mix35/ 2>/dev/null || {
      mkdir -p ~/models/Ling-3.2-flash-TFQ6-mix35
      rsync -a 10.100.240.2:models/Ling-3.2-flash-TFQ6-mix35/$f ~/models/Ling-3.2-flash-TFQ6-mix35/; }
  done
  for f in ~/models/Ling-3.2-flash-TFQ6/*; do b=$(basename $f)
    case $b in tfq6-*.tffp6|residual.safetensors) ;; moe_L*) ln -f $f ~/models/Ling-3.2-flash-TFQ6-mix35/ ;;
      *) [ -e ~/models/Ling-3.2-flash-TFQ6-mix35/$b ] || cp -a $f ~/models/Ling-3.2-flash-TFQ6-mix35/ ;; esac; done
  (cd ~/ling32-mixed && PACK=$HOME/models/Ling-3.2-flash-TFQ6-mix35 ./run.sh > out/run-mixed.log 2>&1)
  echo "$(date +%T) mixed pack rc=$?"
else
  echo "mix35 pack not valid: section 2 skipped"
fi
echo "$(date +%T) QUEUE-DONE"
