#!/bin/bash
# bat.sh PHASE...: served gates and speed on gx10 (serve4.sh, mtp_probe.py); results in ~/ling32-exact/runs/<phase>.
# Phases: l2 (v with TF_LING_L2_AHEAD=8), v (the build's defaults: greedy and sampled on the 7 prompts, both arms, 2 streams), rows (the same with
# TF_LING_TFQ6_WINDOW=rows: a launch a row, the path before), bat (=batched, greedy only), dN (TF_LING_MTP_DRAFTS=N,
# drafted arm only), eager (TF_LING_GRAPHS=0, drafted arm only), copy (TF_LING_MTP_DRAFTS=0). W=dir: another build.
W=${W:-$HOME/ling32-exact}
O=${O:-$HOME/ling32-exact/runs}
U=http://127.0.0.1:8921
S="chat,code,agent,report"
ALL="$S,rust,zh,long16k"
for ph in "$@"; do
  o=$O/$ph; mkdir -p $o
  case $ph in
    v*) env="";; l2*) env="-e TF_LING_L2_AHEAD=8";; rows*) env="-e TF_LING_TFQ6_WINDOW=rows";; bat*) env="-e TF_LING_TFQ6_WINDOW=batched";;
    eager) env="-e TF_LING_GRAPHS=0";; copy) env="-e TF_LING_MTP_DRAFTS=0";;
    d*) env="-e TF_LING_MTP_DRAFTS=${ph#d}";;
  esac
  echo "$(date +%T) phase $ph ($env)"
  W=$W EXTRA_ENV="$env ${XENV:-}" EXTRA_ARGS="--prompt-cache-gib 8" $HOME/ling32-exact/serve4.sh start 262144 2 > $o/serve.txt 2>&1 || { cat $o/serve.txt; $HOME/ling32-exact/serve4.sh stop; continue; }
  P="python3 $HOME/ling32-exact/mtp_probe.py $U"
  case $ph in
    v*|l2*|rows*)
      $P $o/greedy.json --prompts $ALL > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $ALL --sampled > $o/sampled.txt 2>&1
      $P $o/two.json --prompts $S --streams 2 > $o/two.txt 2>&1
      $P $o/two-sampled.json --prompts $S --streams 2 --sampled > $o/two-sampled.txt 2>&1 ;;
    bat*)
      $P $o/greedy.json --prompts $ALL > $o/greedy.txt 2>&1 ;;
    eager)
      $P $o/greedy.json --prompts $ALL --arms mtp > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $S --arms mtp --sampled > $o/sampled.txt 2>&1 ;;
    copy)
      $P $o/greedy.json --prompts $ALL --arms mtp > $o/greedy.txt 2>&1 ;;
    d*)
      $P $o/greedy.json --prompts $ALL --arms mtp > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $ALL --arms mtp --sampled > $o/sampled.txt 2>&1 ;;
  esac
  cp $W/serve-r0.log $o/serve-r0.log; ssh -n 10.100.240.2 cat $(basename $W)/serve-r1.log > $o/serve-r1.log
  cp $W/serve.mem $o/ 2>/dev/null
  $HOME/ling32-exact/serve4.sh stop
  sleep 5
done
