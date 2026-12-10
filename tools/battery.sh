#!/bin/bash
# battery.sh PHASE...: MTP gates and speed on gx10 (serve3.sh, mtp_probe.py); results in ~/ling32-mtp/runs/<phase>.
# Phases: a (cap 3: greedy 8 prompts, sampled, 2 streams), eager (TF_LING_GRAPHS=0), d1 d2 d4 d5 (other caps), copy.
W=$HOME/ling32-mtp
U=http://127.0.0.1:8901
S="chat,code,agent,report"
mkdir -p $W/runs
for ph in "$@"; do
  o=$W/runs/$ph; mkdir -p $o
  case $ph in
    a|a2) env="";; eager) env="-e TF_LING_GRAPHS=0";; copy) env="-e TF_LING_MTP_DRAFTS=0";;
    dense) env="-e TF_LING_TFQ6_DECODE=dense";;
    d*) env="-e TF_LING_MTP_DRAFTS=${ph#d}";;
  esac
  EXTRA_ENV="$env" EXTRA_ARGS="--prompt-cache-gib 8" $W/serve3.sh start 262144 2 > $o/serve.txt 2>&1 || { cat $o/serve.txt; $W/serve3.sh stop; continue; }
  P="python3 $W/mtp_probe.py $U"
  case $ph in
    a)
      $P $o/greedy.json --prompts $S,rust,zh,long16k,long20k > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $S,long16k --sampled > $o/sampled.txt 2>&1
      $P $o/two.json --prompts $S --streams 2 > $o/two.txt 2>&1
      $P $o/two-sampled.json --prompts $S --streams 2 --sampled > $o/two-sampled.txt 2>&1 ;;
    a2)
      $P $o/greedy.json --prompts $S,rust,zh,long16k > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $S,long16k --sampled > $o/sampled.txt 2>&1
      $P $o/two.json --prompts $S --streams 2 > $o/two.txt 2>&1
      $P $o/two-sampled.json --prompts $S --streams 2 --sampled > $o/two-sampled.txt 2>&1 ;;
    eager)
      $P $o/greedy.json --prompts $S,long16k --arms mtp > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $S --arms mtp --sampled > $o/sampled.txt 2>&1 ;;
    copy)
      $P $o/greedy.json --prompts $S,long16k > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $S,long16k --sampled > $o/sampled.txt 2>&1
      $P $o/two.json --prompts $S --streams 2 > $o/two.txt 2>&1 ;;
    dense)
      $P $o/greedy.json --prompts $S,long16k > $o/greedy.txt 2>&1 ;;
    d*)
      $P $o/greedy.json --prompts $S --arms mtp > $o/greedy.txt 2>&1
      $P $o/sampled.json --prompts $S --arms mtp --sampled > $o/sampled.txt 2>&1 ;;
  esac
  cp $W/serve-r0.log $o/serve-r0.log; ssh -n 10.100.240.2 cat ling32-mtp/serve-r1.log > $o/serve-r1.log
  cp $W/serve.mem $o/ 2>/dev/null
  $W/serve3.sh stop
  sleep 5
done
