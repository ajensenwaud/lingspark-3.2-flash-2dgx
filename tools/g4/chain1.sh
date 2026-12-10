#!/bin/bash
# chain1.sh: G4 memory ladder (256K, 512K, 8 x 128K, 1M), short-prompt warm-up / YaRN sanity at each, stage lines.
# Detached on gx10: nohup bash ~/ling32-long/chain1.sh > ~/ling32-long/chain1.out 2>&1 &
set -u
W=$HOME/ling32-long; cd $W
U=http://127.0.0.1:8897
step() {  # TAG CTX PAR
  bash $W/l1m.sh start $1 $2 $3 || { echo "$1 FAILED to start"; return 1; }
  grep -h "tensorfold\]\|prompt cache:\|YaRN\|yarn\|split\|reads .* free" $W/$1-r0.log | head -20 > $W/$1-stage.txt
  if [ $3 -gt 1 ]; then python3 $W/lc.py multi $U $W/$1-multi.json --streams $3 > $W/$1-multi.txt 2>&1
  else python3 $W/lc.py short $U $W/$1-short.json > $W/$1-short.txt 2>&1; fi
  bash $W/l1m.sh mem $1 $2 $3 "after warm-up"
  sleep 30; bash $W/l1m.sh mem $1 $2 $3 "idle 30 s later"
  grep -h "prompt cache:" $W/$1-r0.log | tail -2 >> $W/$1-stage.txt
  bash $W/l1m.sh stop $1
  ssh -n 10.100.240.2 "grep -h 'tensorfold\]\|reads .* free' ~/ling32-long/$1-r1.log | head" > $W/$1-stage-r1.txt
  sleep 20
}
for s in ${STEPS:-c256:262144:1 c512:524288:1 a8x128:131072:8 c1m:1048576:1}; do
  IFS=: read t c n <<< "$s"
  while docker ps -q --filter name=build | grep -q .; do sleep 60; done  # never serve beside a build container
  step $t $c $n || exit 1
done
echo "chain1 done $(date +%T)"
