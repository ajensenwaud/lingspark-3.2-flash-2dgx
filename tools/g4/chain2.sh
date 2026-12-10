#!/bin/bash
# chain2.sh: G4 cold prompt ladder at the 1M serve (128K, 256K, 512K, ~900K with the needle and a follow-up turn).
# Detached on gx10: nohup bash ~/ling32-long/chain2.sh > ~/ling32-long/chain2.out 2>&1 &
set -u
W=$HOME/ling32-long; cd $W
U=http://127.0.0.1:8897
T=l1m
bash $W/l1m.sh start $T 1048576 1 || { echo "$T FAILED to start"; exit 1; }
grep -h "tensorfold\]\|reads .* free" $W/$T-r0.log | head > $W/$T-stage.txt
python3 $W/lc.py ladder $U $W/$T-ladder.json --sizes ${SIZES:-131072,262144,524288,900000} --max-hours 3 > $W/$T-ladder.txt 2>&1
echo "ladder rc $?"
bash $W/l1m.sh mem $T 1048576 1 "after ladder"
grep -h "prompt cache:\|done\|imprint\|kept" $W/$T-r0.log | tail -40 > $W/$T-cache.txt
awk 'NR==1 || $2<a {a=$2} NR==1 || ($3>=0 && $3<b) {b=$3} END {print "min MemAvailable over the serve: gx10", a, "gx11", b, "MiB"}' $W/$T.mem | tee -a $W/mem.txt
bash $W/l1m.sh stop $T
echo "chain2 done $(date +%T)"
