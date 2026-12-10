#!/bin/bash
# batch_a.sh: the GPU batch on build 1, once the MTP battery has finished (after1m.log says "battery done").
# Kernel contracts, the kernel bench, ling-tp on the real pack at TP=2 (verify curves by arm, every row checked),
# the served phases (bat.sh), then nsys profiles and the other arms.
cd ~/ling32-verify
while ! grep -q "battery done" ~/ling32-mtp/after1m.log 2>/dev/null; do sleep 60; done
sleep 30
echo "$(date +%T) start" > batch_a.log
IDS=/w/ids/agent.ids,/w/ids/code.ids,/w/ids/en_prose.ids,/w/ids/zh_prose.ids
{
./one.sh ct-rows tfq6-rows-contract
./one.sh ct-ernie ernie5_5-tfq6
./one.sh ct-ling ling-contract
./one.sh bench tfq6-rows-bench
echo "$(date +%T) new: shared projections, wide experts"
./tp2.sh cur-new --ids $IDS --window 1,2,3,4,5,6,8
echo "$(date +%T) old: a launch a row"
./tp2.sh cur-old --ids $IDS --window 1,2,3,4,8 --dense rows --moe rows
python3 cmp_w.py $(for i in 0 1 2 3; do for w in 2 3 4 5 6 8; do echo runs/cur-new.$i.w$w runs/cur-new.$i.w1; done; done) | tail -3
python3 cmp_w.py $(for i in 0 1 2 3; do echo runs/cur-new.$i.w1 runs/cur-old.$i.w1; done) | tail -2
./bat.sh v rows d1 d3 d4 eager
for w in 1 4; do
  echo "$(date +%T) profile old, window $w"
  PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-old-w$w --ids /w/ids/code.192.ids --window $w --dense rows --moe rows
  echo "$(date +%T) profile new, window $w"
  PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-new-w$w --ids /w/ids/code.192.ids --window $w
done
for f in runs/prof-*.sqlite; do python3 kcat.py $f --names > ${f%.sqlite}.kcat.txt 2>&1; done
echo "$(date +%T) batched experts"
./tp2.sh cur-bat --ids $IDS --window 2,3,4,8 --moe batched
./bat.sh bat
echo "$(date +%T) profile batched, window 4"
PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-bat-w4 --ids /w/ids/code.192.ids --window 4 --moe batched
python3 kcat.py runs/prof-bat-w4.sqlite --names > runs/prof-bat-w4.kcat.txt 2>&1
echo "$(date +%T) shared projections, experts a row"
./tp2.sh cur-drow --ids /w/ids/agent.ids,/w/ids/code.ids --window 2,3,4,8 --moe rows
echo "$(date +%T) int8 projections at decode"
XENV="-e TF_LING_TFQ6_DECODE=dense" ./tp2.sh cur-a8d --ids /w/ids/agent.ids,/w/ids/code.ids --window 1,2,3,4,8
echo "$(date +%T) int8 tensor-core projections at decode (a lossy arm)"
XENV="-e TF_LING_TFQ6_DECODE=dense" ./tp2.sh cur-mma --ids $IDS --window 1,2,3,4,8 --dense mma
python3 close.py $(for i in 0 1 2 3; do echo runs/cur-mma.$i.w1 runs/cur-new.$i.w1; done) | tail -4
python3 close.py $(for i in 0 1; do echo runs/cur-a8d.$i.w1 runs/cur-new.$i.w1; done) | tail -3
echo "$(date +%T) int8 experts over the window (a lossy arm)"
XENV="-e TF_LING_TFQ6_DECODE=experts" ./tp2.sh cur-a8e --ids /w/ids/agent.ids,/w/ids/code.ids --window 1,2,4,8 --moe batched
echo "$(date +%T) batch_a done"
} >> batch_a.log 2>&1
