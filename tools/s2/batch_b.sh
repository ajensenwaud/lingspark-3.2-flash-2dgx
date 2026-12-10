#!/bin/bash
# batch_b.sh: the rest of batch_a.sh once its cur-new run has finished, trimmed (the MTP battery's runs on the build
# before are the served baseline): equality checks, the old path's verify curve, the served defaults, nsys profiles,
# the cap sweep, eager, and main's batched experts.
cd ~/ling32-verify
while ps -eo args | grep -q "[t]p2.sh cur-new"; do sleep 20; done
sleep 10
{
echo "$(date +%T) start"
python3 cmp_w.py $(for i in 0 1 2 3; do for w in 2 3 4 5 6 8; do echo runs/cur-new.$i.w$w runs/cur-new.$i.w1; done; done) | tail -3
echo "$(date +%T) old: a launch a row"
./tp2.sh cur-old --ids /w/ids/code.ids --window 1,2,4,8 --dense rows --moe rows
python3 cmp_w.py runs/cur-new.1.w1 runs/cur-old.0.w1 | tail -2
./bat.sh v
echo "$(date +%T) profile new, window 1"
PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-new-w1 --ids /w/ids/code.192.ids --window 1
echo "$(date +%T) profile old, window 4"
PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-old-w4 --ids /w/ids/code.192.ids --window 4 --dense rows --moe rows
echo "$(date +%T) profile new, window 4"
PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-new-w4 --ids /w/ids/code.192.ids --window 4
for f in runs/prof-*.sqlite; do python3 kcat.py $f --names > ${f%.sqlite}.kcat.txt 2>&1; done
./bat.sh d1 d3 d4 eager
echo "$(date +%T) batched experts"
./tp2.sh cur-bat --ids /w/ids/code.ids --window 2,4,8 --moe batched
python3 cmp_w.py $(for w in 2 4 8; do echo runs/cur-bat.0.w$w runs/cur-new.1.w$w; done) | tail -2
echo "$(date +%T) batch_b done"
} >> batch_b.log 2>&1
