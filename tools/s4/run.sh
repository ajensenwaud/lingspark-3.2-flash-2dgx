#!/bin/bash
# run.sh [PHASE...]: S4 exact levers' GPU checks on gx10 (+gx11); results in ~/ling32-dexact/out, out/DONE at the end.
# k: kernel contracts (gx10 alone). t: ling-tp windows 1-8 against one row on four texts: this build's default
# (gate and up apart at every row count), its `fused` arm (the S3 way), TF_LING_L2_AHEAD=8, and the S3 build; every
# file against this build's one-row file and the S3 build's. p: nsys at 1 and 3 rows, graphs off: S3 build, this build,
# this build with L2_AHEAD=8. s: served battery on this build (v, l2) and on the S3 build (vbase).
# Start: cd ~/ling32-dexact && nohup ./run.sh k t p s > out/run.log 2>&1 < /dev/null &
cd ~/ling32-dexact
X=$HOME/ling32-exact
IDS=/old/ids/agent.ids,/old/ids/code.ids,/old/ids/en_prose.ids,/old/ids/zh_prose.ids
cmp() { python3 $X/cmp_w.py "$@" | tail -1; }
for ph in ${@:-k t p s}; do
echo "$(date +%T) phase $ph"
case $ph in
k)
  ./one.sh ct-rows tfq6-rows-contract
  ./one.sh ct-ling ling-contract
  ./one.sh ct-ernie ernie5_5-tfq6 ;;
t)
  ./tp2.sh cur new --ids $IDS --window 1,2,3,4,5,6,8
  ./tp2.sh fused new --ids $IDS --window 1,2,3,4,8 --moe fused
  XENV="-e TF_LING_L2_AHEAD=8" ./tp2.sh l2 new --ids $IDS --window 1,2,3,4,5,6,8
  ./tp2.sh old old --ids $IDS --window 1,2,3,4,8
  echo "windows == one row, this build:"
  cmp $(for i in 0 1 2 3; do for w in 2 3 4 5 6 8; do echo out/cur.$i.w$w out/cur.$i.w1; done; done)
  echo "arms == this build's one row (fused, L2 ahead, S3 build):"
  cmp $(for i in 0 1 2 3; do for w in 1 2 3 4 8; do echo out/fused.$i.w$w out/cur.$i.w1; done; done)
  cmp $(for i in 0 1 2 3; do for w in 1 2 3 4 5 6 8; do echo out/l2.$i.w$w out/cur.$i.w1; done; done)
  cmp $(for i in 0 1 2 3; do for w in 1 2 3 4 8; do echo out/old.$i.w$w out/cur.$i.w1; done; done)
  echo "this build's one row == the S3 build's runs and 4b7ec4241's:"
  cmp $(for i in 0 1 2 3; do echo out/cur.$i.w1 $X/runs/cur.$i.w1; done)
  cmp $(for i in 0 1 2 3; do echo out/cur.$i.w1 $X/runs/base/cur-new.$i.w1; done)
  grep -h "RESULT" out/cur.log out/fused.log out/l2.log out/old.log | cut -c1-200 ;;
p)
  for w in 1 3; do
    PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-old-w$w old --ids /old/ids/code.192.ids --window $w
    PROF=1 XENV="-e TF_LING_GRAPHS=0" ./tp2.sh prof-new-w$w new --ids /old/ids/code.192.ids --window $w
    PROF=1 XENV="-e TF_LING_GRAPHS=0 -e TF_LING_L2_AHEAD=8" ./tp2.sh prof-l2-w$w new --ids /old/ids/code.192.ids \
      --window $w
  done
  for f in out/prof-*-w?.sqlite; do python3 $X/kcat.py $f --names > ${f%.sqlite}.kcat.txt 2>&1; done ;;
s)
  O=$HOME/ling32-dexact/out W=$HOME/ling32-dexact ./bat.sh v l2
  O=$HOME/ling32-dexact/out W=$X ./bat.sh vbase ;;
esac
done
echo "$(date +%T) done"
touch out/DONE
