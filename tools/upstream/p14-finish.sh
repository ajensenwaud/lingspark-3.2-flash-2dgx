#!/bin/bash
# p14-finish.sh: after gx10's p14 run writes P14-DONE, copy its results here, add nv01's c9 host checks if they have
# finished, write results/upstream/pr14-pricing/README.md and the docs/UPSTREAM.md section (p14_report.py), and
# commit them. Run from the project root; blocks on one timed tail, no polling.
set -u
cd /home/aj/projects/lingspark-3.2-flash-2dgx
D=results/upstream/pr14-pricing
ssh -n gx10 'timeout 14400 tail -n +1 -F ~/up-tp2/p14/res/run.log | grep -m1 -q P14-DONE' || { echo "no P14-DONE"; exit 1; }
mkdir -p $D
rsync -a --exclude 'build-1?.log' gx10:up-tp2/p14/res/ $D/
for n in 13 14; do ssh -n gx10 "tail -20 ~/up-tp2/p14/res/build-$n.log" > $D/build-$n-tail.log; done
ssh -n gx10 'flock -n ~/ling32/locks/gpu.lock true && echo "gx10 GPU lock free"; ssh -n 10.100.240.2 "flock -n ~/ling32/locks/gpu.lock true && echo gx11 GPU lock free"' | tee $D/locks.txt
ssh -n nv01 'grep -q C9-DONE ~/up-ling/c9/run.log' && scp -q nv01:up-ling/c9/check-c9.log nv01:up-ling/c9/run.log $D/ 2> /dev/null
python3 tools/upstream/p14_report.py
git add $D docs/UPSTREAM.md
git commit -q -m "upstream: measure PR 14 with per-stream draft pricing at TP=2" && git log --oneline -1
