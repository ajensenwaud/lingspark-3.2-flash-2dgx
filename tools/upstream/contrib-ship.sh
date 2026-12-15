#!/usr/bin/env bash
# Workstation, after run 37's `done`: ship the CONTRIBUTING re-cut heads (recut-contrib.py) to nv01 as git archives,
# with each PR's Zig files for `zig fmt`, then start contrib-check-nv01.sh there. Git and copies only, no build here.
set -eu
R=/home/aj/code/tf-upmain; D=up-ling/c8; HERE=$(dirname "$0")
HEADS="${HEADS:-2 4 5 9 10 11 12 13 14 15 16 17}"
ssh nv01 "test -f ~/up-ling/r37/out/done" || { echo "run 37 has not finished; nothing shipped"; exit 1; }
parent() { case $1 in 2) echo up-ling-1;; 4) echo 92e090462;; 5) echo up-ling-2;; 7) echo 536eb68b1;; *) echo "up-ling-$(($1 - 1))";; esac; }
ssh nv01 "mkdir -p ~/$D"
for h in $HEADS; do
  b=up-ling-$h; p=$(parent "$h")
  git -C "$R" archive --prefix=tf/ "$b" | ssh nv01 "rm -rf ~/$D/$h && mkdir -p ~/$D/$h && tar -x -C ~/$D/$h"
  git -C "$R" diff --name-only --diff-filter=AM "$p" "$b" -- '*.zig' | ssh nv01 "cat > ~/$D/files$h.txt"
  echo "$h $(git -C "$R" rev-parse --short=10 "$b") shipped"
done
scp -q "$HERE/contrib-check.sh" "$HERE/contrib-check-nv01.sh" nv01:"$D/"
ssh nv01 "cd ~/$D && HEADS='$HEADS' nohup bash contrib-check-nv01.sh > run.log 2>&1 &"
echo "started: nv01 ~/$D/run.log, results in check-c8.log"
