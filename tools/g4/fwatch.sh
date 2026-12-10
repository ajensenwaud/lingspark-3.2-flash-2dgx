#!/bin/bash
# fwatch.sh: once turn 2 (the needle) is in, give the follow-up turn 30 min to its first token; past that it is a
# re-prefill of ~900K (hours), so stop the client (verified PID) and let the chain stop the serve.
W=$HOME/ling32-long
until grep -q "^needle:" $W/l1m-ext.txt 2>/dev/null; do sleep 30; pgrep -f "[l]c.py ext" > /dev/null || exit 0; done
for i in $(seq 1 60); do grep -q "follow-up:" $W/l1m-ext.txt && exit 0; sleep 30; done
pid=$(pgrep -f "[l]c.py ext http://127.0.0.1:8897")
[ -n "$pid" ] && ps -o args= -p $pid | grep -q "lc.py ext" && kill $pid && \
  echo "$(date +%T) follow-up: no first token within 1800 s (the ~900K state was not resumed: re-prefill); client $pid stopped" >> $W/l1m-ext.txt
