#!/bin/bash
# ext.sh: once the ladder's 256K cell is in, stop the ladder client (verified PID) and run lc.py ext on the same serve.
W=$HOME/ling32-long
touch $W/keep-serve
until grep -q "^.* 262144: prompt" $W/l1m-ladder.txt; do sleep 1; done
pid=$(pgrep -f "[l]c.py ladder http://127.0.0.1:8897")
ps -o pid=,args= -p $pid | grep -q "lc.py ladder" && kill $pid && echo "$(date +%T) ladder client $pid stopped"
sleep 20
python3 $W/lc.py ext http://127.0.0.1:8897 $W/l1m-ext.json > $W/l1m-ext.txt 2>&1
echo "$(date +%T) ext rc $?"
bash $W/l1m.sh mem l1m 1048576 1 "after ext"
awk 'NR==1 || $2<a {a=$2} NR==1 || ($3>=0 && $3<b) {b=$3} END {print "min MemAvailable over the 1M serve: gx10", a, "gx11", b, "MiB"}' $W/l1m.mem | tee -a $W/mem.txt
rm -f $W/keep-serve
