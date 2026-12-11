#!/bin/bash
# deep.sh: the current build at 262K context on gx10+gx11, then one conversation deepened to 128K and 256K,
# 512 tokens plain and drafted at each depth (lc.py deep). Detached on gx10; ends with DEEP-DONE.
W=$HOME/ling32-deep; cd $W
bash ldeep.sh start deep 262144 1 || { echo "serve failed"; echo DEEP-DONE; exit 1; }
python3 lc.py deep http://127.0.0.1:8897 deep.json --sizes 131072,258048 --tokens 512 \
  --root $HOME/ling32-long/tf > deep.txt 2>&1
bash ldeep.sh stop deep
echo DEEP-DONE
