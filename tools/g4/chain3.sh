#!/bin/bash
# chain3.sh: hold both GPU locks (gx11's first, as the pair scripts take them), then the rest of the memory ladder
# ($STEPS, as chain1) and the 1M prompt ladder with the needle (chain2), then release.
# Detached on gx10: nohup bash ~/ling32-long/chain3.sh > ~/ling32-long/chain3.out 2>&1 &
W=$HOME/ling32-long
P1=10.100.240.2
if [ "${INNER:-0}" != 1 ]; then
  ssh -n $P1 "touch ~/ling32-long/hold; rm -f ~/ling32-long/held; nohup flock ~/ling32/locks/gpu.lock bash -c 'echo held > ~/ling32-long/held; while [ -e ~/ling32-long/hold ]; do sleep 10; done; rm -f ~/ling32-long/held' > /dev/null 2>&1 < /dev/null &"
  until ssh -n $P1 "test -e ~/ling32-long/held"; do sleep 30; done
  echo "$(date +%T) gx11 lock held"
  INNER=1 flock $HOME/ling32/locks/gpu.lock bash $0
  rc=$?
  ssh -n $P1 "rm -f ~/ling32-long/hold"
  echo "$(date +%T) locks released, rc $rc"
  exit $rc
fi
echo "$(date +%T) gx10 lock held"
export LOCKED=1
bash $W/chain1.sh || exit 1
bash $W/chain2.sh
