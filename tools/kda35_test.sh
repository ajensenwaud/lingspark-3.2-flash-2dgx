#!/bin/bash
# kda35_test.sh (gx10): after the decode queue, serve the KDA-3.5 pack on the S3 build (~/ling32-exact) for the short
# battery (bat.sh v, kept as runs/v-kda35; the S3 baseline in runs/v is restored), then the 128K/256K deep test on the
# same build (~/ling32-deep). Ends with KDA35-TEST-DONE.
P=$HOME/models/Ling-3.2-flash-TFQ6-kda35
while ! grep -q QUEUE-DONE ~/ling32-deep/queue.out 2>/dev/null; do sleep 120; done
echo "$(date +%T) queue done"
cd ~/ling32-exact
[ -d runs/v-s3 ] || cp -a runs/v runs/v-s3
PACK=$P ./bat.sh v > runs/kda35-bat.log 2>&1; echo "$(date +%T) battery rc=$?"
rm -rf runs/v-kda35; mv runs/v runs/v-kda35; cp -a runs/v-s3 runs/v
cd ~/ling32-deep
sed -e "s|^PACK=.*|PACK=$P|" ldeep.sh > ldeep-kda35.sh
sed -e 's/bash ldeep.sh start deep/bash ldeep-kda35.sh start kda35/' -e 's/bash ldeep.sh stop deep/bash ldeep-kda35.sh stop kda35/' \
  -e 's/deep.json --sizes/deep-kda35.json --sizes/' -e 's/> deep.txt/> deep-kda35.txt/' deep.sh > deep-kda35.sh
grep -q "ldeep-kda35.sh start kda35 262144" deep-kda35.sh || { echo "deep script edit failed"; echo KDA35-TEST-DONE; exit 1; }
bash deep-kda35.sh > deep-kda35.out 2>&1; tail -2 deep-kda35.out
echo "$(date +%T) KDA35-TEST-DONE"
