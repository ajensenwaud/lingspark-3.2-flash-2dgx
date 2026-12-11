#!/bin/bash
# kda30_serve.sh (gx10): once gx11 has built and scored the KDA-3.0 pack, the short battery on the S3 build with it
# (runs/v-kda30; the S3 baseline is runs/v-s3, restored to runs/v). Ends with KDA30-SERVED.
until ssh -n 10.100.240.2 'grep -q KDA30-SCORED ~/ling32qg/kda30.out' 2>/dev/null; do sleep 300; done
ssh -n 10.100.240.2 'grep -q "inspect rc=0" ~/ling32qg/kda30.out' || { echo "pack not valid"; echo KDA30-SERVED; exit 1; }
cd ~/ling32-exact
PACK=$HOME/models/Ling-3.2-flash-TFQ6-kda30 ./bat.sh v > runs/kda30-bat.log 2>&1; echo "$(date +%T) battery rc=$?"
rm -rf runs/v-kda30; mv runs/v runs/v-kda30; cp -a runs/v-s3 runs/v
echo "$(date +%T) KDA30-SERVED"
