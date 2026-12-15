#!/usr/bin/env bash
# nv01, after run3: 12 and 16's limits again on their new runners (rt.sh had copied an older, equal or larger
# tf-cuda-test from the cache), and 15's ling-lanes on layers 0-7 with the release's cache settings. Holds both locks.
set -u
S=$HOME/up-ling/s1217; L=$HOME/ling32/locks; cd "$S"
exec 8> "$L/build.lock"; flock 8; exec 9> "$L/gpu.lock"; flock 9
tail -60 check-r3.log | grep -E "^==|rc=|err:" | tr '\n' ' '; echo
for h in 12 15 16 17; do
  n=$(find $h/rcache/o -name tf-cuda-test -type f -size +200M -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)
  cmp -s "$n" $h/tf/out/tf-cuda-test && echo "$h runner was new" || { cp "$n" $h/tf/out/tf-cuda-test; echo "$h runner replaced by $n"; }
done
echo "free: $(free -g | awk '/Mem/ {print $7}') GB available"
ONLY="12_limits130 12_limits133 16_limits130 16_limits133 15_ling-lanes" ./gpu.sh checks
P=$HOME/models/Ling-3.2-flash-TFQ6-xt
docker run --rm --gpus all --name s1217-gpu --user "$(id -u):$(id -g)" -e HOME=/tmp -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off \
  -e TF_LING_TFQ6_WINDOW=group -v "$S:$S" -v "$P:$P:ro" -w "$S/15/tf" qwen4spark-zig:0.17.0 ./out/tf-cuda-test ling-lanes "$P" \
  "$S/out/15_lanes_rel.bin" --layers 0,1,2,3,4,5,6,7 > out/15_ling-lanes-release.log 2>&1
echo "15_ling-lanes-release rc=$?"; echo RUN4-DONE
