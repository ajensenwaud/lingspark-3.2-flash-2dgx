#!/usr/bin/env bash
# nv01, after recut15.py: 15's ReleaseSafe runner, the host checks on 15-17 (check12.sh), then 15's ling-lanes on
# layers 0-7. Builds hold the build lock; the GPU run holds both locks, as run4 did.
set -u
S=$HOME/up-ling/s1217; L=$HOME/ling32/locks; IMG=qwen4spark-zig:0.17.0; cd "$S"
exec 8> "$L/build.lock"; flock 8
echo "free: $(free -g | awk '/Mem/ {print $7}') GB available"
docker run --rm --name s1217-rt15 --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS=15 \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work $IMG bash /work/rt.sh > "$S/rt15.log" 2>&1
echo "runner 15: $(grep -h 'build rc\|runner' "$S/rt15.log" | tr '\n' ' ')"
docker run --rm --name s1217-check --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADS="15 16 17" \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v "$S:/work" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -w /work $IMG \
  bash /work/check12.sh > "$S/check-r5.log" 2>&1
grep -E "^==|rc=|err:" "$S/check-r5.log"
exec 9> "$L/gpu.lock"; flock 9
echo "free: $(free -g | awk '/Mem/ {print $7}') GB available"
ONLY="15_ling-lanes" ./gpu.sh checks
grep -c "^PASS" out/15_ling-lanes.log | sed 's/^/15_ling-lanes PASS /'; grep "^FAIL" out/15_ling-lanes.log
echo RUN5-DONE
