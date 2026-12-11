#!/bin/bash
# mla_ncu2.sh (gx10): pass 1 maps every tf_mla_chunks_r16 launch in mla-rows-bench (grid, time; cheap); pass 2 takes
# the full section set on the first one-row and three-row tiles launches at 131,072 keys (and the GLM merge after
# them). Root in the container with SYS_ADMIN for the counters (RmProfilingAdminOnly=1), no host sudo. PROF2-DONE.
W=$HOME/ling32-attn; O=$HOME/ling32-prof; NCU=/opt/nvidia/nsight-compute/2025.3.1
run() { flock $HOME/ling32/locks/gpu.lock docker run --rm --name ling32prof --gpus all --cap-add SYS_ADMIN -e HOME=/tmp \
  -v $W:/w -v $O:/out -v $NCU:/opt/ncu:ro -w /w qwen4spark-zig:0.17.0 bash -c "$1; chown -R $(id -u):$(id -g) /out"; }
run "/opt/ncu/ncu --target-processes all --kernel-name tf_mla_chunks_r16 --metrics launch__grid_size,gpu__time_duration.sum \
  --csv --page raw /w/tf/zig-out/bin/tf-cuda-test mla-rows-bench > /out/map.csv 2> /out/map.err"
python3 - "$O/map.csv" > $O/pick.txt <<'E'
import csv, sys
rows = [r for r in csv.reader(open(sys.argv[1])) if r and r[0].strip('"').isdigit()]
# columns: ID ... last two are the metrics in the order ncu prints them; find them by header
hdr = next(r for r in csv.reader(open(sys.argv[1])) if r and r[0] == "ID")
gi, ti = hdr.index("launch__grid_size"), hdr.index("gpu__time_duration.sum")
grids = sorted({int(float(r[gi])) for r in rows})
print("grids:", grids)
g131 = grids[-2]  # 2K, 32K, 131K, 262K keys: the second largest grid is 131K
ids = [i for i, r in enumerate(rows) if int(float(r[gi])) == g131]
print("g131", g131, "first launches", ids[:6], "times", [rows[i][ti] for i in ids[:6]])
print("SKIP", ids[0])
E
cat $O/pick.txt
S=$(awk '/^SKIP/ {print $2}' $O/pick.txt)
run "/opt/ncu/ncu --target-processes all --kernel-name regex:'tf_mla_chunks_r16' --launch-skip $S --launch-count 6 \
  --set full -f -o /out/mla131 /w/tf/zig-out/bin/tf-cuda-test mla-rows-bench > /out/ncu131.log 2>&1;
  /opt/ncu/ncu -i /out/mla131.ncu-rep --page details --csv > /out/details131.csv"
ls -la $O/details131.csv
echo "$(date +%T) PROF2-DONE"
