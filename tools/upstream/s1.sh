#!/usr/bin/env bash
# Step 1 for PRs 3-6: lints, and nvcc 13.0 / 13.3 fatbins of the changed images on five SMs with their usage. No GPU.
TFL="-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20 "
G="-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_121,code=sm_121"
r() { local n=$1; shift; "$@" > "out/$n.log" 2>&1; local rc=$?; echo "$n rc=$rc"; [ $rc -ne 0 ] && tail -4 "out/$n.log" | sed "s/^/  $n: /"; }
for n in 3 4 5 6; do
  cd /work/p$n/tf; mkdir -p out/f130 out/f133; echo "== p$n"
  r fmt zig fmt --check build.zig zig
  r lean python3 tools/zig/lean_check.py; tail -1 out/lean.log
  r envnames python3 tools/zig/env_names.py; tail -1 out/envnames.log
  r prcheck python3 tools/pr_check.py
  r common python3 tools/zig/cuda_common_check.py
  r fragment python3 tools/zig/cuda_fragment_check.py
  case $n in 3) img=mla; fl="-O3";; 4) img=moe_glue; fl="-O3";; 5) img=tfq6; fl="-O3 --use_fast_math";; *) continue;; esac
  for v in 130:/usr/local/cuda-13.0 133:/usr/local/cuda-13.3; do
    d=${v#*:}; t=${v%%:*}
    r nvcc$t $d/bin/nvcc -fatbin $TFL $fl -I zig/kernels/cuda $G -o out/f$t/$img.fatbin zig/kernels/cuda/$img.cu
    $d/bin/cuobjdump -res-usage out/f$t/$img.fatbin > out/res$t.txt 2>&1
  done
done
