#!/usr/bin/env bash
# PR 2's loop edit: tfq6.cu for sm_121 with nvcc 13.0 from cb76c6f392 (new) and d55a7b53a4 (old), SASS compared.
S=$HOME/up-ling/sassp2; cd $S
flock ~/ling32/locks/build.lock docker run --rm --name sassp2 --user $(id -u):$(id -g) -e HOME=/tmp \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro -v $S:/w -w /w qwen4spark-zig:0.17.0 bash -c '
TFL="-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20"
for t in new old; do
  /usr/local/cuda-13.0/bin/nvcc -cubin $TFL -O3 --use_fast_math -I $t/zig/kernels/cuda -gencode=arch=compute_121,code=sm_121 -o $t.cubin $t/zig/kernels/cuda/tfq6.cu > nvcc-$t.log 2>&1; echo "$t nvcc rc=$?"
  /usr/local/cuda-13.0/bin/cuobjdump -sass $t.cubin > $t.sass; echo "$t sass rc=$? funcs=$(grep -c Function $t.sass)"
done' > run.log 2>&1
python3 ~/up-ling/sass_norm.py old.sass new.sass > cmp.txt 2>&1; echo "cmp rc=$?" >> run.log
sha256sum old.sass new.sass old.cubin new.cubin >> run.log
echo SASSP2-DONE >> run.log
