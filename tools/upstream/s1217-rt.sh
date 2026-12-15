#!/usr/bin/env bash
# Inside qwen4spark-zig:0.17.0 with ~/up-ling/s1217 at /work: ReleaseSafe runners with nvcc 13.0 sm_121 kernels for
# 11-17 (the newest kernel-build tf-cuda-test, over 200 MB, in each head's own cache), tf-ling-vision for 16-17, and
# five-SM fatbins of the Ling, MLA, MoE glue and TFQ6 images under nvcc 13.0 and 13.3 for the limits runs. No GPU.
TFL="-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20"
G="-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_121,code=sm_121"
for h in ${HEADS:-12 11 13 14 15 16 17}; do
  cd /work/$h/tf || continue; mkdir -p out; echo "== $h"
  # PR 10 lists main's ernie5_5_tfq6.zig, which #2340's base lacks: the runner's copy drops that line
  [ -f zig/tests/cuda/ernie5_5_tfq6.zig ] || grep -rl ernie5_5_tfq6 zig/tests/cuda | xargs -r sed -i '/ernie5_5_tfq6/d'
  [ -f zig/tests/cuda/contract_ling_kvb.zig ] && { zig fmt --check zig/tests/cuda/contract_ling_kvb.zig zig/tests/cuda/contract_ling.zig > out/fmt-kvb.log 2>&1; echo "$h fmt rc=$?"; }
  steps=compile-cuda-tests; [ $h -ge 16 ] && steps="$steps tf-ling-vision"
  zig build $steps -Dnvcc=/usr/local/cuda-13.0/bin/nvcc -Dsm=121 -Doptimize=ReleaseSafe --cache-dir /work/$h/rcache --summary line > out/rbuild.log 2>&1
  echo "$h build rc=$?"; tail -2 out/rbuild.log; grep -m5 "error:" out/rbuild.log
  cp "$(find /work/$h/rcache/o -name tf-cuda-test -type f -size +200M -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)" out/tf-cuda-test && ls -l out/tf-cuda-test | awk '{print "runner", $5}'
  [ -f zig-out/bin/tf-ling-vision ] && cp zig-out/bin/tf-ling-vision out/
  # limits run on 12, 16 and 17: the images main's fatbins lack, with each head's own MLA, MoE glue and TFQ6 ones
  case $h in 12) imgs="ling_glue ling_act mla moe_glue tfq6";; 16|17) imgs="ling_glue ling_act ling_rope3 mla moe_glue tfq6";; *) continue;; esac
  for img in $imgs; do
    case $img in ling_glue) fl="-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true";; tfq6) fl="-O3 --use_fast_math";; *) fl="-O3";; esac
    for v in 130:/usr/local/cuda-13.0 133:/usr/local/cuda-13.3; do
      t=${v%%:*}; d=${v#*:}; mkdir -p out/f$t
      $d/bin/nvcc -fatbin $TFL $fl -I zig/kernels/cuda $G -o out/f$t/$img.fatbin zig/kernels/cuda/$img.cu > out/nvcc$t-$img.log 2>&1 || echo "$h $img nvcc$t FAILED"
      $d/bin/cuobjdump -res-usage out/f$t/$img.fatbin > out/res$t-$img.txt 2>&1
    done
  done
  echo "$h fatbins: $(ls out/f130 out/f133 | grep -c fatbin)"
done
echo BUILD-DONE
