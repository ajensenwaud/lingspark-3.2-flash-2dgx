#!/bin/bash
# depth_chain_gx10.sh (runs on gx10): after the split test, build ling32-attn then ling32-kv8 natively in Docker,
# copy each build to gx11, then run each branch's GPU script (each takes both GPU locks). Ends with CHAIN-DONE.
while ! grep -q DEEP-DONE ~/ling32-deep/split.out; do sleep 60; done
echo "$(date +%T) split test done"
build() {  # BRANCH
  local T=$HOME/ling32-$1/tf
  docker run --rm --name ling32build-$1 --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global \
    --cpus=16 --memory=64g -v $T:/work -w /work qwen4spark-zig:0.17.0 bash -c \
    'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures' \
    > $HOME/ling32-$1/build.log 2>&1
  local rc=$?
  echo "$(date +%T) $1 build rc=$rc"
  [ $rc = 0 ] && [ -x $T/zig-out/bin/tf-cuda-test ] && [ -x $T/zig-out/native/bin/tensorfold-native ] || return 1
  ssh -n 10.100.240.2 "mkdir -p ~/ling32-$1/tf" && rsync -a $T/zig-out 10.100.240.2:ling32-$1/tf/ && echo "$1 copied to gx11"
}
for b in attn kv8; do
  if build $b; then
    [ $b = attn ] && echo "$(date +%T) xbuild done: runner /work/zig-out/bin/tf-cuda-test" > ~/ling32-attn/out/build.txt
    mkdir -p ~/ling32-$b/out
    (cd ~/ling32-$b && ./run.sh > out/run.log 2>&1); echo "$(date +%T) $b run rc=$?"
  else
    echo "$b build failed: tail of build.log:"; tail -20 ~/ling32-$b/build.log
  fi
done
echo "$(date +%T) CHAIN-DONE"
