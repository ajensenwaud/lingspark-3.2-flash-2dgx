#!/bin/bash
# go.sh: wait for a build-free gx10, build the worktree, run the Ling host tests, then chain1 with $STEPS.
W=$HOME/ling32-long
while docker ps -q --filter name=build | grep -q .; do sleep 60; done
echo "build $(date +%T)"
docker run --rm --name ling32long-build --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global --cpus=16 --memory=48g -v $W/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c 'NVCC=$(which nvcc); zig build install native -j16 -Dnvcc=$NVCC -Dtp-nvcc=$NVCC -Dsm=121 --prefix /work/zig-out --summary failures && zig build test-ling -j16 --summary failures' > $W/build2.log 2>&1
rc=$?; echo "build rc $rc $(date +%T)"; tail -5 $W/build2.log
[ $rc -eq 0 ] || exit 1
rsync -a $W/tf/zig-out/ 10.100.240.2:ling32-long/tf/zig-out/
bash $W/chain1.sh
