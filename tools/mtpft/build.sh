#!/bin/bash
# build.sh (gx10): the ling32-mtpft tree's native build in Docker, then zig-out and rank.secret to gx11. rc printed.
cd ~/ling32-mtpft
docker run --rm --name ling32build-mtpft --user $(id -u):$(id -g) -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-global \
  --cpus=16 --memory=48g -v $HOME/ling32-mtpft/tf:/work -w /work qwen4spark-zig:0.17.0 bash -c \
  "NVCC=\$(which nvcc); zig build install native -j16 -Dnvcc=\$NVCC -Dtp-nvcc=\$NVCC -Dsm=121 --prefix /work/zig-out --summary failures" > build.log 2>&1
rc=$?; echo "build rc=$rc"; [ $rc = 0 ] || exit 1
cp -n ~/ling32-attn2/rank.secret ~/ling32-mtpft/
ssh -n 10.100.240.2 "mkdir -p ~/ling32-mtpft/tf ~/ling32-mtpft/data" \
  && rsync -a --delete tf/zig-out/ 10.100.240.2:ling32-mtpft/tf/zig-out/ \
  && rsync -a rank.secret 10.100.240.2:ling32-mtpft/ && echo "copied to gx11"
