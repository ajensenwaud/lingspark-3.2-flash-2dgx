#!/bin/bash
# job.sh NAME args...: one GPU job in the image under this node's GPU lock. ~/ling32-dexact at /w, the S3 build
# (~/ling32-exact) at /old, read-only, models at /m.
name=$1; shift
flock ~/ling32/locks/gpu.lock docker run --rm --name $name --gpus all --network host --device /dev/infiniband \
  --cap-add IPC_LOCK --ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp ${RUN_ENV:-} \
  -v $HOME/ling32-dexact:/w -v $HOME/ling32-exact:/old:ro -v $HOME/models:/m:ro -w /w qwen4spark-zig:0.17.0 "$@"
