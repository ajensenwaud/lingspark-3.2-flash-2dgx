#!/bin/bash
# run.sh NAME args...: one GPU job in the image under the shared GPU lock, ~/ling32-verify at /w, models at /m
name=$1; shift
flock ~/ling32/locks/gpu.lock docker run --rm --name $name --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp $RUN_ENV -v $HOME/ling32-verify:/w -v $HOME/models:/m:ro -w /w qwen4spark-zig:0.17.0 "$@"
