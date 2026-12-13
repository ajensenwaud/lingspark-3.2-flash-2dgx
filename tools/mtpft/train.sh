#!/bin/bash
# train.sh (nv01): the MTP fine-tune in the inkspark-exl3 image on nv01's GPU, under nv01's GPU lock.
# Inputs in ~/ling32-mtpft: mtp72.safetensors (mtpft.py extract, from gx11's checkpoint), data/ and heldout/ (gen.sh's
# dumps, sent here by its mover), data6m/ (make_data.py's seqs.bin and mask.bin, for the assistant-token weights).
# Output in ~/ling32-mtpft/$RUN: train.log, train-log.json, mtp72-trained-{bf16,fp8}.safetensors. TRAIN-DONE last.
#   setsid nohup ~/ling32-mtpft/tools/train.sh [RUN] [extra mtpft.py train args] > /dev/null 2>&1 < /dev/null &
set -u
W=$HOME/ling32-mtpft; RUN=${1:-run1}; shift || true
mkdir -p $W/$RUN
[ -s $W/data6m/mask.bin ] && [ -s $W/mtp72.safetensors ] || { echo "data6m/ or mtp72.safetensors missing"; exit 1; }
trap 'echo "$(date +%T) TRAIN-DONE" >> $W/$RUN/train.log' EXIT
flock $HOME/ling32/locks/gpu.lock docker run --rm --name ling32mtpft-train --gpus all --ipc=host --entrypoint python3 \
  --user $(id -u):$(id -g) -e HOME=/tmp -v $W:/w -w /w inkspark-exl3:latest tools/mtpft.py train \
  --src mtp72.safetensors --dumps data --heldout heldout --seqs data6m --out $RUN "$@" >> $W/$RUN/train.log 2>&1
echo "$(date +%T) rc=$?" >> $W/$RUN/train.log
