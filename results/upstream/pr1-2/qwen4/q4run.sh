#!/bin/bash
# Runs inside qwen4spark-zig:0.17.0 with /up = ~/up-q4 and /model = the Qwen4 pack.
set -u
cd /up/pr2/tf
OUT=/up/out
mkdir -p $OUT
BASE=bf6ef5563698bef178da846a291f5eae3b900603
HEAD=b6e35fbb377d983ef4cceed86480c577af751942
CK=TensorFold/Qwen4-35B-A3B-TFQ-2.00@e452f940f11c5677dfee0d6f965bfe1f5e83544d
sha256sum /up/main/tf/zig-out/native/bin/tensorfold-native /up/pr2/tf/zig-out/native/bin/tensorfold-native > $OUT/binaries.sha256
nvidia-smi > $OUT/nvidia-smi.txt 2>&1; nvcc --version > $OUT/nvcc.txt 2>&1
echo "== mine $(date +%T)"
python3 /up/q4drv.py 2>&1 | tee $OUT/mine.log
for mode in plain draft; do
  echo "== receipt $mode $(date +%T)"
  extra=(); [ $mode = draft ] && extra=(--draft --check-draft)
  python3 tools/perf_receipt.py run --base-bin /up/main/tf/zig-out/native/bin/tensorfold-native \
    --head-bin /up/pr2/tf/zig-out/native/bin/tensorfold-native --model /model --checkpoint-id $CK --chip gb10 \
    --claim "Qwen4-35B-A3B TFQ decodes on one GB10 at main's speed or faster with identical tokens." \
    --base-sha $BASE --head-sha $HEAD --pairs 1 "${extra[@]}" \
    --serve-arg=--context --serve-arg=32768 --out $OUT/perf-receipt-$mode.json > $OUT/receipt-$mode.log 2>&1
  echo "rc=$?"; tail -3 $OUT/receipt-$mode.log
  python3 tools/perf_receipt.py verify $OUT/perf-receipt-$mode.json --expect-base $BASE --expect-head $HEAD > $OUT/verify-$mode.log 2>&1
  echo "verify rc=$?"; tail -5 $OUT/verify-$mode.log
done
echo "== done $(date +%T)"
