#!/bin/bash
# depth_chain.sh: cross-build the attention (ling32-attn) and 8-bit cache (ling32-kv8) branches on this host, one
# after the other, then start their GPU scripts on gx10 one after the other (each takes both GPU locks itself, so they
# queue behind the running split test). Log: $S/depth-chain.log; ends with CHAIN-DONE.
S=/home/aj/.hermes/cache/scratch
TP=$S/ex-fatbin-tp_mailbox.fatbin
echo "$(date +%T) attn build"
bash /home/aj/projects/lingspark-3.2-flash-2dgx/tools/attn/xbuild.sh > $S/attn-xbuild.log 2>&1
grep -E "rc=|copied|xbuild done" $S/attn-xbuild.log

echo "$(date +%T) kv8 build"
cd /home/aj/code/tf-ling32-kv8
F="-j1 -Dtarget=aarch64-linux-gnu.2.39 -Dsm=121 -Dfatbins=$S/kv8-fatbin -Dtp-fatbin=$TP --prefix zig-out-arm --summary failures"
zig build install $F > $S/kv8-cross.log 2>&1; echo "kv8 install rc=$?"
zig build native $F >> $S/kv8-cross.log 2>&1; echo "kv8 native rc=$?"
if [ -x zig-out-arm/bin/tf-cuda-test ] && [ -x zig-out-arm/native/bin/tensorfold-native ]; then
  rsync -a --exclude .git --exclude .zig-cache --exclude zig-out --exclude zig-out-arm --exclude .zig-global ./ gx10:ling32-kv8/tf/
  for h in gx10 gx11; do ssh $h mkdir -p ling32-kv8/tf/zig-out; rsync -a zig-out-arm/ $h:ling32-kv8/tf/zig-out/ && echo "kv8 copied $h"; done
  KV8=1
fi

echo "$(date +%T) GPU runs"
if ssh gx10 'grep -q "xbuild done: runner /" ~/ling32-attn/out/build.txt 2>/dev/null'; then
  ssh gx10 'cd ~/ling32-attn && ./run.sh > out/run.log 2>&1'; echo "attn run rc=$?"
else
  echo "attn binaries missing: run skipped"
fi
if [ -n "$KV8" ]; then
  ssh gx10 'cd ~/ling32-kv8 && mkdir -p out && ./run.sh > out/run.log 2>&1'; echo "kv8 run rc=$?"
else
  echo "kv8 binaries missing: run skipped"
fi
echo "$(date +%T) CHAIN-DONE"
