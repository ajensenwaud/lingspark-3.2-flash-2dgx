#!/bin/bash
# xbuild.sh: cross-build ling32-attn's tf-cuda-test and tensorfold-native on this host from gx10's fatbins, one exe
# a zig build call, then copy both to gx10 and gx11 (~/ling32-attn/tf/zig-out). Run detached; log beside the stamp.
cd /home/aj/code/tf-ling32-attn
S=/home/aj/.hermes/cache/scratch
F="-Dtarget=aarch64-linux-gnu.2.39 -Dfatbins=$S/attn-fb -Dtp-fatbin=$S/ex-fatbin-tp_mailbox.fatbin -Dsm=121 -j1"
touch $S/attn-stamp
zig build compile-cuda-tests $F --summary failures; echo "runner rc=$?"
R=$(find .zig-cache/o -name tf-cuda-test -type f -newer $S/attn-stamp | head -1)
zig build native $F --summary failures; echo "native rc=$?"
N=zig-out/native/bin/tensorfold-native
file "$R" "$N"
for h in gx10 gx11; do
  scp -q "$R" $h:ling32-attn/tf/zig-out/bin/tf-cuda-test && scp -q "$N" $h:ling32-attn/tf/zig-out/native/bin/ \
    && echo "copied to $h"
done
echo "$(date +%T) xbuild done: runner ${R:-missing}" | ssh gx10 "cat > ~/ling32-attn/out/build.txt"
