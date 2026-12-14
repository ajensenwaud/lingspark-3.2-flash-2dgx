#!/bin/bash
# multi.sh (gx10): several streams at once, base against shared rounds as CUDA graphs (TF_LING_MULTI_GRAPHS=on).
# Base is the M2 build (~/ling32-m2) on the release settings. The graphs build (built on nv01, copied here and to
# gx11 with a hash check) serves the same settings plus, one arm each:
#   graphs  TF_LING_MULTI_GRAPHS=on
#   all     TF_LING_MULTI_GRAPHS=on, TF_LING_MTP_DRAFTS_BUSY=4 and TF_LING_PAIR_ROWS=on
#   off     the graphs build with the setting off: the same-build control
# Each serve: 8 slots at 131072, the mtpft pack, --decode-share 0.5; multi_probe.py at 1, 2, 4, 6 and 8 streams,
# plain and drafted, with the gates concurrent == solo and drafted == plain, then every reply against base's.
# serve4.sh takes each node's GPU lock for its rank's life, so this waits for other jobs on its own.
# Results ~/ling32-graphs/out/<arm>/, summary ~/ling32-graphs/out/summary.txt, GRAPHS-DONE last.
set -u
M=$HOME/ling32-graphs; B=$HOME/ling32-m2; O=$M/out; P1=10.100.240.2; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
mkdir -p $O; S=$O/summary.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) GRAPHS-DONE" >> $S' EXIT
REL="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"
REL="$REL -e TF_LING_MULTI=draft -e TF_LING_KEEP_ROWS=slot"
ARGS="--decode-share 0.5"
BIN=tf/zig-out/native/bin/tensorfold-native

# the graphs binary from nv01 to gx10, then both builds to gx11, each copy checked against its source's hash
same() {  # DIR WANT: the binary in DIR on gx10 and gx11 has hash WANT
  local h got
  for h in local $P1; do
    if [ $h = local ]; then got=$(sha256sum $1/$BIN | cut -d' ' -f1); else got=$(ssh -n $h "sha256sum $1/$BIN" | cut -d' ' -f1); fi
    [ "$got" = "$2" ] || { log "hash mismatch for $1 on $h: $got against $2"; return 1; }
  done
}
want=$(ssh -n nv01 "sha256sum ~/ling32-graphs/$BIN" | cut -d' ' -f1)
[ -n "$want" ] || { log "no graphs binary on nv01"; exit 1; }
mkdir -p $M/tf/zig-out/native/bin && scp -q nv01:ling32-graphs/$BIN $M/$BIN || { log "copy from nv01 failed"; exit 1; }
[ -x $B/$BIN ] || { log "missing $B/$BIN on gx10"; exit 1; }
base=$(sha256sum $B/$BIN | cut -d' ' -f1)
for d in $M $B; do
  ssh -n $P1 "mkdir -p $d/tf/zig-out/native/bin" && scp -q $d/$BIN $P1:$d/$BIN || { log "copy of $d to gx11 failed"; exit 1; }
done
same $M $want && same $B $base || exit 1
log "graphs binary $want, base $base, on gx10 and gx11"
cp -n $HOME/ling32-exact/rank.secret $M/; ssh -n $P1 "cp -n ~/ling32-exact/rank.secret $M/"
cp -n $B/multi_probe.py $M/

arm() {  # NAME DIR EXTRA_ENV
  local o=$O/$1; mkdir -p $o
  log "arm $1: W=$2 $3"
  W=$2 PACK=$PK EXTRA_ENV="$REL $3" EXTRA_ARGS="$ARGS" $HOME/ling32-exact/serve4.sh start 131072 8 > $o/serve.txt 2>&1
  if ! curl -sf http://127.0.0.1:8921/v1/models > /dev/null; then
    log "arm $1: serve failed"; tail -5 $o/serve.txt >> $S; $HOME/ling32-exact/serve4.sh stop; return 1
  fi
  timeout 7200 python3 $M/multi_probe.py http://127.0.0.1:8921 $o/probe.json --streams 1,2,4,6,8 > $o/probe.txt 2>&1
  log "arm $1: probe rc=$?"
  grep -E "^x[0-9]|GATE" $o/probe.txt | cut -c1-240 >> $S
  grep -E "ling mtp timing|windows by drafts|SharedKey graphs|graphs off" $2/serve-r0.log | tail -40 > $o/timing.txt
  grep -E "SharedKey graphs|graphs off" $2/serve-r0.log | tail -3 >> $S
  cp $2/serve-r0.log $o/serve-r0.log
  $HOME/ling32-exact/serve4.sh stop > /dev/null
}

arm graphs $M "-e TF_LING_MULTI_GRAPHS=on" || exit 1
arm all $M "-e TF_LING_MULTI_GRAPHS=on -e TF_LING_MTP_DRAFTS_BUSY=4 -e TF_LING_PAIR_ROWS=on"
arm off $M ""
arm base $B ""
log "shas: each arm against base, per prompt, stream count and arm"
python3 - $O >> $S << 'EOF'
import json, sys
o = sys.argv[1]
def load(a):
    try: return {(r["prompt"], r["streams"], r["arm"]): r["sha"] for r in json.load(open(f"{o}/{a}/probe.json"))}
    except Exception: return {}
b = load("base")
for a in ("graphs", "all", "off"):
    x = load(a)
    same = sum(1 for k in x if b.get(k) == x[k])
    print(f"{a}: {same} of {len(x)} replies equal base's")
def spec(a):
    rows = {}
    for r in json.load(open(f"{o}/{a}/probe.json")) if b else []:
        if r["arm"] == "plain": continue
        t = rows.setdefault(r["streams"], [0, 0, 0])
        for i, k in enumerate(("rounds", "drafted", "accepted")): t[i] += r["spec"][k]
    return rows
for a in ("base", "graphs", "all", "off"):
    try:
        for n, (rd, d, ac) in sorted(spec(a).items()):
            print(f"{a} x{n} drafted: {d / rd:.2f} drafts and {ac / rd:.2f} accepted a stream round")
    except Exception as e: print(f"{a}: no spec ({e})")
EOF
