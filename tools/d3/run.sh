#!/bin/bash
# run.sh (gx10, from ~/ling32-d3): two MTP drafts a round against three, on the recipe as it ships: image
# lingspark32:401e05f0379f-video, pack Ling-3.2-flash-TFQ6-xt-mtpft, SHAPE=1m, every other setting from the recipe's
# scripts/config.sh. For MTP_DRAFTS=2, then 3:
#   ./start.sh in ~/ling32-recipe (TF_LING_MTP_DRAFTS is the only change)
#   the short battery: ~/ling32-exact/mtp_probe.py, 7 prompts, one stream, 512 tokens, greedy then sampled, each
#     prompt drafted and plain, so every drafted reply is compared with its plain twin
#   the deep test: tools/g4/lc.py deep at 128K and 256K (131,072 and 258,048 tokens), three new requests a depth,
#     drafted == plain on each, then the needle and the follow-up
#   ./stop.sh, keeping both ranks' logs
# It first waits for QUEUE9-DONE in ~/ling32-deep/queue9.out (the release gate), then for both nodes' GPU locks.
# Results in ~/ling32-d3/out/d2 and out/d3, summary out/summary.txt, D3-DONE last.
#   setsid nohup ~/ling32-d3/run.sh > ~/ling32-d3/run.out 2>&1 < /dev/null &
# Tests without GPUs: STUB_URL=... skips the waits and start/stop and points the probes at a stub; SUMMARY_ONLY=1
# only rewrites the summary from the files in D3_OUT.
set -u
D=$(cd "$(dirname "$0")" && pwd); R=${RECIPE:-$HOME/ling32-recipe}; O=${D3_OUT:-$D/out}; S=$O/summary.txt
M=$HOME/ling32; L=$M/locks/gpu.lock; P1=10.100.240.2; Q=$HOME/ling32-deep/queue9.out
STUB=${STUB_URL:-}; U=${STUB:-http://127.0.0.1:8888}; SERVING=""; ARMS=${ARMS:-"2 3"}
ALL=chat,code,agent,report,rust,zh,long16k; SIZES=131072,258048; WANT=lingspark32:401e05f0379f-video
cd "$R" || exit 1
IMG=$(source scripts/config.sh; echo "$IMAGE"); NAME=$(source scripts/config.sh; echo "$SERVED_NAME")
mkdir -p "$O"
log() { echo "$(date +%T) $*" | tee -a "$O/run.log"; }

summarise() {   # every number from the files in $O; a missing file shows as no result
  python3 - "$O" $ARMS > "$S" <<'EOF'
import json, os, re, sys
o, arms = sys.argv[1], sys.argv[2:]
def load(p):
    try:
        return json.load(open(os.path.join(o, p)))
    except (OSError, ValueError):
        return None
def text(p):
    try:
        return open(os.path.join(o, p), errors="replace").read()
    except OSError:
        return ""
mean = lambda v: sum(v) / len(v) if v else 0.0
res = {}
for n in arms:
    r = res[n] = {}
    for mode in ("greedy", "sampled"):
        rows = load(f"d{n}/{mode}.json") or []
        d = [x for x in rows if x.get("arm") == "mtp"]
        p = [x for x in rows if x.get("arm") == "plain"]
        sp = [x["spec"] for x in d if x.get("spec")]
        rounds, acc, dr = (sum(s.get(k, 0) for s in sp) for k in ("rounds", "accepted", "drafted"))
        eq = re.findall(r"arms equal: (PASS|FAIL)", text(f"d{n}/{mode}.txt"))
        r[mode] = (mean([x["decode_tps"] for x in d]), mean([x["decode_tps"] for x in p]), eq.count("PASS"), len(eq),
                   1 + acc / rounds if rounds else 0.0, acc / dr if dr else 0.0, len(d))
    deep = load(f"d{n}/deep.json") or {}
    for c in deep.get("cells", []):
        same = len(re.findall(rf"{c['size']}: .*drafted == plain: PASS", text(f"d{n}/deep.txt")))
        r[c["size"]] = (mean(c.get("drafted_tps", [])), mean(c.get("plain_tps", [])), same,
                        len(c.get("drafted_tps", [])))
        if "needle_found" in c:
            r["needle"] = (c["needle_found"], c.get("follow_found"))
out = ["Two vs three MTP drafts a round: recipe image, SHAPE=1m, one stream, 512 tokens.", ""]
for n in arms:
    r = res[n]
    out.append(f"TF_LING_MTP_DRAFTS={n}")
    for mode in ("greedy", "sampled"):
        g = r[mode]
        out.append(f"  short {mode:7s} drafted {g[0]:.2f} tok/s over {g[6]} prompts, plain {g[1]:.2f}; drafted == "
                   f"plain {g[2]}/{g[3]}; tokens a round {g[4]:.2f}; drafts kept {100 * g[5]:.1f}%")
    for size in (131072, 258048):
        c = r.get(size)
        k = {131072: "128K", 258048: "256K"}[size]
        out.append(f"  deep {k} drafted {c[0]:.2f} tok/s mean of 3, plain {c[1]:.2f}; drafted == plain "
                   f"{c[2]}/{c[3]}" if c else f"  deep {k} no result")
    nd = r.get("needle")
    out.append(f"  needle {'FOUND' if nd and nd[0] else 'NOT FOUND'}, follow-up "
               f"{'FOUND' if nd and nd[1] else 'NOT FOUND'}")
if len(arms) == 2:
    a, b = (res[x] for x in arms)
    pct = lambda x, y: f"{100 * (y / x - 1):+.1f}%" if x and y else "n/a"
    out += ["", f"Drafts {arms[1]} against {arms[0]}, drafted tok/s:"]
    for key, label in (("greedy", "short greedy"), ("sampled", "short sampled"), (131072, "128K"), (258048, "256K")):
        x, y = (a.get(key) or (0,))[0], (b.get(key) or (0,))[0]
        out.append(f"  {label:13s} {x:.2f} -> {y:.2f} ({pct(x, y)})")
print("\n".join(out))
EOF
}
if [ -n "${SUMMARY_ONLY:-}" ]; then summarise; cat "$S"; exit 0; fi

[ "$IMG" = "$WANT" ] || { log "the recipe's image is $IMG, not $WANT"; exit 1; }
[ -n "$(ls -A "$O/d2" "$O/d3" 2>/dev/null)" ] && mv "$O" "$O.$(date +%Y%m%d-%H%M%S)" && mkdir -p "$O"   # keep a run
trap 'exit 143' INT TERM HUP
trap '[ -n "$SERVING" ] && stop_arm "$SERVING"; summarise; echo "$(date +%T) D3-DONE" >> "$S"' EXIT

# The probes as they are, with the recipe's served name in their requests.
sed "s/\"model\": \"ling\"/\"model\": \"$NAME\"/" "$HOME/ling32-exact/mtp_probe.py" > "$D/probe.py"
sed "s/^MODEL = \"ling\"/MODEL = \"$NAME\"/" "$D/lc.py" > "$D/lcd.py"
grep -q "\"model\": \"$NAME\"" "$D/probe.py" && grep -q "^MODEL = \"$NAME\"" "$D/lcd.py" \
  || { log "could not set the served name in the probes"; exit 1; }

both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }
wait_free() { local i; for i in $(seq 1 1440); do both_free && return 0; sleep 60; done; return 1; }   # up to 24 h
start_arm() {   # N: wait for both locks, then ./start.sh with N drafts; a lock taken in between (rc 3) waits again
  local try rc
  [ -n "$STUB" ] && return 0
  for try in 1 2 3 4 5 6; do
    log "drafts $1: waiting for both GPU locks (try $try)"
    wait_free || { log "drafts $1: the locks stayed busy for 24 h"; return 1; }
    MTP_DRAFTS=$1 SHAPE=1m ./start.sh >> "$O/start-d$1.txt" 2>&1; rc=$?
    [ $rc = 3 ] && { log "drafts $1: a lock was taken in between"; continue; }
    SERVING=$1
    [ $rc = 0 ] || { log "drafts $1: start.sh failed (rc $rc): $(tail -1 "$O/start-d$1.txt")"; return 1; }
    cp logs/serve-config.txt "$O/d$1/serve-config.txt"
    grep -q "TF_LING_MTP_DRAFTS=$1 " "$O/d$1/serve-config.txt" || { log "drafts $1: not in the serve's settings"; return 1; }
    log "drafts $1: up"; return 0
  done
  return 1
}
stop_arm() {    # N: keep both ranks' logs, then ./stop.sh
  [ -n "$STUB" ] && { SERVING=""; return 0; }
  docker logs lingspark32 > "$O/d$1/r0.log" 2>&1
  ssh -n "$P1" "docker logs lingspark32-follow" > "$O/d$1/r1.log" 2>&1
  ./stop.sh >> "$O/stop-d$1.txt" 2>&1; SERVING=""
  log "drafts $1: stopped"
}
up() { curl -sf -m 10 "$U/v1/models" > /dev/null; }

if [ -z "$STUB" ]; then
  log "waiting for QUEUE9-DONE in $Q"
  until grep -q QUEUE9-DONE "$Q" 2>/dev/null; do sleep 60; done
fi
log "image $IMG, served name $NAME, arms: $ARMS drafts"
for n in $ARMS; do
  o=$O/d$n; mkdir -p "$o"
  if ! start_arm "$n"; then [ -n "$SERVING" ] && stop_arm "$n"; continue; fi
  P="python3 $D/probe.py $U"
  if up; then
    $P "$o/greedy.json" --prompts $ALL --tokens 512 > "$o/greedy.txt" 2>&1 & p=$!; wait $p
    log "drafts $n: short greedy rc $? $(grep -c 'arms equal: PASS' "$o/greedy.txt") equal"
  fi
  if up; then
    $P "$o/sampled.json" --prompts $ALL --tokens 512 --sampled > "$o/sampled.txt" 2>&1 & p=$!; wait $p
    log "drafts $n: short sampled rc $? $(grep -c 'arms equal: PASS' "$o/sampled.txt") equal"
  fi
  if up; then
    python3 "$D/lcd.py" deep "$U" "$o/deep.json" --sizes $SIZES --tokens 512 --root "$HOME/ling32-long/tf" \
      > "$o/deep.txt" 2>&1 & p=$!; wait $p
    log "drafts $n: deep rc $?: $(grep -c 'MEAN of 3' "$o/deep.txt") depths"
  fi
  up || log "drafts $n: the serve was down at the end"
  [ -n "$SERVING" ] && stop_arm "$n"
  grep -h "ling mtp timing: draft depth\|windows by drafts kept" "$o/r0.log" 2>/dev/null | tail -5 > "$o/mtp-lines.txt"
done
