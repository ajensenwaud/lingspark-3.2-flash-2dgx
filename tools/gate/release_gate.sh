#!/bin/bash
# release_gate.sh (gx10, from ~/ling32-gate): the G7 release gate (docs/PLAN.md) on the final recipe image, both
# Sparks. It waits until no other GPU job runs (both nodes' GPU locks free), copies the image from nv01 as
# tools/recipe/smoke.sh does, then:
#   SHAPE=1m      template lint; tool-call probes with thinking on and off, each whole and streamed; the prompt
#                 cache probe; one stream's decode speed on the six short prompts, drafted and plain, 512 tokens;
#                 GSM8K on LingSpark 3.1's 500 items with its settings (thinking on, temperature 1.0, top-p 0.95,
#                 top-k 20, min-p 0, seed 1234, 32,768-token budget).
#   SHAPE=8x128k  A8_RUNS (4) tool-call probes at once, thinking on and off in turn; the serve must still answer.
# After each shape it keeps both ranks' logs and the memory guard's lines for that serve.
# Pass lines (out/summary.txt, GATE-DONE last):
#   agent serving  lint passes; every tool-call check passes except ids-unique-across-replies (TensorFold makes a
#                  call id from a hash of the request, so two identical requests share ids: engine design, accepted
#                  in results/agent-serving.md); the cache probe is HEALTHY.
#   memory         no guard trip and no out-of-memory line on either node in either shape; low points recorded.
#   speed          the drafted mean over the six short prompts at the 1M window is at least 35 tok/s.
#   gsm8k          at least 95.6% (LingSpark 3.1's 97.6% less 2 points; the Ling-3.2-flash card gives no GSM8K).
# Needs on gx10: the recipe copy in ~/ling32-recipe (scripts, start.sh, stop.sh, docker, patches-zig, tools) and the
# agent-serving-gate skill's template_lint.py and agent_probe.py in ~/ling32-gate/gate/.
#   setsid nohup ~/ling32-gate/release_gate.sh > ~/ling32-gate/gate.out 2>&1 < /dev/null &
# Test without GPUs: STUB_URL=http://127.0.0.1:18888 EVAL_LIMIT=5 skips the locks, the image and start/stop.
set -u
G=$(cd "$(dirname "$0")" && pwd); R=${RECIPE:-$HOME/ling32-recipe}; O=${GATE_OUT:-$G/out}; S=$O/summary.txt
M=$HOME/ling32; L=$M/locks/gpu.lock; P1=10.100.240.2; B=nv01
STUB=${STUB_URL:-}; U=${STUB:-http://127.0.0.1:8888}; A8_RUNS=${A8_RUNS:-4}; SERVING=""
cd "$R" || exit 1
[ -d "$O" ] && [ -n "$(ls -A "$O")" ] && mv "$O" "$O.$(date +%Y%m%d-%H%M%S)"   # keep an earlier run
mkdir -p "$O"
IMG=$(source scripts/config.sh; echo "$IMAGE"); PACK=$(source scripts/config.sh; echo "$PACK_DIR")
NAME=$(source scripts/config.sh; echo "$SERVED_NAME")
log() { echo "$(date +%T) $*" | tee -a "$O/gate.log"; }
both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }
wait_free() { local i; for i in $(seq 1 1440); do both_free && return 0; sleep 60; done; return 1; }   # up to 24 h
layers() { if [ -n "${1:-}" ]; then ssh -n "$1" "docker image inspect -f '{{json .RootFS.Layers}}' $IMG" 2>/dev/null
  else docker image inspect -f '{{json .RootFS.Layers}}' "$IMG" 2>/dev/null; fi; }

start_shape() {   # SHAPE: wait for both locks, then ./start.sh; a lock taken in between (rc 3) waits again
  local try rc
  rm -f "$O/up-$1"
  if [ -n "$STUB" ]; then touch "$O/up-$1"; return 0; fi
  wc -l < "$M/mem_guard-lingspark32.log" > "$O/guard0-$1" 2>/dev/null || echo 0 > "$O/guard0-$1"
  for try in 1 2 3 4 5 6; do
    log "$1: waiting for both GPU locks (try $try)"
    wait_free || { log "$1: the locks stayed busy for 24 h"; return 1; }
    SHAPE=$1 ./start.sh >> "$O/start-$1.txt" 2>&1; rc=$?
    SERVING=$1
    [ $rc = 0 ] && { cp logs/serve-config.txt "$O/serve-config-$1.txt"; touch "$O/up-$1"; log "$1: up"; return 0; }
    [ $rc = 3 ] && { log "$1: a lock was taken in between"; continue; }
    log "$1: start.sh failed (rc $rc): $(tail -1 "$O/start-$1.txt")"; return 1
  done
  return 1
}
stop_shape() {    # SHAPE: keep both ranks' logs, ./stop.sh, then this serve's memory guard lines
  local pid
  [ -n "$STUB" ] && return 0
  docker logs lingspark32 > "$O/$1-r0.log" 2>&1
  ssh -n "$P1" "docker logs lingspark32-follow" > "$O/$1-r1.log" 2>&1
  pid=$(cat "$M/mem_guard-lingspark32.pid" 2>/dev/null)
  ./stop.sh >> "$O/stop-$1.txt" 2>&1; SERVING=""
  [ -n "$pid" ] && timeout 60 tail --pid="$pid" -f /dev/null   # the guard writes its low point as it exits
  tail -n +$(( $(cat "$O/guard0-$1") + 1 )) "$M/mem_guard-lingspark32.log" > "$O/guard-$1.log" 2>/dev/null
  ssh -n "$P1" "tail -3 $M/mem_guard-lingspark32-follow.log" > "$O/guard-$1-r1.log" 2>/dev/null
  { [ -f "$M/mem_guard.tripped" ] && echo "gx10"; ssh -n "$P1" "test -f $M/mem_guard.tripped" && echo "gx11"; } \
    > "$O/tripped-$1"
  log "$1: stopped"
}
probe() {         # OUT EXTRA_BODY: the tool-call probe, whole and streamed (agent_probe.py runs both)
  python3 "$G/gate/agent_probe.py" tools --base-url "$U" --max-tokens 8192 --extra-body "$2" --out "$O/$1.json" \
    > "$O/$1.txt" 2>&1
}

summarise() {     # every verdict from the files in $O; a missing file fails its line
  python3 - "$O" "$A8_RUNS" > "$S" <<'EOF'
import glob, json, os, re, sys
o, runs = sys.argv[1], int(sys.argv[2])
def load(n):
    try:
        return json.load(open(os.path.join(o, n)))
    except (OSError, ValueError):
        return None
def text(n):
    try:
        return open(os.path.join(o, n), errors="replace").read()
    except OSError:
        return ""
ENGINE = {"ids-unique-across-replies"}   # TensorFold's request-hash call ids (results/agent-serving.md)
def tools(n):   # (ok, note) for one agent_probe.py tools result
    j = load(n)
    if not j or "checks" not in j:
        return False, "no result"
    bad = [c["check"] for c in j["checks"] if c["level"] != "PASS"]
    other = [b for b in bad if b not in ENGINE]
    ok = sum(c["ok"] for c in j["checks"])
    note = "%d/%d" % (ok, len(j["checks"])) + (" (fails: %s)" % ", ".join(sorted(set(other))) if other else "")
    return not other, note
lines = []
# 1 agent serving
lint = (text("lint.txt").strip().splitlines() or ["no lint"])[-1]
on, on_n = tools("tools-on.json")
off, off_n = tools("tools-off.json")
cache = load("cache.json") or {}
a8 = [tools("a8-%d.json" % k) for k in range(1, runs + 1)]
a8_alive = os.path.exists(os.path.join(o, "a8-alive"))
ok1 = "LINT: PASS" in lint and on and off and cache.get("verdict") == "HEALTHY" and all(x for x, _ in a8) and a8_alive
lines.append("agent serving: %s  lint %s; tool calls thinking on %s, off %s; prompt cache %s; 8x128k: %d of %d "
             "probes at once pass%s, serve %s after. Only ids-unique-across-replies may fail: TensorFold hashes the "
             "request into the call id, engine design." % (
             "PASS" if ok1 else "FAIL", lint.split(":", 1)[-1].strip(), on_n, off_n, cache.get("verdict", "no result"),
             sum(x for x, _ in a8), runs, "".join(sorted({" " + n for x, n in a8 if not x})), "up" if a8_alive else "down"))
# 1 memory
oom = re.compile(r"out of memory|cudaErrorMemoryAllocation|OutOfMemory|TRIP:")
ok2, notes = True, []
for shape in ("1m", "8x128k"):
    g = text("guard-%s.log" % shape)
    lows = re.findall(r"lowest MemAvailable here (\d+) MiB(?:, \S+ (\d+) MiB)?", g)
    trip = text("tripped-%s" % shape).split()
    hits = [l for f in ("%s-r0.log" % shape, "%s-r1.log" % shape, "guard-%s.log" % shape)
            for l in text(f).splitlines() if oom.search(l)]
    if not lows or trip or hits or not os.path.exists(os.path.join(o, "up-%s" % shape)):
        ok2 = False
    lo0 = min((int(a) for a, _ in lows), default=None)
    lo1 = min((int(b) for _, b in lows if b), default=None)
    notes.append("%s low point gx10 %s MiB, gx11 %s MiB%s%s" % (
        shape, lo0, lo1, ", guard tripped on " + " and ".join(trip) if trip else "",
        ", %d out-of-memory line(s)" % len(hits) if hits else "" if lows else ", no guard record"))
lines.append("memory: %s  %s; trips under 4096 MiB." % ("PASS" if ok2 else "FAIL", "; ".join(notes)))
# 2 speed
rows = load("speed.json") or []
d = [r["decode_tps"] for r in rows if r.get("arm") == "mtp"]
p = [r["decode_tps"] for r in rows if r.get("arm") == "plain"]
eq = re.findall(r"arms equal: (PASS|FAIL)", text("speed.txt"))
mean = sum(d) / len(d) if d else 0.0
lines.append("speed: %s  drafted %.2f tok/s mean (%s) over %d short prompts, one stream, 512 tokens, greedy, 1M "
             "window; plain %.2f; drafted == plain %d/%d; needs >= 35." % (
             "PASS" if d and mean >= 35 else "FAIL", mean, "%.1f-%.1f" % (min(d), max(d)) if d else "no result",
             len(d), sum(p) / len(p) if p else 0.0, eq.count("PASS"), len(eq)))
# 3 GSM8K
s = load("gsm8k/gate-gsm8k.score.json") or {}
acc = 100.0 * s.get("acc", 0)
lines.append("gsm8k: %s  %s/%s correct (%.1f%%, +-%.1f), truncated %s, unparsed %s, mean %s tokens; needs >= 95.6%% "
             "(LingSpark 3.1 97.6%% on the same 500 items and settings; the Ling-3.2-flash card gives no GSM8K "
             "figure)." % ("PASS" if s.get("of") == 500 and s.get("n") == 500 and acc >= 95.6 else "FAIL",
             s.get("correct"), s.get("n"), acc, 100 * s.get("ci95", 0), s.get("truncated"), s.get("unparsed"),
             s.get("mean_tokens")))
lines.append("G7: %s" % ("PASS" if all(l.split(": ", 1)[1].startswith("PASS") for l in lines) else "FAIL"))
print("\n".join(lines))
EOF
}
finish() {
  [ -n "$SERVING" ] && stop_shape "$SERVING"
  summarise; cat "$S" >> "$O/gate.log"
  echo "$(date +%T) GATE-DONE" >> "$S"
}
trap finish EXIT
trap 'log "stopped by a signal"; exit 143' TERM INT HUP

for f in "$G/gate/template_lint.py" "$G/gate/agent_probe.py" tools/mtp_probe.py tools/q1/eval/eval_tasks.py \
         tools/q1/eval/items-gsm8k.json; do
  [ -f "$f" ] || { log "missing $f"; exit 1; }
done
log "gate: image $IMG, pack $PACK, ${STUB:+stub $STUB, }results $O"

# The image from $B to both nodes, each node's load under its GPU lock, once both locks are free (smoke.sh's copy).
if [ -z "$STUB" ]; then
  want=$(layers $B); [ -n "$want" ] || { log "FAIL: $B has no $IMG"; exit 1; }
  if [ "$(layers)" != "$want" ] || [ "$(layers $P1)" != "$want" ]; then
    log "copying $IMG from $B: waiting for both GPU locks"
    wait_free || { log "the locks stayed busy for 24 h"; exit 1; }
    [ "$(layers)" = "$want" ] || ssh -n $B "docker save $IMG" | flock -n "$L" docker load >> "$O/gate.log" 2>&1
    [ "$(layers $P1)" = "$want" ] || ssh -n $B "docker save $IMG" | ssh $P1 "flock -n $L docker load" >> "$O/gate.log" 2>&1
    [ "$(layers)" = "$want" ] && [ "$(layers $P1)" = "$want" ] || { log "FAIL: could not copy $IMG (a lock was busy?)"; exit 1; }
  fi
  log "image $IMG on both nodes"
fi

# 1M window, one stream
python3 "$G/gate/template_lint.py" "$PACK" --json "$O/lint.json" > "$O/lint.txt" 2>&1
log "template lint: $(tail -1 "$O/lint.txt")"
if start_shape 1m; then
  probe tools-on '{}' & P=$!; wait $P; log "tools, thinking on: rc $? $(tail -1 "$O/tools-on.txt")"
  probe tools-off '{"chat_template_kwargs": {"enable_thinking": false}}' & P=$!; wait $P
  log "tools, thinking off: rc $? $(tail -1 "$O/tools-off.txt")"
  python3 "$G/gate/agent_probe.py" cache --base-url "$U" --prefix-tokens 8000 --out "$O/cache.json" \
    > "$O/cache.txt" 2>&1 & P=$!; wait $P; log "prompt cache: rc $? $(tail -1 "$O/cache.txt")"
  python3 tools/mtp_probe.py "$U" "$O/speed.json" --model "$NAME" --arms mtp,plain \
    --prompts chat,code,agent,report,rust,zh --tokens 512 --docs "$R" > "$O/speed.txt" 2>&1 & P=$!; wait $P
  log "speed: rc $? $(grep -c ' mtp ' "$O/speed.txt") drafted rows"
  python3 tools/q1/eval/eval_tasks.py "$U" "$NAME" "$O/gsm8k" --tag gate --tasks gsm8k --items tools/q1/eval \
    --concurrency 1 --max-tokens 32768 --check-after 0 --limit "${EVAL_LIMIT:-0}" \
    --serve-config "$O/serve-config-1m.txt" > "$O/gsm8k.txt" 2>&1 & P=$!; wait $P
  log "gsm8k: rc $? $(tail -1 "$O/gsm8k.txt" | cut -c1-200)"
fi
[ -n "$SERVING" ] && stop_shape 1m

# Eight streams of 128K: A8_RUNS tool-call probes at once
if start_shape 8x128k; then
  pids=""
  for k in $(seq 1 "$A8_RUNS"); do
    if [ $((k % 2)) = 1 ]; then eb='{}'; else eb='{"chat_template_kwargs": {"enable_thinking": false}}'; fi
    probe "a8-$k" "$eb" & pids="$pids $!"
  done
  for p in $pids; do wait "$p"; done
  for k in $(seq 1 "$A8_RUNS"); do log "8x128k probe $k: $(tail -1 "$O/a8-$k.txt")"; done
  curl -sf -m 30 "$U/v1/models" > /dev/null && touch "$O/a8-alive"
fi
[ -n "$SERVING" ] && stop_shape 8x128k
exit 0
