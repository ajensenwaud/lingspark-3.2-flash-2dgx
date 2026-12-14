#!/bin/bash
# smoke.sh (gx10, from ~/ling32-recipe): the recipe end to end on both Sparks, SHAPE=1m then SHAPE=8x128k. First the
# engine image comes from nv01 (built there) to gx10 and gx11, once both GPU locks are free. Then for each
# shape: wait until the GPU lock (~/ling32/locks/gpu.lock) is free on gx10 and gx11 at the same moment, ./start.sh,
# one chat request whose short reply must name Paris, then ./stop.sh. Log ~/ling32-recipe/smoke.out; the last two
# lines are the verdict and SMOKE-DONE.
#   setsid nohup ~/ling32-recipe/smoke.sh > /dev/null 2>&1 < /dev/null &
set -u
R=$HOME/ling32-recipe; O=$R/smoke.out; P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock
cd "$R" || exit 1
log() { echo "$(date +%T) $*" | tee -a "$O"; }
trap 'echo "$(date +%T) SMOKE-DONE" >> "$O"' EXIT
both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }
ask() {   # one request, thinking off, greedy; prints the reply's text
  curl -sS -m 900 http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "Ling-3.2-flash", "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
         "max_tokens": 1024, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}' \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"].strip()[:200])'
}
IMG=$(source scripts/config.sh; echo "$IMAGE"); B=nv01   # the image is built on $B (scripts/build-image.sh)
log "smoke: image $IMG"
# The image from $B to both nodes, each node's load under its GPU lock, once both locks are free. Skipped on a node
# that already has the same layers.
layers() { if [ -n "${1:-}" ]; then ssh -n "$1" "docker image inspect -f '{{json .RootFS.Layers}}' $IMG" 2>/dev/null
  else docker image inspect -f '{{json .RootFS.Layers}}' "$IMG" 2>/dev/null; fi; }
want=$(layers $B); [ -n "$want" ] || { log "FAIL: $B has no $IMG"; exit 1; }
if [ "$(layers)" != "$want" ] || [ "$(layers $P1)" != "$want" ]; then
  log "copying $IMG from $B: waiting for both GPU locks"
  for i in $(seq 1 1440); do both_free && break; sleep 60; done
  [ "$(layers)" = "$want" ] || ssh -n $B "docker save $IMG" | flock -n "$L" docker load >> "$O" 2>&1
  [ "$(layers $P1)" = "$want" ] || ssh -n $B "docker save $IMG" | ssh $P1 "flock -n $L docker load" >> "$O" 2>&1
  for i in 1 2 3 4 5 6; do [ "$(layers)" = "$want" ] && [ "$(layers $P1)" = "$want" ] && break; sleep 30; done
  [ "$(layers)" = "$want" ] && [ "$(layers $P1)" = "$want" ] || { log "FAIL: could not copy $IMG (a lock was busy?)"; exit 1; }
fi
log "image $IMG on both nodes"
fail=0
for shape in 1m 8x128k; do
  up=0
  for try in 1 2 3 4 5 6; do
    log "$shape: waiting for both GPU locks (try $try)"
    for i in $(seq 1 1440); do both_free && break; sleep 60; done   # up to 24 h
    SHAPE=$shape ./start.sh >> "$O" 2>&1; rc=$?
    [ $rc = 0 ] && { up=1; break; }
    [ $rc = 3 ] && { log "$shape: a lock was taken in between"; continue; }
    log "$shape: start.sh failed (rc $rc)"; break
  done
  if [ $up = 1 ]; then
    reply=$(ask 2>&1)
    log "$shape reply: $reply"
    if grep -qi paris <<< "$reply"; then log "$shape PASS"; else log "$shape FAIL: the reply does not name Paris"; fail=1; fi
  else
    log "$shape FAIL: the serve did not start"; fail=1
  fi
  ./stop.sh >> "$O" 2>&1
  log "$shape stopped: $(docker ps -a --format '{{.Names}}' | grep -c '^lingspark32$') container(s) left here"
done
log "verdict: $([ $fail = 0 ] && echo PASS || echo FAIL)"
