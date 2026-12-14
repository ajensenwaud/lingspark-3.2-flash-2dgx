#!/usr/bin/env bash
# Start Ling-3.2-flash on TensorFold's Zig engine across both Sparks: rank 1 on the worker, then rank 0 here, which
# serves the OpenAI-compatible API on :$PORT. The image ($IMAGE, scripts/prepare.sh) and the pack ($PACK_DIR) are on
# both nodes. Waits for /v1/models, then sends one warm-up chat.
#   ./start.sh                     SHAPE=1m: one stream with 1,048,576 tokens of context (YaRN past 262,144)
#   SHAPE=8x128k ./start.sh        eight streams of 131,072 tokens each
#   DRY_RUN=1 ./start.sh           print both ranks' docker run and stop
#   ./start.sh restart             ./stop.sh first (saves both ranks' logs), then start
# Each rank holds $GPU_LOCK (flock) on its node for its container's life; a busy lock on either node refuses the start
# (exit 3). Other settings: scripts/config.sh.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh
need_hosts HEAD WORKER MASTER NCCL_IFNAME NCCL_HCA

[[ "${1:-}" == restart ]] && ./stop.sh
SERVE_ARGS="serve /model --host $HOST --port $PORT --name $SERVED_NAME --context $CONTEXT --parallel $PARALLEL"
SERVE_ARGS="$SERVE_ARGS --max-tokens $MAX_TOKENS $SAMPLING_ARGS $SERVE_FLAGS"
rank_args() {   # RANK: docker run arguments for one rank
  local ifname=$NCCL_IFNAME hca=$NCCL_HCA name=$CONTAINER reserve=$MEMORY_RESERVE_GIB
  [[ $1 == 1 ]] && ifname=${WORKER_IFNAME:-$NCCL_IFNAME} hca=${WORKER_HCA:-$NCCL_HCA} name=$CONTAINER-follow
  # rank 0 holds the vision tower: it leaves VISION_RESERVE_GIB more free (scripts/config.sh)
  [[ $1 == 0 && " $SERVE_FLAGS " == *" --vision "* ]] && reserve=$((MEMORY_RESERVE_GIB + VISION_RESERVE_GIB))
  echo "--name $name --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1" \
       "--user $(id -u):$(id -g) -e HOME=/tmp" \
       "-e TF_LING_RANK=$1 -e TF_LING_WORLD=2 -e NCCL_COMM_ID=$MASTER:$TP_PORT -e TF_RANK_SECRET_FILE=/secret/rank.secret" \
       "-e NCCL_SOCKET_IFNAME=$ifname -e NCCL_IB_HCA=$hca -e NCCL_IB_GID_INDEX=$NCCL_GID" \
       "-e TENSORFOLD_MEMORY_RESERVE_GIB=$reserve -e TF_LING_MTP_DRAFTS=$MTP_DRAFTS -e TF_LING_GRAPHS=$GRAPHS" \
       "$LING_ENV $ZIG_ENV -v $PACK_DIR:/model:ro -v $(dirname "$RANK_SECRET"):/secret:ro $IMAGE $SERVE_ARGS"
}
if [[ -n "${DRY_RUN:-}" ]]; then
  echo "# SHAPE=$SHAPE: context $CONTEXT x $PARALLEL stream(s)"
  echo "rank 1 ($WORKER): docker run $(rank_args 1)"
  echo "rank 0 ($HEAD): docker run $(rank_args 0)"
  exit 0
fi

docker image inspect "$IMAGE" >/dev/null 2>&1 || die "no image $IMAGE: scripts/prepare.sh"
ls "$PACK_DIR/config.json" >/dev/null 2>&1 || die "no pack at $PACK_DIR: scripts/fetch_pack.sh"
ssh "$WORKER" "docker image inspect '$IMAGE' >/dev/null 2>&1 && test -f '$PACK_DIR/config.json'" </dev/null \
  || die "the worker ($WORKER) lacks $IMAGE or the pack: scripts/prepare.sh"
docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER" && die "$CONTAINER exists: ./stop.sh first (or ./start.sh restart)"
ss -ltn "( sport = :$PORT )" | grep -q LISTEN && die "port $PORT is taken"

# Both locks free now, or refuse. The ranks take them for real below; a job that slips in between makes a rank fail.
lock_free="mkdir -p '$(dirname "$GPU_LOCK")' && flock -n '$GPU_LOCK' true"
bash -c "$lock_free" || { log "$HEAD is busy: $GPU_LOCK is held"; exit 3; }
ssh "$WORKER" "$lock_free" </dev/null || { log "$WORKER is busy: $GPU_LOCK is held"; exit 3; }

# The rank key: made once here, owner-only, the same file on both nodes
if [[ ! -s "$RANK_SECRET" ]]; then
  mkdir -p "$(dirname "$RANK_SECRET")"
  ( umask 077; head -c 32 /dev/urandom | base64 > "$RANK_SECRET" )
fi
ssh "$WORKER" "mkdir -p '$(dirname "$RANK_SECRET")' && umask 077 && cat > '$RANK_SECRET' && chmod 600 '$RANK_SECRET'" \
  < "$RANK_SECRET" || die "could not copy the rank key to the worker"
ssh "$WORKER" "mkdir -p '$MODELS_ROOT/bin' && cat > '$MODELS_ROOT/bin/mem_guard.sh' && chmod +x '$MODELS_ROOT/bin/mem_guard.sh'" \
  < scripts/mem_guard.sh || die "could not copy the memory guard to the worker"
rm -f "$MODELS_ROOT/mem_guard.tripped"; ssh "$WORKER" "rm -f '$MODELS_ROOT/mem_guard.tripped'" </dev/null

mkdir -p logs
log "SHAPE=$SHAPE: context $CONTEXT, $PARALLEL stream(s); rank 1 on $WORKER"
# shellcheck disable=SC2029
ssh "$WORKER" "setsid nohup flock -n '$GPU_LOCK' docker run $(rank_args 1) > '$MODELS_ROOT/$CONTAINER-follow.run' 2>&1 < /dev/null &
  GUARD_MIB=$GUARD_MIB GUARD_DIR='$MODELS_ROOT' setsid nohup '$MODELS_ROOT/bin/mem_guard.sh' $CONTAINER-follow > /dev/null 2>&1 < /dev/null &" \
  </dev/null || die "rank 1 did not start on $WORKER"
log "rank 0 here, :$PORT"
# shellcheck disable=SC2046
setsid nohup flock -n "$GPU_LOCK" docker run $(rank_args 0) > "$MODELS_ROOT/$CONTAINER.run" 2>&1 < /dev/null &
GUARD_MIB=$GUARD_MIB GUARD_MISS=$GUARD_MISS GUARD_DIR=$MODELS_ROOT setsid nohup scripts/mem_guard.sh "$CONTAINER" \
  "$WORKER" "$CONTAINER-follow" > /dev/null 2>&1 < /dev/null &
{ echo "# $(date -Is) SHAPE=$SHAPE ./start.sh"; echo "image $IMAGE (tree $ZIG_TREE)"; echo "pack $PACK_DIR"
  echo "rank 1 docker run $(rank_args 1)"; echo "rank 0 docker run $(rank_args 0)"; } > logs/serve-config.txt

log "loading (about 4 min): docker logs -f $CONTAINER"
miss=0
for i in $(seq 1 240); do
  if curl -fsS -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    log "up after $((i * 5)) s"
    t0=$(date +%s.%N)
    out=$(curl -sS -m 900 -w '\n%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\": \"$SERVED_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in five words.\"}],
           \"max_tokens\": 1024, \"seed\": 1, \"chat_template_kwargs\": {\"enable_thinking\": false}}") \
      || die "warm-up request failed: docker logs $CONTAINER"
    code=$(tail -1 <<< "$out")
    [[ "$code" == 200 ]] || die "warm-up chat returned HTTP $code: $(head -c 300 <<< "$out")"
    log "warm-up: HTTP $code in $(python3 -c "print(round($(date +%s.%N) - $t0, 1))") s"
    log "serving $SERVED_NAME ($SHAPE) at http://$HEAD:$PORT/v1"
    exit 0
  fi
  [[ -f "$MODELS_ROOT/mem_guard.tripped" ]] && die "the memory guard removed the serve: $(tail -3 "$MODELS_ROOT/mem_guard-$CONTAINER.log" 2>/dev/null)"
  if (( i > 6 )) && ! docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -q true; then
    tail -5 "$MODELS_ROOT/$CONTAINER.run"; docker logs --tail 30 "$CONTAINER" 2>&1 || true; ./stop.sh; die "rank 0 exited"
  fi
  if (( i % 6 == 0 )); then
    # Two missed reads in a row, 30 s apart: one ssh hiccup on a busy worker is not an exit.
    if ssh "$WORKER" "docker inspect -f '{{.State.Running}}' $CONTAINER-follow 2>/dev/null" </dev/null | grep -q true; then
      miss=0
    elif (( ++miss >= 2 )); then
      ssh "$WORKER" "tail -5 '$MODELS_ROOT/$CONTAINER-follow.run'; docker logs --tail 30 $CONTAINER-follow" </dev/null || true
      ./stop.sh; die "rank 1 exited"
    fi
  fi
  sleep 5
done
die "not up after 20 min: docker logs $CONTAINER"
