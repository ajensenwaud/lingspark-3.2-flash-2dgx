#!/usr/bin/env bash
# Stop Ling-3.2-flash on both Sparks, keeping both ranks' logs in logs/. Removing a rank's container ends its docker
# run, which releases that node's GPU lock; the memory guards exit on their own once their container is gone.
#   ./stop.sh
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh
need_hosts WORKER
mkdir -p logs
ts=$(date +%Y%m%d-%H%M%S)
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  docker logs "$CONTAINER" > "logs/$CONTAINER-$ts.log" 2>&1 || true
  timeout 60 docker rm -f "$CONTAINER" >/dev/null 2>&1 && log "stopped rank 0 (log logs/$CONTAINER-$ts.log)"
fi
if ssh "$WORKER" "docker ps -a --format '{{.Names}}'" </dev/null | grep -qx "$CONTAINER-follow"; then
  ssh "$WORKER" "docker logs $CONTAINER-follow" </dev/null > "logs/$CONTAINER-follow-$ts.log" 2>&1 || true
  ssh "$WORKER" "timeout 60 docker rm -f $CONTAINER-follow >/dev/null 2>&1" </dev/null \
    && log "stopped rank 1 on $WORKER (log logs/$CONTAINER-follow-$ts.log)"
fi
log "stopped"
