#!/usr/bin/env bash
# Get both nodes ready to serve: build the engine image here (scripts/build-image.sh), copy it to the worker over the
# CX7 link and compare their layers, and check the pack is on both nodes. Run on the head (rank 0).
#   scripts/prepare.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
need_hosts WORKER
scripts/build-image.sh
layers() { docker image inspect -f '{{json .RootFS.Layers}}' "$IMAGE"; }
if [[ "$(ssh "$WORKER" "docker image inspect -f '{{json .RootFS.Layers}}' '$IMAGE'" 2>/dev/null </dev/null)" != "$(layers)" ]]; then
  log "copying $IMAGE to $WORKER"
  docker save "$IMAGE" | ssh "$WORKER" docker load >/dev/null || die "could not copy $IMAGE to $WORKER"
  [[ "$(ssh "$WORKER" "docker image inspect -f '{{json .RootFS.Layers}}' '$IMAGE'" </dev/null)" == "$(layers)" ]] \
    || die "the worker's $IMAGE has other layers"
fi
for n in local "$WORKER"; do
  cmd="ls '$PACK_DIR' 2>/dev/null | wc -l"
  got=$([[ $n == local ]] && bash -c "$cmd" || ssh "$WORKER" "$cmd" </dev/null)
  (( got >= PACK_FILES )) || die "$n has $got of $PACK_FILES pack files in $PACK_DIR: scripts/fetch_pack.sh"
done
log "ready: $IMAGE and the pack on both nodes, then ./start.sh"
