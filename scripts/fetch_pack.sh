#!/usr/bin/env bash
# Download the pack from Hugging Face to PACK_DIR on the head, pinned to PACK_REV, with curl only
# (scripts/fetch_hf_pinned.sh checks every file's size and every large file's sha256), then copy it to the worker over
# the CX7 link. About 174 GB. Resumable: run it again after an interruption.
#   scripts/fetch_pack.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
need_hosts WORKER
[[ "$PACK_REPO" != __PACK_REPO__ ]] || die "the pack is not published yet: PACK_REPO in scripts/config.sh is a placeholder"
[[ "$PACK_REV" =~ ^[0-9a-f]{40}$ ]] || die "PACK_REV is not a pinned revision in scripts/config.sh"

log "$PACK_REPO @ ${PACK_REV:0:12} -> $PACK_DIR (about $PACK_GB GB)"
for pass in 1 2 3; do   # a file that fails its check is fetched again on the next pass
  scripts/fetch_hf_pinned.sh "$PACK_REPO" "$PACK_REV" "$PACK_DIR" && break
  [[ $pass == 3 ]] && die "the download did not complete: run scripts/fetch_pack.sh again"
done
log "copying to $WORKER over the CX7 link"
ssh "$WORKER" "mkdir -p '$PACK_DIR'" </dev/null
rsync -a --delete --exclude '.tree.json' --exclude '.list' "$PACK_DIR/" "$WORKER:$PACK_DIR/"
log "pack ready on both nodes: scripts/prepare.sh, then ./start.sh"
