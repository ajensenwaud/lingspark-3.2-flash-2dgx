#!/usr/bin/env bash
# Build the engine image on this node, CPU only: clone TensorFold to TF_SRC, check out TF_COMMIT, apply
# patches-zig/, refuse a tree that is not ZIG_TREE, then compile it into IMAGE on BASE_IMAGE (docker/Dockerfile.build).
#   scripts/build-image.sh                                 # BUILD_JOBS=16, BUILD_MEM=48g
#   BUILD_JOBS=4 BUILD_MEM=8g scripts/build-image.sh       # beside a running serve
# scripts/prepare.sh runs this, then copies the image to the worker.
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE=$(pwd)
source scripts/config.sh
docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || die "base image $BASE_IMAGE is not on this node"
if docker image inspect "$IMAGE" >/dev/null 2>&1; then log "$IMAGE exists"; exit 0; fi
# Beside a running serve, keep at least 8 GiB more free than the build may take
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
(( avail >= ${BUILD_MEM%g} + 8 )) || die "MemAvailable is $avail GiB; BUILD_MEM=$BUILD_MEM needs $(( ${BUILD_MEM%g} + 8 ))"

# 1. the source: TensorFold at the pinned commit, the patches on a fresh branch, the tree checked
if [[ ! -d "$TF_SRC/.git" ]]; then
  log "cloning TensorFold into $TF_SRC"
  mkdir -p "$(dirname "$TF_SRC")"
  git clone -q "$TF_REPO" "$TF_SRC"
fi
cd "$TF_SRC"
[[ -d .git/rebase-apply ]] && git am --abort
if ! git cat-file -e "$TF_COMMIT^{commit}" 2>/dev/null; then
  git fetch -q origin || die "could not fetch $TF_REPO"
  git cat-file -e "$TF_COMMIT^{commit}" 2>/dev/null || die "$TF_REPO has no commit $TF_COMMIT"
fi
git checkout -q -f -B lingspark32 "$TF_COMMIT"
log "applying $(ls "$RECIPE"/patches-zig/*.patch | wc -l) patches to ${TF_COMMIT:0:12}"
GIT_COMMITTER_NAME=recipe GIT_COMMITTER_EMAIL=recipe@localhost git am -q "$RECIPE"/patches-zig/*.patch \
  || { git am --abort; die "patches-zig/ did not apply"; }
tree=$(git rev-parse HEAD^{tree})
[[ "$tree" == "$ZIG_TREE" ]] || die "patched tree is $tree, scripts/config.sh pins $ZIG_TREE"
log "tree $tree"

# 2. the image: the patched source as the build context, compiled inside the build
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
mkdir "$ctx/tensorfold"
git archive HEAD | tar -x -C "$ctx/tensorfold"
cp "$RECIPE/docker/Dockerfile.build" "$ctx/"
log "building $IMAGE on $BASE_IMAGE ($BUILD_JOBS jobs, memory cap $BUILD_MEM; about 30 min)"
DOCKER_BUILDKIT=0 docker build -q --memory "$BUILD_MEM" --memory-swap "$BUILD_MEM" \
  --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg ZIG_TREE="$tree" --build-arg BUILD_JOBS="$BUILD_JOBS" \
  -t "$IMAGE" -f "$ctx/Dockerfile.build" "$ctx" >/dev/null || die "could not build $IMAGE"
got=$(docker run --rm --entrypoint cat "$IMAGE" /opt/tensorfold/TREE)
[[ "$got" == "$ZIG_TREE" ]] || die "$IMAGE carries tree $got, expected $ZIG_TREE"
log "built $IMAGE: tensorfold-native sha256 $(docker run --rm --entrypoint grep "$IMAGE" native/bin /opt/tensorfold/SHA256SUMS | cut -c1-16)"
