#!/usr/bin/env bash
# Build the engine image on this node, CPU only: clone TensorFold to TF_SRC, check out TF_COMMIT, apply
# patches-zig/, refuse a tree that is not ZIG_TREE, build FFmpeg into FFMPEG_PREFIX if it is not there (inside Docker,
# with the tree's tools/zig/build_ffmpeg.sh), then compile it all into IMAGE on BASE_IMAGE (docker/Dockerfile.build).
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

# 2. FFmpeg for video input: static and decode-only, built in a container on BASE_IMAGE, never on the host
ff=$(sed -n 's/^version=//p' tools/zig/build_ffmpeg.sh)
if [[ ! -f "$FFMPEG_PREFIX/lib/libavcodec.a" ]]; then
  log "building FFmpeg $ff into $FFMPEG_PREFIX (about 5 min)"
  mkdir -p "$FFMPEG_PREFIX"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --memory "$BUILD_MEM" --cpus "$BUILD_JOBS" \
    -v "$FFMPEG_PREFIX:/ffmpeg" -v "$TF_SRC:/src:ro" --entrypoint bash "$BASE_IMAGE" \
    -c '/src/tools/zig/build_ffmpeg.sh /ffmpeg' >/dev/null || die "could not build FFmpeg into $FFMPEG_PREFIX"
fi
[[ -f "$FFMPEG_PREFIX/src/ffmpeg-$ff/COPYING.LGPLv2.1" ]] || die "$FFMPEG_PREFIX holds no FFmpeg $ff source"

# 3. the image: the patched source and FFmpeg as the build context, compiled inside the build
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/tensorfold" "$ctx/ffmpeg/lib" "$ctx/ffmpeg/licence"
git archive HEAD | tar -x -C "$ctx/tensorfold"
cp -r "$FFMPEG_PREFIX/include" "$ctx/ffmpeg/"
cp "$FFMPEG_PREFIX"/lib/*.a "$FFMPEG_PREFIX/lib/tfvideo-encoders.txt" "$ctx/ffmpeg/lib/"
cp "$FFMPEG_PREFIX/src/ffmpeg-$ff"/{COPYING.LGPLv2.1,LICENSE.md} "$RECIPE/NOTICE" "$ctx/ffmpeg/licence/"
cp "$RECIPE/docker/Dockerfile.build" "$ctx/"
log "building $IMAGE on $BASE_IMAGE ($BUILD_JOBS jobs, memory cap $BUILD_MEM; about 30 min)"
DOCKER_BUILDKIT=0 docker build -q --memory "$BUILD_MEM" --memory-swap "$BUILD_MEM" \
  --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg ZIG_TREE="$tree" --build-arg BUILD_JOBS="$BUILD_JOBS" \
  -t "$IMAGE" -f "$ctx/Dockerfile.build" "$ctx" >/dev/null || die "could not build $IMAGE"
got=$(docker run --rm --entrypoint cat "$IMAGE" /opt/tensorfold/TREE)
[[ "$got" == "$ZIG_TREE" ]] || die "$IMAGE carries tree $got, expected $ZIG_TREE"
docker run --rm --entrypoint test "$IMAGE" -f /opt/tensorfold/native/lib/libtfvideo.so || die "$IMAGE has no video library"
log "built $IMAGE: tensorfold-native sha256 $(docker run --rm --entrypoint grep "$IMAGE" native/bin /opt/tensorfold/SHA256SUMS | cut -c1-16)"
