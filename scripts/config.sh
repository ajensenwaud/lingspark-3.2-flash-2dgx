# LingSpark 3.2 (Ling-3.2-flash on two DGX Sparks via TensorFold's Zig engine): shared settings. Override any of them
# in scripts/local.sh (gitignored; start from scripts/local.sh.example). It is read first, so the shape below sees it.
# shellcheck disable=SC2034

if [[ -f "$(dirname "${BASH_SOURCE[0]}")/local.sh" ]]; then
  source "$(dirname "${BASH_SOURCE[0]}")/local.sh"
fi

# --- nodes -------------------------------------------------------------------------------------------------------
# No defaults: set these in scripts/local.sh. Scripts that reach the other node call need_hosts (below).
HEAD="${HEAD:-}"                              # rank 0 (serves the API), e.g. spark-a
WORKER="${WORKER:-}"                          # rank 1 as ssh reaches it over the CX7 link, e.g. user@192.0.2.2
MASTER="${MASTER:-}"                          # rank 0's CX7 address (rendezvous + NCCL), e.g. 192.0.2.1
MODELS_ROOT="${MODELS_ROOT:-$HOME/ling32}"    # state, locks, the engine source; the same path on both nodes

# --- engine (scripts/build-image.sh) -----------------------------------------------------------------------------
# TensorFold main at TF_COMMIT plus patches-zig/ (the Ling family for Ling-3.2: TFQ6 packs, two ranks, YaRN to 1M,
# MTP drafts). ZIG_TREE is the git tree the patches give on TF_COMMIT; commit hashes depend on who applies them,
# trees do not. scripts/make-patches.sh writes all three from a branch; do not edit them by hand.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold}"
TF_COMMIT="ac51fc065e699532d6b3dffc13096bd1ad6d5899"   # main, 9 Dec 2026
ZIG_TREE="401e05f0379fa0954bfefcce3d6e1de84988156a"    # TF_COMMIT + patches-zig/
TF_BRANCH="ling32-release 4c4145107b"                 # where patches-zig/ came from (for the record)
TF_SRC="${TF_SRC:-$MODELS_ROOT/engine/tensorfold}"    # the clone build-image.sh patches
# The image: TensorFold built at ZIG_TREE on BASE_IMAGE (CUDA 13.3, Zig 0.17.0, the JPEG and WebP decoders), with
# the video library over a static, decode-only FFmpeg. build-image.sh builds FFmpeg into FFMPEG_PREFIX, inside
# Docker, when it is not there yet.
BASE_IMAGE="${BASE_IMAGE:-qwen4spark-zig:0.17.0}"
IMAGE="${IMAGE:-lingspark32:${ZIG_TREE:0:12}-video}"
FFMPEG_PREFIX="${FFMPEG_PREFIX:-$MODELS_ROOT/ffmpeg}"
BUILD_MEM="${BUILD_MEM:-48g}"                         # the build's memory cap
BUILD_JOBS="${BUILD_JOBS:-16}"

# --- the pack (scripts/fetch_pack.sh) ----------------------------------------------------------------------------
# Our TFQ6 pack with the fine-tuned MTP layer: 82 files plus vision/, 174 GB. Not published yet: PACK_REPO and
# PACK_REV are placeholders until it is.
PACK_NAME="${PACK_NAME:-Ling-3.2-flash-TFQ6-xt-mtpft}"
PACK_REPO="${PACK_REPO:-ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw}"   # Hugging Face
PACK_REV="${PACK_REV:-}"                              # TODO: its commit sha, once the upload is final
PACK_FILES=82                                         # top-level files in the pack (fetch_pack.sh checks)
PACK_GB=174
PACK_DIR="${PACK_DIR:-$MODELS_ROOT/packs/$PACK_NAME}" # the same path on both nodes

# --- serving (./start.sh, ./stop.sh) -----------------------------------------------------------------------------
SERVED_NAME="${SERVED_NAME:-Ling-3.2-flash}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"                                  # API port
TP_PORT="${TP_PORT:-29701}"                           # rank rendezvous on MASTER; the next port carries the liveness lines
# SHAPE picks context and streams. 1m: one stream with the full 1,048,576-token window (YaRN turns on by itself past
# the native 262,144). 8x128k: eight streams of 131,072 tokens each, for parallel agents.
SHAPE="${SHAPE:-1m}"
case "$SHAPE" in
  1m)     CONTEXT="${CONTEXT:-1048576}"; PARALLEL="${PARALLEL:-1}"; VISION_RESERVE_GIB="${VISION_RESERVE_GIB:-1}" ;;
  8x128k) CONTEXT="${CONTEXT:-131072}";  PARALLEL="${PARALLEL:-8}"; VISION_RESERVE_GIB="${VISION_RESERVE_GIB:-0}" ;;
  *) echo "SHAPE must be 1m or 8x128k, not $SHAPE" >&2; exit 2 ;;
esac
MAX_TOKENS="${MAX_TOKENS:-32768}"                     # reply budget when a request leaves max_tokens out
SAMPLING_ARGS="${SAMPLING_ARGS:-}"                    # empty: the pack's generation_config.json
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-6}"         # memory the engine leaves free on each node
# With --vision, rank 0 leaves VISION_RESERVE_GIB more free (set by SHAPE above: 1 at 1m, 0 at 8x128k). The engine in
# this image does not count two things the vision tower takes there: the kernels cuBLASLt loads on first use (about
# 0.3 GiB) and the largest request's pixels (0.5 GiB). At 1m the margin over the memory guard is only 2 GiB, so the
# extra GiB comes out of rank 0's prompt cache instead (results/s13-vision-memory.md). Set it to 0 once the image
# carries TensorFold branch ling32-vmem, which counts both.
# The release settings. MTP_DRAFTS: tokens the MTP layer drafts a round (0 turns drafting off). GRAPHS: CUDA graphs.
MTP_DRAFTS="${MTP_DRAFTS:-2}"
GRAPHS="${GRAPHS:-1}"
# TF_LING_MULTI=draft drafts for every stream of a shared round in one MTP pass (several streams only).
LING_ENV="${LING_ENV:--e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off -e TF_LING_MULTI=draft}"
# Several streams: shared rounds as CUDA graphs, one draft a stream from 4 busy streams, the pair rows kernel
# (results/m5-graphs.md: all replies equal the build without them).
LING_ENV="$LING_ENV -e TF_LING_MULTI_GRAPHS=on -e TF_LING_MTP_DRAFTS_BUSY=4 -e TF_LING_PAIR_ROWS=on"
# Many agents: a kept prompt's rows stay in its slot, and decode gets half the time beside a long prompt read
# (results/m2-agents8.md: replies equal the copy arm, 8 of 8 kept prompts reused).
LING_ENV="$LING_ENV -e TF_LING_KEEP_ROWS=slot"
# Extra serve flags for both ranks. --vision loads the vision tower for picture and video input.
SERVE_FLAGS="${SERVE_FLAGS:---vision --decode-share 0.5}"
ZIG_ENV="${ZIG_ENV:-}"                                # extra "-e NAME=value ..." for both ranks
CONTAINER="${CONTAINER:-lingspark32}"                 # rank 1: $CONTAINER-follow on the worker
GPU_LOCK="${GPU_LOCK:-$MODELS_ROOT/locks/gpu.lock}"   # flock'd by each rank for its container's life
RANK_SECRET="${RANK_SECRET:-$MODELS_ROOT/secret/rank.secret}" # the key the two ranks prove to each other; start.sh makes it
# Memory guard: both ranks are removed when either node's MemAvailable falls under GUARD_MIB, or the worker misses
# GUARD_MISS reads in a row.
GUARD_MIB="${GUARD_MIB:-4096}"
GUARD_MISS="${GUARD_MISS:-3}"
# NCCL over the CX7 link: set in scripts/local.sh (interface, RoCE HCA, GID index).
NCCL_IFNAME="${NCCL_IFNAME:-}"
NCCL_HCA="${NCCL_HCA:-}"
NCCL_GID="${NCCL_GID:-3}"
WORKER_IFNAME="${WORKER_IFNAME:-}"                    # the worker's own interface and HCA, when its port differs
WORKER_HCA="${WORKER_HCA:-}"

# --- helpers -----------------------------------------------------------------------------------------------------
log() { printf '[%s %s] %s\n' "$(date +%H:%M:%S)" "$(basename "$0")" "$*" >&2; }
die() { log "error: $*"; exit 1; }
need_hosts() { local v; for v in "$@"; do [[ -n "${!v}" ]] || die "$v is empty: set it in scripts/local.sh (copy scripts/local.sh.example)"; done; }
