#!/usr/bin/env bash
# Regenerate patches-zig/ from a TensorFold branch, then pin it in scripts/config.sh (TF_COMMIT, ZIG_TREE, TF_BRANCH).
# Pass the newest branch of the stack: a later branch carries everything below it.
#   TF_GIT=~/code/tensorfold scripts/make-patches.sh ling32-prefill
#   TF_GIT=~/code/tensorfold scripts/make-patches.sh ling32-vision     (after vision passes its tests)
# TF_GIT is a TensorFold clone that has the branch and upstream main (UPSTREAM, default origin/main). The base is the
# branch's merge-base with UPSTREAM. The series follows the branch's first-parent line with each commit's exact tree,
# so it always applies: a merge of a side branch becomes one patch, and the work from before the branch last merged
# main becomes the first patch. The script then applies the series to the base in a scratch worktree and checks that
# the result is the branch's own tree.
set -euo pipefail
cd "$(dirname "$0")/.."
RECIPE=$(pwd)
BRANCH=${1:?usage: scripts/make-patches.sh BRANCH}
TF_GIT=${TF_GIT:?set TF_GIT to a TensorFold clone that has $BRANCH}
UPSTREAM=${UPSTREAM:-origin/main}
log() { printf '[%s make-patches.sh] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { log "error: $*"; exit 1; }
g() { git -C "$TF_GIT" "$@"; }

head=$(g rev-parse --verify "$BRANCH^{commit}") || die "no branch $BRANCH in $TF_GIT"
base=$(g merge-base "$head" "$UPSTREAM") || die "$BRANCH shares no history with $UPSTREAM"
log "$BRANCH ${head:0:10} on $UPSTREAM at ${base:0:10}"

# the first-parent line from the base to the head; stop at the commit that brought the base in
chain=() c=$head
while [[ $c != "$base" ]]; do
  chain=("$c" "${chain[@]}")
  p=$(g rev-parse "$c^1")
  g merge-base --is-ancestor "$base" "$p" || break
  c=$p
done

# one new commit per line entry, each with that entry's tree, author and message
prev=$base n=0
for c in "${chain[@]}"; do
  n=$((n + 1))
  subj=$(g log -1 --format=%s "$c")
  if (( n == 1 )) && ! g merge-base --is-ancestor "$base" "$(g rev-parse "$c^1")"; then
    count=$(g rev-list --no-merges --count "$c" "^$base")
    msg=$(printf 'ling: the branch up to its merge of main, as one patch\n\n%s commits:\n%s\n' "$count" \
      "$(g log --no-merges --reverse --format='- %s' "$c" "^$base")")
  elif [[ $(g rev-list --parents -n1 "$c" | wc -w) -gt 2 ]]; then
    side=$(g rev-parse "$c^2")
    msg=$(printf '%s\n\n%s\n' "$subj" "$(g log --no-merges --reverse --format='- %s' "$side" "^$(g rev-parse "$c^1")")")
  else
    msg=$(g log -1 --format=%B "$c")
  fi
  IFS=$'\x1f' read -r an ae ad < <(g log -1 --format='%an%x1f%ae%x1f%ad' --date=raw "$c")
  prev=$(GIT_AUTHOR_NAME="$an" GIT_AUTHOR_EMAIL="$ae" GIT_AUTHOR_DATE="$ad" GIT_COMMITTER_NAME="$an" \
         GIT_COMMITTER_EMAIL="$ae" GIT_COMMITTER_DATE="$ad" g commit-tree "$c^{tree}" -p "$prev" -m "$msg")
done
tree=$(g rev-parse "$head^{tree}")
[[ $(g rev-parse "$prev^{tree}") == "$tree" ]] || die "the line does not end at $BRANCH's tree"

rm -f "$RECIPE"/patches-zig/*.patch
mkdir -p "$RECIPE/patches-zig"
g format-patch -q --no-signature --zero-commit -o "$RECIPE/patches-zig" "$base..$prev"
log "$(ls "$RECIPE"/patches-zig/*.patch | wc -l) patches in patches-zig/"

# check: the series on the base gives the branch's tree
wt=$(mktemp -d)
g worktree add -q --detach "$wt" "$base"
(cd "$wt" && GIT_COMMITTER_NAME=recipe GIT_COMMITTER_EMAIL=recipe@localhost git am -q "$RECIPE"/patches-zig/*.patch) \
  || { g worktree remove --force "$wt"; die "patches-zig/ does not apply to ${base:0:10}"; }
got=$(git -C "$wt" rev-parse HEAD^{tree})
g worktree remove --force "$wt"
[[ $got == "$tree" ]] || die "patched tree $got, $BRANCH has $tree"

sed -i -e "s/^TF_COMMIT=\"[0-9a-f]*\"/TF_COMMIT=\"$base\"/" -e "s/^ZIG_TREE=\"[0-9a-f]*\"/ZIG_TREE=\"$tree\"/" \
  -e "s/^TF_BRANCH=\"[^\"]*\"/TF_BRANCH=\"$BRANCH ${head:0:10}\"/" scripts/config.sh
log "pinned TF_COMMIT ${base:0:12}, ZIG_TREE ${tree:0:12} in scripts/config.sh"
