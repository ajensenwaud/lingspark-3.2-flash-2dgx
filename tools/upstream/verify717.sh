#!/usr/bin/env bash
# Local lint of re-cut heads: lean findings, zig fmt and ast-check on each PR's own Zig files, Zig lines. No build.
# usage: verify717.sh <repo> <base> <head7> ... <head17>   (heads in order; worktree in $TMPDIR/vt)
set -u
repo=$1; base=$2; shift 2
wt=${TMPDIR:-/tmp}/vt
[ -d "$wt" ] || git -C "$repo" worktree add --detach "$wt" "$base" >/dev/null 2>&1
prev=$base; n=7
for h in "$@"; do
  git -C "$wt" checkout -q --detach "$h"
  files=$(git -C "$wt" diff --name-only --diff-filter=AM "$prev" "$h" -- '*.zig')
  zl=$(git -C "$wt" diff --numstat "$prev" "$h" -- '*.zig' ':!*.json' | awk '{s+=$1+$2} END {print s+0}')
  cl=$(git -C "$wt" diff --numstat "$prev" "$h" -- '*.cu' '*.cuh' | awk '{s+=$1+$2} END {print s+0}')
  lean=$(cd "$wt" && python3 tools/zig/lean_check.py 2>&1 | tail -1)
  newl=$(cd "$wt" && python3 tools/zig/lean_check.py 2>&1 | grep -E "families/ling|moe_glue|tfq6|mla|ling_|vision|server/ling" | tr '\n' ' ')
  fmt=$(cd "$wt" && zig fmt --check $files 2>&1 | tr '\n' ' ')
  ast=$(cd "$wt" && for f in $files; do zig ast-check "$f" >/dev/null 2>&1 || echo "$f"; done | tr '\n' ' ')
  big=$(cd "$wt" && for f in $files; do l=$(wc -l < "$f"); [ "$l" -gt 600 ] && echo "$f:$l"; done | tr '\n' ' ')
  echo "PR$n ${h:0:10} zig=$zl cuda=$cl lean=[$lean] fmt=[$fmt] ast=[$ast] over600=[$big]"
  [ -n "$newl" ] && echo "   lean ling: $newl"
  echo "$files" > "${TMPDIR:-/tmp}/files$n.txt"
  prev=$h; n=$((n+1))
done
