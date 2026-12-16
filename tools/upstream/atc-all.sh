#!/usr/bin/env bash
# atc overlap for every series branch, one detached worktree each, summary per branch in $OUT/<n>.txt. Ends ATC-DONE.
set -u
R=/home/aj/code/tf-upmain; OUT=/home/aj/.hermes/cache/scratch/atc; mkdir -p $OUT; T=/home/aj/.hermes/cache/scratch/atc-wt
for n in fix 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17; do
  b=up-ling-$n; [ $n = fix ] && b=up-fix-nvfp4-tile
  base=origin/main
  d=$T/$n; git -C $R worktree add -q --detach $d $b 2>/dev/null || git -C $d checkout -q --detach $b
  (cd $d && timeout 600 atc overlap --base $base --json > $OUT/$n.json 2> $OUT/$n.err)
  python3 - "$OUT/$n.json" > $OUT/$n.txt <<'E'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print("unreadable", e); sys.exit()
ov = d.get("overlaps", [])
conf = sorted(o["pullRequest"] for o in ov if o.get("conflict") == "conflicts")
unk = sum(1 for o in ov if o.get("conflict") == "unknown")
print(f"{len(ov)} open PRs share files; {len(conf)} would conflict: {', '.join('#%d' % c for c in conf) or 'none'}; "
      f"{unk} not test-merged; complete={d.get('complete')}")
E
  echo "$n $(cat $OUT/$n.txt)"
  git -C $R worktree remove --force $d
done
echo ATC-DONE
