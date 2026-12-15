#!/usr/bin/env bash
# Summary of run37 (PRs 1-6 on main 92e090462 and main itself): build and host checks, limits against main's, GPU lines.
cd ~/up-ling/r37
echo "== build"; grep -E " rc=|runner|hooks" out/build.log
echo "== lean"; for n in main p1 p2 p3 p4 p5 p6; do echo "$n $(tail -1 $n/tf/out/lean.log)"; done
echo "== host (failing steps must equal main's)"; python3 hostsum.py */tf/out/host.log
echo "== limits: problem lines not in main's run"
for v in 130 133; do grep -E "^(FAIL|RED|STALE|MISS)" main/tf/out/limits$v.log | sort -u > /tmp/lm$v
  for n in p1 p2 p3 p4 p5; do f=$n/tf/out/limits$v.log; [ -f $f ] || continue
    echo "$n nvcc$v: $(grep -E "problems" $f | head -1) | main: $(grep problems main/tf/out/limits$v.log | head -1) | new lines: $(grep -E "^(FAIL|RED|STALE|MISS)" $f | sort -u | comm -23 - /tmp/lm$v | wc -l)"
    grep -E "^(FAIL|RED|STALE|MISS)" $f | sort -u | comm -23 - /tmp/lm$v | head -5 | sed "s/^/    /"
    grep -E "mla_chunks_k16w|merge_k16w|groups_row|tfq6.*row|moe_gu_|moe_down_group|moe_plan" $f | grep -v "record current" | head -5 | sed "s/^/    not current: /"
  done; done
echo "== SASS of tfq6 on sm_121, main vs PR 2"; python3 ~/up-ling/sass_norm.py main/tf/out/tfq6.sass p2/tf/out/tfq6.sass 2>&1 | tail -8
echo "== gpu"; cat out/gpu.log
echo "== contract tails"; for n in p3 p4; do echo "-- $n"; grep -E "^SUMMARY|^FAIL|kernel-contract" $n/tf/out/contract.log 2>/dev/null | tail -8; done
echo "-- p4 moe lines"; grep -iE "moe top-k|groups_row|tie rule" p4/tf/out/contractmoe.log 2>/dev/null | head -12
