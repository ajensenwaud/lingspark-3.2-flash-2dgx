# S6: what the extra verify rows cost, and an exact fix for the experts

The two extra rows of a drafted window cost about 12 ms on rank 0 (13.9 ms of wall time). About 10 ms of that is routed
experts. With disjoint expert picks those extra rows already run at their bytes floor, so no exact kernel can make them
cheaper. Rows that pick the same expert are the exception: today each row reads and decodes that expert again. A new
exact kernel decodes a shared expert once for all its rows (`TF_LING_TFQ6_WINDOW=group`, off by default). On one GPU it
saves 1.6-2.2 ms in a 3-row window when consecutive tokens share 3-4 of their 8 experts. It costs about 0.4 ms when
they share 1-2. The two-node run decides which case is real.

Build: `/home/aj/code/tf-ling32-vrow`, branch `ling32-vrow`, 3 commits on `2f2dba934` (`34a6e4f48`, `1ee9aa951`,
`156564c9d`). Built on nv01 in Docker; binaries at `nv01:~/ling32-vrow/tf/zig-out`. Logs: `results/s6/`.

## Where a 3-row window's extra time goes (rank 0)

The table compares a 3-row window with a 1-row forward. The data is the TP=2 nsys profile of the dexact build
(`results/s6/prof-new-w{1,3}.kcat.txt`, graphs off, pack at 2.62 bits a weight). Floors assume 210 GB/s.

| Category | 1 row (ms) | 3 rows (ms) | Extra | Floor of the extra | Over the floor |
| --- | --- | --- | --- | --- | --- |
| Routed experts | 8.63 | 18.79 | 10.16 | 13.3 / 10.0 / 8.3 / 6.7 (0 / 2 / 3 / 4 shared) | 0 (0-2 shared); 1.8-3.5 |
| Projections (KDA, MLA, shared expert, dense) | 22.20 | 23.67 | 1.48 | 0: no new bytes | 1.48 |
| Window commit (KDA state replay) | 0.02 | 1.17 | 1.15 | ~1.26: 132 MB of state read and written | ~0 |
| Comm (RoCE gathers) | 5.31 | 5.72 | 0.42 | fixed cost a gather | small |
| Glue, norms, other | 1.62 | 1.76 | 0.14 | 0 | 0.14 |
| MLA attention, head | 1.88 | 1.96 | 0.08 | 0 | 0.08 |
| KDA recurrence, router | 3.53 | 3.49 | 0 | 0 | 0 |
| Idle between kernels (eager) | 1.07 | 2.69 | 1.6 | 0 | 1.6; graphs may hide it |

- **Experts.** Each extra row routes to its own 8 experts, about 20 MB a layer on a rank. On one GPU at a rank's shapes,
  the wide launch with disjoint picks costs 119-125 / 214-243 / 278-323 / 367-399 us a layer at 1-4 rows, against
  floors of 94 / 187 / 281 / 375 us. Everything above the floor is the first row: the one-row expert kernels run at
  about 160 GB/s, which costs about 31 us a layer and 2.1 ms a forward, in plain decode too.
- **Shared experts.** With the wide launch, a row that repeats an expert costs about 9.5 us for each repeat. That is
  60% of a fresh expert, because the decode work is done again. With every pick repeated, 3 rows cost 253 us against
  125 for one row.
- **Overlap.** The route trace has counts only. Independent picks weighted by its counts share 0.32 of 8 experts. Real
  consecutive tokens share more: the 3-row profile matches the bench at about 2-4 shared, but the wide launch's time
  barely moves with overlap, so this match is loose.
- **Projections.** The rows kernel adds 2.8 us a launch at 3 rows (KDA 4096x4096 at 3 bits: 38.5 / 43.4 / 41.3 /
  45.2 us at 1-4 rows; floor 30.0). That is about 1 ms a window over 382 launches. It was already trimmed in S3.
- **Everything else** is at its floor, or is a fixed TP cost that one GPU cannot measure.

## What was built

- `tf_tfq6_moe_gu_group` and `tf_tfq6_moe_down_group` (`zig/kernels/cuda/tfq6_moe_group.cuh`). A warp lists the
  window's slots, and a block takes up to four rows that picked one expert. The block decodes each weight block once
  and keeps one set of sums per row. Each row runs the one-row kernels' steps (`tfq6m_small_chunk_step` with a row
  for each column of M), so every row is byte-equal to its own one-row launch. `tf_tfq6_moe_gu_finish` is unchanged.
- Settings: `TF_LING_TFQ6_WINDOW=group` (rules, valid cases, docs) and `ling-tp --moe group`. Windows of 2-4 rows
  use it; one row and larger windows run as `wide`. No existing kernel or launch changed.
- `tf-cuda-test ling-vrow-bench` times the routed experts at 1-4 rows with 0-8 picks shared with the row before
  (median of 7, arms alternating), and the window's shared projections.

## Kernel bench (nv01, us a layer, one rank's experts at 2.5 bits; `results/s6/bench-m4.log`)

Wide and grouped, us a layer, by picks shared with the row before:

| Rows, arm | 0 | 1 | 2 | 3 | 4 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| 2, floor | 187.3 | 175.6 | 163.9 | 152.2 | 140.5 | 93.7 |
| 2, wide | 227.1 | 220.8 | 209.0 | 204.7 | 203.0 | 198.0 |
| 2, grouped | 222.3 | 212.9 | 192.9 | 182.1 | 176.4 | 128.8 |
| 3, floor | 281.0 | 257.6 | 234.1 | 210.7 | 187.3 | 93.7 |
| 3, wide | 303.7 | 280.5 | 271.5 | 266.3 | 261.1 | 253.2 |
| 3, grouped | 299.6 | 288.5 | 277.6 | 242.0 | 229.4 | 143.0 |
| 4, floor | 374.6 | 339.5 | 304.4 | 269.3 | 234.1 | 93.7 |
| 4, wide | 399.3 | 370.6 | 351.7 | 347.2 | 342.0 | 335.1 |
| 4, grouped | 393.7 | 373.1 | 332.3 | 302.0 | 281.1 | 151.9 |

One row: floor 93.7, wide 118.9, grouped 121.6 (the same kernel's sums; the grouped launch is not used at one row).

- Every grouped row equals its one-row launch in every cell (`PASS`, three runs).
- Over 68 layers, a 3-row window gains 1.65 ms at 3 shared and 2.16 ms at 4. It loses 0.4-0.5 ms at 1-2 shared.
- The same picks give wide times that move by 10-25 us between runs, so only the arms inside one run compare.
- Groups of at most two rows at 85 registers (three blocks an SM; `results/s6/bench-m2.log`) were no better than
  groups of four at 128 registers, so groups of four were kept.
- Host tests in the image (`test-ling test-ling-host test-environment-host`): rc 0 (`results/s6/host.log`).

## Owed: the two-node run (not run)

`gx10:~/ling32-vrow/run.sh` (copy in `results/s6/run.sh`). It copies the build from nv01 to gx10 and gx11. It then runs
`ling-tp` on `long.ids` with windows 1-4 for base and group, checks each width against one row and group against base,
and logs verify times. Last it runs the short battery for both arms (`~/ling32-exact/runs/vrw-{base,group}`). Start:

    ssh gx10 'cd ~/ling32-vrow && nohup ./run.sh > out/run.log 2>&1 < /dev/null &'

Read `~/ling32-vrow/out/steps.txt`; `out/DONE` marks the end. Make `group` the default only if its 3-row verify time
is lower and every row and reply is equal.

## What is left

- **The one-row expert kernels** run at about 160 GB/s against a 94 us floor. That gap is 2.1 ms in every forward, and
  it is the largest exact gap left. The grid fills only 80 blocks at one row (5 row blocks, 8 picks, 2 halves).
- **The rows kernel's extra 2.8 us a projection** costs about 1 ms a window.
- **Idle time between kernels** was 1.6 ms in the eager profile. Check whether graphed serving removes it.
