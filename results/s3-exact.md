# S3: exact levers on the verify window (11 Dec 2026)

A drafted window got 4.8-6.2 ms cheaper and one-row decode about 1 ms cheaper. Output did not change: every row
of every window is byte-equal to build `4b7ec4241`'s one-row file. The served battery on the final build was
still running when this was written (see "Not finished").

Build: `/home/aj/code/tf-ling32-exact`, branch `ling32-exact`, 7 commits on `4b7ec4241`. Binaries cross-built
on this host from gx10-built fatbins, at `gx10:~/ling32-exact/tf/zig-out` and the same on gx11 (`*.v1` = the
first rows-kernel attempt). Logs: `results/s3/` and `gx10:~/ling32-exact/runs/`.

## Levers

| Lever | Priced | Measured | Status |
| --- | --- | --- | --- |
| Rows kernel v1: rotate a stage of blocks between barriers | ~5 ms a window (13 us x 382) | KDA bench 2/3/4/8 rows 60.6/53.4/54.8/63.4 us (was 55.9/57.3/62.4/67.3); window ~1 ms | superseded by v2 |
| Rows kernel v2: load a block's eight weight words first, one unrolled body per row count | the rest of the 13 us | KDA 46.7/46.2/46.7/57.0 us; MLP gate 68.6/63.7/64.4/83.1 (was 84.1/87.0/89.4/106.5) | kept |
| Router: top-k a block a row (rows <= 8), slices summed in the top-k, no `tf_glm_slice_sum` | 1.2-1.3 ms a forward | 1 row 41.40 -> 40.22 (v1 build), 40.47 (v2 build) ms | kept |
| Window projections written into place (no `tf_ling_copy_rows`, one stream) | 0.6-0.8 ms a window | inside the window numbers below | kept |
| Window commit (`tf_glm_kda_replay_layers`, 1.1 ms) | bytes-bound: reads and writes 63 layers of KDA state | not built | headroom |
| MTP cap re-sweep | depth 2 best by pricing (36.5 tok/s) | served sweep running | open |

Cause found for the rows kernel's fixed cost: not the barriers. In the SASS the one-row kernel issues six weight
loads before its first sums; the rows kernel issued one load a step between each row's sums and branched on every
row (`BRA LDS FFMAx8` a row). Loading the eight steps' words first and unrolling each row count took the second
row from ~13 us to ~4 us on a 4096 x 4096 projection.

`tf_glm_slice_sum`'s 28 us in the S2 profile was not real: it starts under programmatic dependent launch while
the router runs and waits; its own work is ~1.5 us. The real router chain was router tile 28 us + top-k 21.5 us
(one warp ranking 512 experts, latency-bound) a layer.

## Verify curve (ms a window, `ling-tp`, four public texts; base = build 4b7ec4241, results/s2)

| Rows | Base | v1 build | v2 build |
| --- | --- | --- | --- |
| 1 | 41.40 | 40.22 | 40.47 |
| 2 | 54.93 | 52.77 | 49.68 |
| 3 | 61.33 | 58.85 | 56.47 |
| 4 | 71.51 | 69.27 | 65.79 |
| 5 | 77.54 | 75.29 | 71.40 |
| 6 | 82.97 | 80.45 | 76.39 |
| 8 | 98.73 | 96.00 | 92.47 |

Base and new runs are on different sessions of the same two nodes. `spec_depth.py` on the v2 curve
(`results/s3/costs-s3.json`, S2's acceptance): plain 24.7, depth 1 34.9, depth 2 36.5 (best), depth 3 32.7 tok/s.

## Gates

- Host tests (`zig build test-ling test-ling-host test-environment-host test-cuda-tfq6-host`): 17/17 steps,
  101/101 tests (`results/s3/hosttests.log`).
- `tfq6-rows-contract` on v1 and v2: 2 kernels pass gates 1-4, 13 shapes bit-equal to the one-row kernel,
  control red as planted. `tfq6-rows-bench`: every row equals its one-row launch at 1-8 rows, every shape.
- `ling-contract` 11/11 pass; `ernie5_5-tfq6` all PASS.
- Windows == one row: 6144/6144 rows byte-equal on the v1 and on the v2 build (windows of 2-8 against 1, four
  texts; inside each run every later row equals its own step's first row, 1757/1757 at 8 rows).
- Against build 4b7ec4241: 1024/1024 one-row rows byte-equal (bf16 logits and draws) on both builds.
- The moe top-k contract (`kernel-contract "top-k"`, new 1- and 8-row shapes and a planted control for the row
  form) did not run: the cross-built runner stops on an empty kernel image. Not verified on its own; the
  byte-equal logits above cover the served shapes only.

## Not finished

- Profiles and the served battery
  (`bat.sh v d1 d3 d4`, then build 4b7ec4241 as `vbase` in the same session) were queued in
  `gx10:~/ling32-exact/batch_x3.log` behind the quality worker's GPU locks. Read
  `runs/{v,d1,d3,d4,vbase}/{greedy,sampled,two,two-sampled}.txt` with `sum.py` when done.
- No served tok/s, drafted == plain sha, graphed == eager or 2 streams == solo on the S3 build yet.

## Exact headroom left

- Window commit 1.1 ms a window (state bytes). Router tile 28 us x 68 = 1.9 ms a forward at 150 GB/s: a
  16-row tile with more stages might reach ~20 us (~0.5 ms), unbuilt.
- Split-K reduce launches: ~630 a forward at ~1.7 us; a last-block reduce in the same order would save ~0.6 ms.
- KDA q/k/v/b and shared gate/up share an input: one launch each over the joined row blocks keeps each block's
  sums and saves launch tails (~1 ms, estimate).
- Rows kernel at 8 rows still 57 us against 43 at one; the second row ~4 us.

## Served (11 Dec, same session, build vs `4b7ec4241` as vbase; gx10:~/ling32-exact/runs/{v,d1,d3,d4,vbase})

All arms and phases: one reply per prompt and sampling (drafted == plain, caps 1-4, old build == new build).
One stream, 512 tokens, cap 2 unless named, tok/s:

| Prompt | plain old | plain new | MTP greedy old | MTP greedy new | MTP sampled old | MTP sampled new |
| --- | --- | --- | --- | --- | --- | --- |
| chat | 24.0 | 24.7 | 32.8 | 35.7 | 32.6 | 35.2 |
| code | 23.9 | 24.6 | 34.2 | 36.8 | 34.8 | 37.7 |
| agent | 23.9 | 24.1 | 36.7 | 38.9 | 35.2 | 38.0 |
| report | 24.0 | 24.3 | 34.6 | 37.4 | 31.3 | 33.8 |
| rust | 23.8 | 24.2 | 36.5 | 39.7 | 36.6 | 39.4 |
| zh | 23.9 | 24.2 | 31.4 | 34.2 | 31.7 | 34.3 |
| long16k | 23.3 | 23.5 | 36.9 | 39.3 | 34.8 | 37.6 |
| mean | 23.8 | 24.2 | 34.7 | 37.4 (+7.8%) | 33.9 | 36.6 (+8.0%) |

Caps, greedy mean: cap 1 35.5, cap 2 37.4, cap 3 37.2, cap 4 37.3; cap 2 stays. Two streams, aggregate: plain
29.9-30.0 -> 31.8-32.2, MTP greedy 36.0-39.4 -> 35.4-41.3, MTP sampled 36.3-38.1 -> 37.5-38.4.
