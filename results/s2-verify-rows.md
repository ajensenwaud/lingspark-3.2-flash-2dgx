# S2: cheap verify rows (11 Dec 2026)

An extra row in a verify window cost 18 ms. It now costs 8 on average, and every row is still byte-equal to its
own one-row step. MTP at one stream went from 25-30 to 31.5-37 tok/s; plain decode is unchanged at 24.

Build: `/home/aj/code/tf-ling32-verify`, branch `ling32-verify`, `4b7ec4241` (8 commits on `dc1739fa1`).
Pack `~/models/Ling-3.2-flash-TFQ6`, TP=2 on gx10 + gx11, context 262144, thinking off, 512 tokens.
Logs: `results/s2/` (copied from `gx10:~/ling32-verify/`: `batch_a.log`, `batch_b.log`, `runs/`). Tools: `tools/s2/`.
"Before" is the MTP battery on `b1ace125c` (`gx10:~/ling32-mtp/runs/a2`, `results/s1-mtp.md`).

## What was wrong

- Main's A16 TFQ6 decode launches the one-row kernel with `grid.z = rows`, so every row reads and decodes the
  weights again. One-row decode is bound by that read (KDA 4096x4096: 42.7 us, 197 GB/s).
- Ling ran a window's routed experts one row at a time.
- Main's multi-row launch also picks split-K from the row count, so its bytes differ from the row launched
  alone (the contract's planted control: differs from byte 10186 at 3 x 5120 x 4096).

## What was built

- `tf_tfq6_decode_a16_rows_r3..r12` (`tfq6_rows.cuh`): one decode of each 128x128 block feeds up to 8 rows a
  block; each row's sums, shuffles and epilogue are in the one-row kernel's order with the one-row split-K.
- The one-row expert kernels take every row's picks in one launch (`wide`).
- `TF_LING_TFQ6_WINDOW=wide|rows|batched` (default `wide`); `ling-tp --window W --dense rows|mma --moe rows|batched`.
- `tfq6-rows-contract`, `tfq6-rows-bench`.
- One-row decode is the same kernel and launch as before. In the shared code `matvecDecodeA16` keeps its launch
  (its arguments now come from a helper the rows launch shares); the rows launch and the experts' `solo` flag are
  new and only Ling sets them. The runner has no Qwen4 TFQ6 contract set, and Qwen4 was not served here.

## One-row budget (rank 0, nsys, graphs off, code text)

Kernel sum 46.71 ms, wall 47.34 under nsys; 41.2-41.9 ms unprofiled. `results/s2/runs/prof-new-w1.kcat.txt`.

| Category | ms | Main kernels |
| --- | --- | --- |
| Projections | 22.03 | KDA/MLA 4096x4096 r8: 382 x 42.7 us = 16.32 (197 GB/s); small r10: 145 x 14.6 + 77 x 19.0 |
| Routed experts | 9.91 | gate+up 68 x 99.7 us, down 68 x 43.7 us |
| Comm | 4.56 | `roce_gather` 144 x 31.4 us (already main's RoCE path, not NCCL) |
| Router | 3.37 | `tf_glm_router_tile` 68 x 27.9 us, top-k 68 x 21.6 us |
| Other | 2.52 | `tf_glm_slice_sum` 68 x 28.4 us, `qmmf_kernel` 72 x 7.6 us |
| KDA recurrence | 1.38 | |
| Head | 1.13 | 201 MB, 178 GB/s |
| MLA attention | 0.80 | |
| Glue, norms, commit | 1.05 | |

## Extra row, by category (4-row window minus 1-row, a row, nsys)

| Category | Before (a launch a row) | After |
| --- | --- | --- |
| Projections | 7.45 | 2.19 |
| Routed experts | 8.69 | 7.26 |
| Head | 1.09 | 0.02 |
| Comm | 0.96 | 0.73 |
| Window commit (1.1 ms a window) | 0.38 | 0.38 |
| Glue | 0.20 | 0.22 |
| Total | 18.4 | 10.5 |

The experts are now most of an extra row. They are bound by bytes read: a row's 8 picks are about 19.5 MB a layer
a rank (from PLAN's 130 us at 150 GB/s), read at 136 GB/s for one row and 167 GB/s for four in one launch.

## Kernel bench (us a launch, cold weights; `results/s2/runs/bench.log`)

| Shape | Rows | One-row kernel a row (main) | Rows kernel | A8 decode | A8 tensor-core |
| --- | --- | --- | --- | --- | --- |
| KDA 4096x4096 r8 | 1 / 2 / 3 / 4 / 8 | 42.9 / 69.5 / 78.1 / 96.6 / 170.2 | 42.9 / 55.9 / 57.3 / 62.4 / 67.3 | 45.8 / 60.1 / 65.7 / 78.7 / 131.9 | 64.8 / 68.5 / 72.7 / 67.9 / 64.7 |
| MLP gate 5120x4096 r8 | 1 / 2 / 3 / 4 / 8 | 59.5 / 80.8 / 98.9 / 124.8 / 206.4 | 59.6 / 84.1 / 87.0 / 89.4 / 106.5 | 54.4 / 76.4 / 87.1 / 100.3 / 163.2 | 67.5 / 68.2 / 69.0 / 67.7 / 67.7 |
| Shared gate 640x4096 r10 | 1 / 2 / 4 / 8 | 22.1 / 17.5 / 24.9 / 40.7 | 17.4 / 25.6 / 27.2 / 32.7 | 21.8 / 21.7 / 24.7 / 36.7 | 69.8 / 69.7 / 74.2 / 69.9 |
| Shared down 4096x640 r10 | 1 / 2 / 4 / 8 | 15.8 / 19.0 / 30.3 / 41.7 | 15.8 / 20.3 / 20.8 / 22.8 | 20.2 / 20.0 / 27.4 / 42.5 | 21.5 / 21.5 / 23.8 / 21.0 |
| Head half 78592x4096 r10 | 1 / 2 / 4 / 8 | 1158 / 2222 / 4461 / 8889 | 1158 / 1203 / 1238 / 1316 | 1174 / 2302 / 4585 / 9144 | 1073 / 1061 / 1068 / 1074 |

- The A8 tensor-core kernel: each row equals its own one-row launch at 1-8 rows (bench check), and it is flat in
  rows. But it costs 64.8 us at one row against 42.9, and it is int8 activations, so it is a lossy arm. It
  cannot serve one-row decode at no loss. Not served here; `--dense mma` is the arm for a later look.
- Main's batched experts (tiles by expert): byte-equal to the wide launch on 768/768 rows, but slower:
  2 / 4 / 8 rows 55.5 / 80.0 / 106.2 ms against 54.9 / 71.5 / 98.7 (`runs/cur-bat.log`).
- `TF_LING_TFQ6_DECODE=dense`: not re-run; the battery found it lossy (its text differs from A16).

## Verify curve (ms a window)

| Rows | Before, served (a2) | Before, `ling-tp` code text | After, `ling-tp` 4 texts (range) | After, served |
| --- | --- | --- | --- | --- |
| 1 | 41.90 | 41.51 | 41.40 (41.13-41.89) | 42.00 |
| 2 | 59.45 | 59.40 | 54.93 (53.99-55.93) | 54.92 |
| 3 | 78.27 | | 61.33 (60.72-62.08) | 61.4 |
| 4 | 100.88 | 94.86 | 71.51 (70.39-72.57) | 72.5 |
| 5 | | | 77.54 (76.15-78.79) | 82.5 (n 9) |
| 6 | | | 82.97 (80.46-85.18) | |
| 8 | | 168.46 | 98.73 (95.60-102.09) | |
| 16 (as the server logs it) | 320.6 | | | 172.2 |

Extra row: 18.1 ms before; after 13.5 (second), 6.4, 10.2, 6.0, 5.4, then 7.9 a row to 8: 8.2 on average.
The second row is dear because the rows kernel costs about 13 us more than the one-row kernel on a KDA
projection whatever the row count (55.9 against 42.9 us), about 5 ms a window.

## Chain depth

`spec_depth.py` on `results/s2/costs-*.json` (draft 2.5 ms a draft; kept shares 0.82 / 0.43 / 0.155 / 0.03 from
the cap-3 and cap-4 runs):

| Depth | Before tok/s | After tok/s |
| --- | --- | --- |
| 0 | 24.1 | 24.1 |
| 1 | 29.4 best | 31.7 |
| 2 | 27.4 | 33.9 best |
| 3 | 23.5 | 30.4 |
| 4 | 19.8 | 27.8 |

Served cap sweep, MTP arm, mean of the 7 prompts (tok/s):

| `TF_LING_MTP_DRAFTS` | Greedy | Sampled |
| --- | --- | --- |
| 1 | 32.4 | 32.2 |
| 2 (default, kept) | 34.9 | 33.8 |
| 3 | 34.2 | 32.9 |
| 4 | 34.2 | 33.1 |

The default stays 2. Before, caps 1, 2 and 4 tied.

## Served decode, one stream (tok/s)

| Prompt | Plain before | Plain after | MTP before (greedy) | MTP after (greedy) | MTP before (sampled) | MTP after (sampled) |
| --- | --- | --- | --- | --- | --- | --- |
| chat | 24.11 | 24.13 | 28.59 | 33.07 | 27.26 | 32.37 |
| code | 24.02 | 23.89 | 29.58 | 34.27 | 29.97 | 34.89 |
| agent | 23.97 | 23.99 | 27.48 | 36.75 | 28.14 | 35.17 |
| report | 24.09 | 24.06 | 28.73 | 34.83 | 27.12 | 31.40 |
| rust | 23.94 | 23.94 | 29.08 | 36.75 | | 36.35 |
| zh | 23.93 | 23.87 | 26.28 | 31.51 | | 31.62 |
| long16k | 23.28 | 23.19 | 25.11 | 37.19 | 26.41 | 34.70 |

Sampling: temperature 1.0, top_p 0.95, top_k 20. MTP includes copy drafts. Graphs off (`eager`): 28.6-35.0 greedy.

Two streams, aggregate tok/s (chat, code, agent, report pairs):

| | Plain before | Plain after | MTP before | MTP after |
| --- | --- | --- | --- | --- |
| Greedy | 28.4-28.5 | 29.9-30.0 | 29.6-32.0 | 36.2-39.2 |
| Sampled | 28.3-28.5 | 29.8-30.1 | 27.1-32.3 | 29.4-38.4 |

Sampled report at two streams is the one cell where MTP does not beat plain (29.4 against 30.1).

## Gates

- Host tests at `4b7ec4241`: `zig build test-ling test-ling-host test-environment-host test-cuda-tfq6-host`:
  17/17 steps succeeded; TFQ6 host 42/42; `test-ling` 83 pass, 1 skip; environment 56 + 3 pass. The runner printed
  a "failed command" line for the TFQ6 test binary while counting the step as passed; not looked into.
- Kernel contract (`runs/ct-rows.log`, `ct-ernie.log`, `ct-ling.log`): `tfq6-rows-contract` 2 kernels (r8, r10)
  pass gates 1-4, 13 shapes bit-equal to the one-row kernel, control red as planted. `ernie5_5-tfq6` all PASS.
  `ling-contract` 11 kernels pass gates 1-4.
- Windows == one row: 6144/6144 rows byte-equal (windows of 2, 3, 4, 5, 6, 8 against windows of 1, four public
  texts, 256 rows each); inside each run every later row equals its own step's first row (1757/1757 at 8 rows).
  The old path's one-row file equals the new one's (256/256).
- Drafted == plain: one reply sha for each of 14 cells (7 prompts greedy, 7 sampled) across MTP, plain, caps
  1-4, graphs off, two streams and the build before: 5 to 12 runs a cell, all the same (`tools/s2/sum.py`).
- Graphed == eager and 2 streams == solo: inside the same check.
- Memory guard: no trip logged.

## Not built, with their size

- Rows kernel's fixed cost: about 5 ms a drafted window (13 us x 382 projections). A kernel compiled for each
  row count is the likely fix; untested. By the same sum as above, 5 ms off a 3-row window gives about 36.7 tok/s at depth 2.
- Experts: 7.3 ms a row, bound by bytes. Only fewer bytes helps (lower bits, or int8, which is lossy).
- Router and `tf_glm_slice_sum`: 5.3 ms a forward in three small kernels a layer. Fusing them might save
  2-3 ms on every forward, plain decode included. An estimate.
- Comm: 4.6 ms a forward in 144 RoCE gathers; 46 us each at 4 rows.
- Window commit: 1.1 ms a window (`tf_glm_kda_replay_layers`).

## Against PLAN.md

- The 7 ms a row target is not met: 8.2 on average, 13.5 for the second row. Experts alone are 7.3.
- 40 tok/s at one stream is not met: 31.5-37.2 greedy with MTP.
- Ling's gathers already run on main's RoCE path, so there is no NCCL gather to move.
- Caps no longer tie: cap 2 beats cap 1 by 8% greedy.
