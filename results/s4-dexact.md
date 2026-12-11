# S4: exact decode levers, phase A (11 Dec 2026)

Built and host-tested; no GPU numbers yet. Every lever changes only how bytes are read or moved, so each row should
stay byte-equal to the S3 build (`71c6fde3e`). `gx10:~/ling32-dexact/run.sh` checks that and times it.

Build: `/home/aj/code/tf-ling32-dexact`, branch `ling32-dexact`, 4 commits on `71c6fde3e`. Binaries built on gx10 in
Docker at `gx10:~/ling32-dexact/tf/zig-out` (copied to gx11 by the setup step below).

## Levers, priced from the S3 profile (`gx10:~/ling32-exact/runs/prof-w1.kcat.txt`, `prof-w4`)

| Lever | Priced | Status |
| --- | --- | --- |
| Experts: load a block's 8 step words before decoding, prefetch 2 column blocks ahead into L2 | gate+up 100.2 us and down 43.8 us a layer at one row (~140-156 GB/s); at ~200 GB/s ~2.8 ms a one-row forward, ~5 ms a 3-row window | built (shared kernel commit) |
| Experts: gate and up in their own blocks at every window row count (was fused from 3 rows: 120 blocks on 48 SMs) | 4-row gate+up 337.7 us a layer; ~10-17 % of the window's gate+up, ~1.5-2 ms a 3-row window | built; `TF_LING_TFQ6_WINDOW=fused` is the old way |
| Comm: merge a layer's two gathers | 0: the second gather's input needs the first's sum (residual, norm, FFN) | skipped |
| Comm: overlap a gather with the next independent kernel | no independent kernel follows either gather; only the next weights' reads are free to start | built as L2 prefetch (below) |
| Comm: fixed cost a gather (31.4 us) | main's RoCE path (doorbell, CPU proxy, RDMA write, flag poll); needs GPU timing to touch | skipped |
| L2 prefetch during each gather: the layer's router (4 MB) after the mixer's gather, the next layer's first projection after the FFN's | router 27.7 us x 68 = 1.9 ms at 150 GB/s; next projection 42.7 us x 72; ~1-2.5 ms a forward if L2 holds them, minus ~0.4 ms of launches | built, opt-in `TF_LING_L2_AHEAD=MiB` (default 0) |
| Router: each rank half the logits, then exchange | saves ~14 us, costs a 31 us exchange: -1.2 ms a forward | skipped |
| Router: faster tile | <= 0.5 ms a forward (S3 estimate) | skipped (at the bar; L2 prefetch takes the same read) |
| MTP draft step (2.25 ms chained, 0.9 ms a call) | head is 1.12 ms of the step and sampled drafts need all logits; the layer gains from the levers above; the 0.9 ms needs a profile | skipped in phase A |

## Checks run

- Build (`zig build install native`, Docker on gx10, 8 CPUs, 24 GB): rc 0.
- Host tests (`test-ling test-ling-host test-cuda-tfq6-host test-environment-host`): 17/17 steps, 260/263 pass, 3 skip.
- ptxas (sm_121): no spills in any TFQ6 MoE kernel; `gu_half` 80 registers, `down` 80, `gu_swiglu` 80. High rates
  (over 4 bits) keep a load a step: loading their 16 words first spilled 20 bytes in `gu_swiglu`.
- SASS of `tf_tfq6_moe_gu_half`: the low-rate body issues its 8 word loads (and the scale) before its first FFMA, and
  carries one `prefetch.global.L2` a column block.

## GPU script

`gx10:~/ling32-dexact/run.sh k t p s` (helpers `job.sh`, `one.sh`, `tp2.sh`, `bat.sh` beside it; gx11 has
`~/ling32-dexact/{job.sh,rank.secret,tf/zig-out}`). Phases: `k` contracts (`tfq6-rows-contract`, `ling-contract`,
`ernie5_5-tfq6`); `t` ling-tp windows 1-8 on four texts for the new build, `--moe fused`, `TF_LING_L2_AHEAD=8` and the
S3 build, all compared with the new one-row file and with the S3 and `4b7ec4241` one-row files; `p` nsys at 1 and 3
rows, graphs off, old, new and new + L2; `s` served battery `v` and `l2` on the new build, `vbase` on the S3 build.
Results in `gx10:~/ling32-dexact/out/`, `out/DONE` at the end.

## Served (12 Dec 01:xx-03:15, gx10:~/ling32-dexact/out/{vbase,v,l2})

Same session: vbase = S3 build (`71c6fde3e`), v = this build, l2 = this build with `TF_LING_L2_AHEAD=8`. One stream,
512 tokens, context 262144, MTP cap 2. 14/14 prompt cells give one reply across all three builds (plain and drafted,
greedy and sampled); windows == one row byte-equal; contracts pass (the planted control fails as planted).

| Arm | MTP greedy mean (range) | MTP sampled mean | plain mean | 2 streams MTP total |
| --- | --- | --- | --- | --- |
| S3 (vbase) | 37.8 (34.2-40.3) | 36.5 | 24.5 | 35.5 |
| this build | 39.3 (34.9-42.6) | 37.6 | 25.2 | 35.5 |
| this build + L2 ahead | 39.7 (35.9-42.3) | 38.4 | 25.0 | 34.9 |

Verify windows (ling-tp, ms at 1/2/3/4/8 rows): about 39.0 / 47 / 51.6 / 57.9 / 83.3, against S3's 40.5 / 49.7 / 56.5
/ 65.8 / 92.5.
