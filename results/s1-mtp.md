# S1: Ling-3.2's MTP layer as the drafter (10 Dec)

Engine: `~/code/tf-ling32-mtp` branch `ling32-mtp` (on `89d22b50d`). Pack: `~/models/Ling-3.2-flash-TFQ6` (A8 flags,
prompt a8, decode a16). gx10 rank 0 + gx11 rank 1, TP=2, image `qwen4spark-zig:0.17.0`, context 262,144, YaRN off,
`--parallel 2`, `--prompt-cache-gib 8`, thinking off, 512 tokens, ignore_eos. Scripts: `tools/serve3.sh`,
`tools/mtp_probe.py`, `tools/battery.sh` (copies in `gx10:~/ling32-mtp/`). Raw outputs: `results/s1/<phase>/`
(probe text and JSON, both ranks' serve logs).

Prompts: chat, code, agent, report (spark-bench's, as `decode_probe.py`), rust, zh, and two fixed slices of
TensorFold's docs, `long16k` (17,006 tokens) and `long20k` (21,177 tokens). Greedy, or inclusionAI's sampling
(temperature 1.0, top_p 0.95, top_k 20) with a fixed seed. Arms: `mtp` (drafts on: MTP layer + copies), `plain`
(`"draft": false`), `copy` (`TF_LING_MTP_DRAFTS=0`: the layer not loaded, copies alone, the build before this work).

## Phase a: first build (cap 3, the round loop's crude depth rule, shared rounds drafted)

`results/s1/a/`. All 13 drafted replies equal the plain ones (greedy and sampled; long16k fresh with drafts against
plain resumed from the kept state at 16,998; long20k drafted resumed at 14,347 against plain resumed at 21,169):

| Prompt | Mode | MTP tok/s | Plain tok/s | Gain | MTP rounds, drafted, kept | Same text |
| --- | --- | --- | --- | --- | --- | --- |
| chat | greedy | 26.43 | 24.12 | +10% | 251, 441, 260 | yes |
| code | greedy | 26.29 | 23.9 | +10% | 229, 487, 282 | yes |
| agent | greedy | 26.28 | 24.04 | +9% | 177, 613, 334 | yes |
| report | greedy | 26.8 | 24.09 | +11% | 238, 454, 273 | yes |
| rust | greedy | 27.81 | 23.91 | +16% | 208, 476, 303 | yes |
| zh | greedy | 25.76 | 23.95 | +8% | 269, 423, 242 | yes |
| long16k | greedy | 25.37 | 23.26 | +9% | 152, 678, 359 | yes |
| long20k | greedy | 23.45 | 23.17 | +1% | 171, 708, 340 | yes |
| chat | sampled | 26.44 | 23.87 | +11% | 264, 405, 247 | yes |
| code | sampled | 25.29 | 23.83 | +6% | 219, 535, 292 | yes |
| agent | sampled | 26.19 | 23.78 | +10% | 206, 542, 305 | yes |
| report | sampled | 26.42 | 23.87 | +11% | 269, 397, 242 | yes |
| long16k | sampled | 23.44 | 23.32 | +1% | 177, 696, 334 | yes |

Two streams at once (`two*.txt`): every reply equals its solo reply, greedy and sampled (8 + 8 pairs), but
drafted shared rounds ran slower together than plain ones: 22.1-24.9 against 27.1-28.3 tok/s. Fixed in the next
build: only lone rounds draft from the MTP layer (`shared_heads = false`).

Timed in the engine over phase a (`ling mtp timing` lines, rank 0): one verify window costs 42.1 / 59.6 / 78.1 /
96.6 ms at 1 / 2 / 3 / 4 rows and 322.5 ms at 16 (about 18 ms a row); a draft call costs 3.15 / 5.56 / 7.41 ms
for 1 / 2 / 3 drafts (the kept rows read, then about 2.2 ms a chained step).

## Code

Commits on `ling32-mtp` (local): `1f539da27` find and load the MTP layer (enorm at index 72; FP8 g_proj widened),
`4ba8043db` the MTP layer drafts (mtp.zig, engine, lanes, TP step, kept states, graphs), `8b3cfb231` register
TF_LING_MTP_DRAFTS and TF_LING_GRAPHS, `e075da324` detection test, `b1ace125c` measured window costs for the depth
rule, lone rounds draft, per-stream acceptance and timing log lines (to drop before a PR). Zig +470/-39 over
12 files (the log lines and a test included). Host: `test-ling` 83 pass / 1 skip (direct run; `zig build` reports the runner failing on logged
warnings, as on the base commit), `test-ling-host` 76/78 (2 skipped), `test-environment-host` 59/59,
`tools/zig/env_names.py` 0 problems.

Memory: the MTP layer adds about 1.3 GiB a rank (its experts' half of `moe_L72.tffp6`, 2.57 GB, plus attention);
its latent cache is 302 MiB a stream at 262,144 positions (one MLA layer, 1,152 bytes a position, split with the
backbone's past 262,144). After load at 262,144 x 2 streams with an 8 GiB prompt cache: 19 GiB free on gx10,
18 GiB on gx11 (`results/s1/a/serve.mem`).

## Chain depth, priced on the measured costs

`tools/spec_depth.py` (inference-skills) on verify 42.05 / 59.61 / 78.05 / 96.56 ms (1-4 rows) and a draft call of
0.9 ms + 2.25 ms a draft (`results/s1/costs-*.json`), plain 23.8 tok/s:

| Acceptance a draft | depth 1 | depth 2 | depth 3 |
| --- | --- | --- | --- |
| 0.55 | 24.7 (1.04x) best | 22.2 | 19.4 |
| 0.65 | 26.3 (1.11x) best | 24.8 | 22.5 |
| 0.75 | 27.9 (1.17x) best | 27.7 | 26.2 |

Served phase a (MTP + copies, the loop choosing 1-3) landed at 25.8-27.8 tok/s, inside that range. A third draft
never pays here, so the default cap is now 2 (`TF_LING_MTP_DRAFTS` / `--mtp-drafts`, commit after `b1ace125c`);
with the measured window costs the round loop picks 1 or 2 per stream. Per-position acceptance was not measured:
the phase-a histogram missed windows kept whole (fixed in `b1ace125c`, not yet run).

## Not run yet (queued on gx10)

The second build (`b1ace125c`: window costs, lone rounds only, the histogram fix) is on both Sparks. `gx10:
~/ling32-mtp/queue.sh` runs phases `a2 copy d1 d2 eager d4 dense` into `gx10:~/ling32-mtp/runs/` as soon as both GPU
locks are free (it waits until about 22:10). At 19:06 the locks were held by the 1M worker's `l1m` serve, whose
`l1m.sh stop` had hung in `docker rm -f ling32long-r0` for over 2 hours. Pending from it: copy-only speeds, the
depth sweep (caps 1, 2, 4), graphed == eager for the draft chain, two streams with lone-round drafting, per-position
acceptance, and `TF_LING_TFQ6_DECODE=dense` (int8 projections at decode, which run 4-row windows 1.3x faster).

## Reading

- Exact: drafted == plain on 8 greedy prompts (two past 16K) and 5 sampled, resumed == fresh, 2 streams == solo.
- Gain: +8-16% one stream on short prompts, +1-9% after 16-21K. G5's 1.5x is not reached: on the TFQ6 pack a
  verify row costs 18 ms (43% of a token), where 3.1's EXL3 windows cost about 7 ms a row. The lever is the
  multi-row TFQ6 decode (A16 kernels re-read weights per row; A8 projections amortise better), not the drafter.


## Phase a2 and the sweep (11 Dec, build `b1ace125c`, run 23:40-00:58 after the 1M chain)

`gx10:~/ling32-mtp/runs/{a2,copy,d1,d2,d4,eager,dense}`. Every arm: drafted == plain (greedy and sampled).
Greedy, 512 tokens, one stream, tok/s:

| Arm | chat | code | agent | report | long16k |
| --- | --- | --- | --- | --- | --- |
| plain | 24.1 | 24.0 | 24.0 | 24.1 | 23.3 |
| copy only | 23.8 | 24.0 | 23.1 | 23.8 | 21.6 |
| MTP cap 1 | 28.9 | 30.2 | 27.1 | 29.5 | |
| MTP cap 2 | 28.8 | 29.6 | 27.2 | 29.0 | |
| MTP cap 4 | 28.8 | 29.6 | 26.9 | 28.9 | |
| MTP (a2, loop's choice) | 28.6 | 29.6 | 27.5 | 28.7 | 25.1 |
| MTP, eager (no graphs) | 26.1 | 26.4 | 25.9 | 26.2 | 23.6 |
| MTP + int8 projections (`dense`, lossy) | 29.3 | 31.4 | 28.6 | 28.3 | 27.3 |

MTP acceptance at cap 1: 76% chat, 86% code, 80% report (accepted / drafted). Graphed == eager: same text sha.
Two streams with lone-round drafting: aggregate 29.6-32.0 drafted against 28.4-28.5 plain (was 22.1-24.9).
Reading: caps 1, 2 and 4 tie within noise because a second verify row costs 18 ms; the acceptance is high enough
that cheaper rows should make depth 2-3 pay (re-sweep after S2).
