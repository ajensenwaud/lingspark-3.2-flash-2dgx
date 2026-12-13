
## 11 Dec: the first FP8 teacher run was broken

exllamav3 v1.6.6 (`bd1f5191`, image `inkspark-exl3:latest`) reads `num_shared_experts` with a default of 0. Ling-3.2's
config leaves the field out (3.1's sets 1), so the teacher ran without the shared expert in all 68 MoE layers:
perplexity ~42,000 wiki, floor KL 0.48. The pack itself read wiki 2.28 and code 2.44 on the same rows. Fix: the
flattened teacher config (`gx11:~/ling32qg/flat/config.json`) sets `num_shared_experts: 1` (shared width 1280 =
`moe_intermediate_size`). Broken outputs kept in `gx11:~/ling32qg/bad/noshared/`. The rerun also writes the
source's expert picks as TFQ `--trace` counts (`ling32-route-trace.txt`).

## 11 Dec: TFQ6 pack against the FP8 source (fixed teacher)

Teacher: FP8 source streamed module by module (exllamav3 1.6.6 `bd1f5191`, `num_shared_experts: 1`), 148 frozen rows
of 2,048 tokens (wiki 100, code 24, agent 24), scored on positions 1024-2047. Pack: TensorFold `ling32` at TP=2,
teacher-forced, shipped defaults. Floor: the teacher against itself on a prefix (exllamav3's own noise).
Teacher run 06:53-08:53; `results/q1/teacher-meta.json`, `tools/q1/pool.py`.

| Domain | KL | top-1 | PPL source | PPL pack | Floor KL / top-1 |
| --- | --- | --- | --- | --- | --- |
| wiki | 0.215 | 86.9% | 2.145 | 2.282 (+6.4%) | 0.005 / 98.8% |
| code | 0.079 | 92.0% | 2.440 | 2.435 (-0.2%) | 0.007 / 98.0% |
| agent | 1.167 | 75.0% | 11.50 | 11.31 (-1.7%) | 0.398 / 87.3% (floor too high to gate) |

LingSpark 3.1's EXL3 2.73 bpw pack against its FP8 source (exllamav3 model_diff, wiki 100 x 2,048, all positions):
KL 0.143, top-1 90.0%, PPL +5.5%. Same kind of number, not the same tool or model. Liveness: skipping module 30 on
two wiki rows moved NLL by under 0.02, so that check is weak; the teacher's perplexity (2.14 wiki) is the evidence it
is live.

## 11 Dec: expert bytes actually read (routing trace)

Source routing over the same 148 rows (`results/q1/ling32-route-trace.txt`, TFQ `--trace` form, 2,424,832 picks a
layer = 148 x 2,048 x 8). `tools/q1/expert_bytes.py`: routed experts read 2.613 GB a token over the whole model;
the same pack size spread flat would read 2.702 GB. The built pack reads 3.3% FEWER expert bytes than flat: the
experts actually picked average 2.44 bpw (52% of picks land on 2.0-bit experts, 4% on 4.0-bit). TFQ's data-free
ranking did not find the busy experts, so the bits sit on experts that are rarely used. A flatter split would slow
decode, not speed it up. Trace-guided allocation is a quality lever: same read bytes, bits on the busy experts.

## 11 Dec: non-expert linears at mixed widths, 3.5 bpw (conversion/mix35.sh)

`tfq6-convert-cuda --mixed-rowblk --target-bpw 3.5 --min-bits 3 --max-bits 5` (no Hessian): 441 tensors, 5.68 GiB,
3.50 bpw, XXH64 verified (`gx11:~/ling32qg/mix35-*.log`). The knapsack's proxy distortion is only 1.26% below uniform
3.5: with data-free sensitivity the allocation is close to uniform. Two faults make this pack unservable: the knapsack
path drops `lm_head` (neither encoded nor kept as a residual), and the script did not carry `residual.safetensors`
over. A servable rebuild needs a rate plan (head and MLA pinned) or the head added back, plus the residual file. The
KDA group (378 tensors) is complete and is being scored alone against the teacher (`conversion/mix35_arms.sh`).

## 11 Dec: KDA group at ~3.5 bpw against today's 4.0, each alone (rest from the FP8 source)

`teacher.py --arms-only` on the saved teacher, arm rows wiki 12 / code 8 / agent 4 (`gx11:~/ling32qg/arms-mix35/`):

| Arm | wiki KL / top-1 / PPL | code KL / top-1 / PPL |
| --- | --- | --- |
| KDA 4.0 bpw (today) | 0.031 / 96.2% / +1.9% | 0.024 / 96.5% / +1.1% |
| KDA ~3.5 bpw (mixed, near uniform) | 0.042 / 95.2% / +2.2% | 0.024 / 96.1% / +0.2% |

The whole pack reads wiki KL 0.215: KDA is a small share of the pack's error; the experts carry most of it. KDA at
3.5 adds about 0.01 wiki KL and nothing measurable on code. Servable KDA-3.5 pack building (`conversion/kda35.sh`).

## 12 Dec: KDA-3.5 pack served (Ling-3.2-flash-TFQ6-kda35, S3 build, gx10:~/ling32-exact/runs/v-kda35)

Same session against the S3 baseline (runs/v-s3): plain 24.55 -> 24.48, MTP greedy 37.6 -> 37.5, sampled 36.7 -> 36.0.
No speed gain: fewer bytes but the 3.5 bpw (odd rate) decode does more work a weight. Rejected for speed. The
128K/256K run on this pack was stopped (KDA does not change depth cost).

## 12 Dec: KDA group at 3.0 bpw alone against the teacher (gx11:~/ling32qg/arms-kda30/)

| Arm | wiki KL / top-1 / PPL | code KL / top-1 / PPL |
| --- | --- | --- |
| KDA 4.0 (today) | 0.031 / 96.2% / +1.9% | 0.024 / 96.5% / +1.1% |
| KDA 3.5 | 0.042 / 95.2% / +2.2% | 0.024 / 96.1% / +0.2% |
| KDA 3.0 | 0.061 / 93.9% / +3.6% | 0.034 / 95.3% / +0.9% |

KDA 3.0 doubles the KDA group's wiki KL (about +0.03 on the pack's 0.215). Pack built (Ling-3.2-flash-TFQ6-kda30,
non-expert linears 5.47 GiB); served battery queued.

KDA-3.0 pack served (S3 build, gx10:~/ling32-exact/runs/v-kda30, against runs/v-s3): plain 24.55 -> 25.43 (+3.6%),
MTP greedy 37.6 -> 39.4 (+4.7%), sampled 36.7 -> 36.3 (replies differ, so acceptance moves). About 1.4 ms a token,
not the 4 ms priced from bytes.

## 13 Dec: rebuilt pack Ling-3.2-flash-TFQ6-xt (trace-placed experts, KDA 3.0) and the 8-bit latent cache

Same teacher and rows (gx11:~/ling32qg pool-xt.txt, pool-xt8.txt), combined build at TP=2, shipped defaults:

| Domain | 11 Dec pack KL / top-1 / PPL | xt KL / top-1 / PPL | xt + TF_LING_KV8=on (50 rows) |
| --- | --- | --- | --- |
| wiki (100) | 0.215 / 86.9% / +6.4% | 0.161 / 88.6% / +6.8% | same 34 rows: xt 0.164, KV8 0.164 |
| code (24) | 0.079 / 92.0% / -0.2% | 0.065 / 92.8% / +1.4% | same 8 rows: xt 0.055, KV8 0.056 |
| agent (24) | 1.167 / 75.0% | 1.087 / 75.4% | floor too high to gate |

The trace-placed experts win back more than KDA at 3.0 costs: wiki KL -25%. The 8-bit latent cache moves nothing
measurable at 2,048 tokens; it goes into the overall figure.
