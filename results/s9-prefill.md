# S9: where prompt time goes at long context, and a faster MLA prompt (13 Dec)

Engine: `~/code/tf-ling32-prefill` branch `ling32-prefill` (on `fa358f10d`, the overall-figure build). Pack
Ling-3.2-flash-TFQ6-xt. All measurements on nv01's GB10, one GPU, at one TP=2 rank's shapes (32 MLA heads), with
the 8-bit latent cache (`TF_LING_KV8=on`) and int8 prompt rows. No TP=2 run yet: `gx10:~/ling32-prefill/run.sh`.

## Commits

| Commit | What |
| --- | --- |
| `39039c22b` | ling: a tensor-core kernel for the MLA prompt keys (`ling_kvb.cuh`, its own file) |
| `874308594` | ling: run the MLA prompt keys on tensor cores by default (`TF_LING_MLA_PROMPT=tiles`, `lane` as before) |
| `9d11691da` | tests: time an MLA prompt chunk to 256K in ling-prefill-bench |

No kernel another family uses changed. Host tests: `test-ling`, `test-ling-host`, `test-environment-host` pass
(221/224, 3 skipped).

## The cause

Ling's MLA prompt runs in the expanded form: each 1,024-row prompt chunk rebuilds the keys and values of every
earlier position from the latent cache through `kv_b`, then runs flash tiles over them. The rebuild ran on TFQ6's
one-row decode kernel (`tf_tfq6_decode_a16_r10`), at 1.6 TFLOP/s. The flash tiles were already on tensor cores.

| One 1,024-key block, one layer, 1,024 prompt rows | ms | TFLOP/s |
| --- | --- | --- |
| 8-bit rows back to bf16 | 0.004 | |
| kv_b on the one-row kernel (before) | 5.532 | 1.6 |
| kv_b on `tf_ling_kvb` (after) | 0.158 | 54.3 |
| flash tiles, keys every row sees | 0.553 | 38.8 |
| flash tiles, the chunk's own diagonal block | 0.373 | |

Every chunk repeats the rebuild for all earlier keys, so its cost grows with depth: 13.7 ms a token at 256K, which
is about the whole depth-dependent cost of the 1M serve's prompt fit (T(N) = 2.24e-3 N + 2.70e-8 N^2 s, a marginal
token at depth D costs 2.24 + 5.4e-5 D ms; the bench's slope is 5.2e-5).

## Where a prompt token's time goes (ms a token at one rank, marginal token at that depth)

| Category | 4K | 32K | 128K | 256K | Source |
| --- | --- | --- | --- | --- | --- |
| Routed experts, int8 | 0.83 | 0.83 | 0.83 | 0.83 | nsys |
| Projections, int8 (incl. shared expert, rotation) | 0.26 | 0.26 | 0.26 | 0.26 | nsys |
| KDA chunked scan | 0.09 | 0.09 | 0.09 | 0.09 | nsys |
| Other kernels (copies, adds, norms, router) | 0.05 | 0.05 | 0.05 | 0.05 | nsys |
| MLA kv_b rebuild, before | 0.19 | 1.56 | 6.22 | 12.45 | bench |
| MLA flash tiles | 0.02 | 0.16 | 0.62 | 1.24 | bench |
| Exchanges and host time (the rest of the fit) | 1.0 | 1.1 | 1.2 | 1.5 | fit minus the rows above |
| **Total, the 1M serve's fit** | **2.46** | **4.01** | **9.32** | **16.40** | served |
| MLA kv_b rebuild, after | 0.006 | 0.044 | 0.18 | 0.36 | bench |

Method. The flat rows come from nsys on `ling-tp` at TP=1 over layers 0-7 (seven KDA layers and one MLA layer) at 4K
and 32K prompts, scaled by 9 for 72 layers and halved for one rank's share. They do not move between 4K and 32K. The
MLA rows come from `ling-prefill-bench` at the real depth. Exchanges are not measured on one GPU: that row is the
served fit minus the measured rows, so it also holds any error in the fit.

Floors at 256K. The expanded form needs 48 GFLOP a token for the flash tiles and 19 GFLOP for the rebuild over 9
layers. At the 54 TFLOP/s `tf_ling_kvb` reaches, that is 1.25 ms against 1.60 ms after this change. The absorbed form
(576-wide keys for all 64 heads) needs ~2.4 times the arithmetic, so it was not built.

## The fix

`tf_ling_kvb` multiplies the latent rows by the bf16 copies of `kv_b` that the engine already makes for decode
(`absorbOf`), on tensor cores, 128 keys by 128 columns a block, a fixed summation order over the 512 latent dims.
No new weights are held. `TF_LING_MLA_PROMPT=lane` keeps the old path.

Chunk at depth D, one layer, 1,024 rows (latent read, rebuild and flash tiles for every key block):

| Depth | Before ms | After ms | Speed-up | 9 layers, ms a token before -> after |
| --- | --- | --- | --- | --- |
| 4,096 | 30.4 | 3.5 | 8.6x | 0.27 -> 0.03 |
| 32,768 | 200.3 | 25.4 | 7.9x | 1.76 -> 0.22 |
| 131,072 | 783.4 | 98.3 | 8.0x | 6.89 -> 0.86 |
| 261,120 | 1,556.7 | 195.3 | 8.0x | 13.68 -> 1.72 |

TP=1, 8 layers, whole prompt under nsys: 32K prompt 15.39 s -> 9.71 s of kernel time, 4K 1.26 s -> 1.15 s.

Predicted served prompt read, from the measured times minus the bench's saving (not yet measured at TP=2):

| Prompt | Measured before | Predicted after |
| --- | --- | --- |
| 4,796 | 10.4 s, 461 tok/s | 9.9 s, ~486 tok/s |
| 56,052 | 195.7 s, 286 tok/s | ~124 s, ~450 tok/s |
| 128K cold | 796 s, 165 tok/s | ~400 s, ~325 tok/s |
| +126K to 256K | 1,771 s, 71 tok/s | ~640 s, ~200 tok/s |

After the change the depth term is 1.7 ms a token at 256K, and the experts plus the exchanges are the largest costs.

## Closeness and invariants (bench, random kv_b at 5 bits, random 8-bit cache)

| Check | Result (max rel: max abs error over the largest value) |
| --- | --- |
| keys, after vs before | max abs 7.8e-3, max abs over max magnitude 4.7e-3, rel L2 2.6e-3 |
| chunk output at 4,096, after vs before | max abs 1.2e-4, max rel 6.0e-3, rel L2 3.5e-3 |
| chunk output at 32,768, after vs before | max abs 6.1e-5, max rel 6.0e-3, rel L2 3.4e-3 |
| keys in launches of 128 and 896 == one launch of 1,024 | byte-equal |
| chunked == whole: rows as two 512-row chunks, 512-key blocks, vs one chunk with 1,024-key blocks, at 4K and 32K | byte-equal |

The difference to the old path is the bf16 rounding of `kv_b`'s weights, the same copies decode attention reads.
Real-model chunked == whole, resumed == fresh and closeness on the pack are in `run.sh` step 2 (TP=2).

## Handover

`gx10:~/ling32-prefill/run.sh` (not run): copies the build from nv01 to gx10 and gx11 with rank.secret; ling-tp at
TP=2 on the xt pack for resumed == fresh (4 texts at 256 prompt ids, resumed at 128; a 32,768-id prompt resumed at
5,000, 33 key blocks) and closeness to `lane` (close.py); then a serve per arm (`lane`, `tiles`) with
`TF_LING_MTP_WINDOW=8192 TF_LING_TFQ6_WINDOW=group TF_LING_KV8=on TF_LING_KV_SPLIT=off`: prompt_probe.py at ~4.8K and
~32K, then `lc.py deep` at 131072,258048. Locks as ldeep.sh takes them. Summary in `out/run.txt`, then `DONE`.

## Open

- `tf_ling_kvb` has no kernel contract record yet (sm_121: 113 registers, 50,176 bytes of static shared memory).
- The flash tiles run at 39 TFLOP/s with one 8-warp block an SM; they are now the largest MLA cost at depth.

Files: `results/s9/bench.log` (bench output), `results/s9/*_kern_sum.csv` (nsys kernel tables, TP=1, 8 layers).

## 13 Dec: served at TP=2 (gx10:~/ling32-prefill/out, results/s9/run-tp2.txt)

Same build and pack (xt), final settings (MTP window, grouped experts, 8-bit cache); base = TF_LING_MLA_PROMPT=lane.

| Prompt | Base ttft (tok/s) | Tensor-core keys ttft (tok/s) |
| --- | --- | --- |
| 4.6K | 10.4 s (448) | 9.3 s (498) |
| 34K | 106.8 s (322) | 72.0 s (478) |
| 128K cold | 800 s (164) | 320 s (410), 2.5x |
| 128K to 256K, +126K | 1,767 s (71) | 427 s (295), 4.1x |

Decode unchanged (128K drafted 35.0 / 34.4, 256K 27.7 / 27.9, means of 3 requests); drafted == plain 6/6 each arm.
Resumed at 5,000 == fresh on the 32K prompt: 65/65 rows byte-equal. The 4-text resumed check did not run (rank 1
never joined). Closeness to the old path, rows before the first differing greedy token: 32K prompt 65/65 tokens
equal, KL mean 6e-4; short texts KL mean 2e-4, 9e-3, 1.3e-2 and 0.14 (one row 0.76). Quality gate against the FP8
teacher (50 held-out rows) running before this becomes the default.

Quality gate (13 Dec, 50 held-out rows, teacher-forced at TP=2 against the FP8 teacher, same rows):
wiki KL 0.1638 -> 0.1642, top-1 88.9% -> 88.8%; code KL 0.0550 -> 0.0553, top-1 93.1% -> 93.4%; agent within its
noise. No measurable quality change: the tensor-core prompt keys stay on by default.
