# M3: a wide rows kernel for shared rounds, and what a round of 8-64 rows costs

Drafting for 8 streams costs 4% on two Sparks (60.6 tok/s drafted against 63.0 plain). The working idea was that the
TFQ6 rows kernel reads each projection's weights once per 8 rows, so a drafted 8-stream round (24 rows) reads them
three times. I built an exact kernel that reads each weight block once for up to 32 rows. It is byte-equal per row,
but it is not faster for the KDA projections, which dominate. The rows kernel's growth with rows comes from each row's
arithmetic, not from weight reads. The wide kernel only pays on the very wide matrices (the head and MLA's q).

Build: `/home/aj/code/tf-ling32-wide`, branch `ling32-wide`, 4 commits on `b262012fe` (`51128d713`, `e75d4d044`,
`cc0ad2644`, `7b7f8c6fb`). Built on nv01 in Docker at `nv01:~/ling32-wide/tf`. Logs: `results/m3/`.

## What a round costs on one rank (nv01, one GB10)

Milliseconds a round at a TP=2 rank's shapes, today's kernels: the rows kernel for projections and the expert plan for
routed experts. Each launch's time is multiplied by the times a round runs it (`tf-cuda-test ling-wide-bench` and
`ling-multi-bench`). 24 rows is 8 streams drafting 2 tokens each; 8 rows is 8 streams plain.

| Category | Launches | 8 rows | 16 rows | 24 rows | 32 rows | 64 rows |
| --- | --- | --- | --- | --- | --- | --- |
| KDA projections (4096 x 4096, 3 bits) | 378 | 20.3 | 35.7 | 45.4 | 60.1 | 115.3 |
| MLA projections (q, o) | 18 | 1.5 | 2.5 | 3.3 | 4.2 | 7.9 |
| Shared expert (gate, up, down) | 204 | 4.7 | 5.3 | 6.7 | 8.4 | 13.8 |
| Dense MLP (4 layers) | 12 | 0.9 | 1.4 | 1.8 | 2.4 | 4.5 |
| Head (half the vocabulary) | 1 | 1.1 | 2.2 | 3.2 | 4.3 | 8.5 |
| Routed experts (68 layers, plan) | 68 | 48.6 | 90.7 | 101.4 | 156.8 | 253.1 |
| Sum | | 77.1 | 137.8 | 161.8 | 236.2 | 403.1 |

- **Experts.** The routed experts are at their bandwidth floor from 16 rows up (24 rows: 1491 us a layer against a
  floor of 1487). No kernel can make them cheaper. The 24-row cell has drafted windows, whose rows share 3 of their 8
  picks; the 16, 32 and 64-row cells have independent rows.
- **KDA projections.** They cost 54 us a launch at 8 rows and 120 us at 24, against a floor of 30 us. Each row past 8
  adds about 4 us a launch in both kernels, so the cost is each row's sums, not the weight reads.
- **Launches and idle time.** One GPU cannot measure this part. The S6 profile put eager idle time at 1.1 ms for one
  row and 2.7 ms for a 3-row window; shared rounds still run eager.

## The wide kernel

`tf_tfq6_decode_a16_wide{2,3,4}_*` (`zig/kernels/cuda/tfq6_wide.cuh`, launches in `zig/src/cuda/tfq6_wide.zig`) takes
16, 24 or 32 rows a block. It decodes each weight block once into registers and runs each group of 8 rows through the
rows kernel's sums, in the rows kernel's order. Rows past 32 split into even blocks. Every row of every cell equals its
one-row launch (64 rows checked a shape and row count).

Microseconds a launch, rows kernel against wide:

| Matrix | 16 rows | 24 rows | 32 rows | 64 rows |
| --- | --- | --- | --- | --- |
| KDA projection 4096 x 4096 | 94.5 / 95.5 | 120.1 / 138.8 | 159.0 / 176.5 | 304.9 / 347.9 |
| MLA q 6144 x 4096 | 159.2 / 139.2 | 217.3 / 190.1 | 278.7 / 249.7 | 524.6 / 550.6 |
| Shared expert gate 640 x 4096 | 26.5 / 28.6 | 32.8 / 38.5 | 41.1 / 40.8 | 65.3 / 69.7 |
| Head 78592 x 4096 | 2167 / 1476 | 3204 / 2060 | 4262 / 3042 | 8482 / 6073 |

- **Where it pays.** The head is 201 MB a rank. Reading it once instead of three times saves 1.1 ms at 24 rows.
  Narrower matrices fit in the GPU's cache between row groups, so the extra reads were never the cost there.
- **Setting.** `TF_LING_MULTI=wide` is `draft` plus the wide kernel for the head and MLA's q (outputs of 6144 and
  more) in rounds of 9-64 rows. Off by default.
- **Estimate of the served effect.** About 1.4 ms of a drafted 8-stream round of roughly 210 ms, so under 1%: about
  61 tok/s against 60.6. That is an estimate from one GPU; it does not make drafting pay at 8 streams.

## Checks

- `ling-wide-bench`: every row of the rows and wide kernels equals its one-row launch, at 1-64 rows, for all eight
  matrices (`results/m3/ling-wide-bench.log`).
- `ling-multi-bench`: every planned expert row equals its one-row launch, now to 64 rows
  (`results/m3/ling-multi-bench.log`).
- Host tests (`test-ling test-ling-host test-environment-host`) and the final build were still running on nv01
  when this was written (`nv01:~/ling32-wide/host.log`, `build2.log`). The same job copies the binary to gx10.

## Two-node test (ready, not started)

`gx10:~/ling32-wide/multi.sh` serves base (`~/ling32-multi`, `TF_LING_MULTI=draft`) and the new build with
`TF_LING_MULTI=wide` and `draft`, at 1, 2, 4 and 8 streams, plain and drafted. Each arm checks concurrent == solo and
drafted == plain, and every reply is compared with base's. It copies the binary to gx11 and serve4.sh takes both GPU
locks. Start it with `ssh gx10 'nohup ~/ling32-wide/multi.sh > ~/ling32-wide/multi.log 2>&1 &'`; the summary is
`~/ling32-wide/out/summary.txt`, with `WIDE-DONE` last.

## What is left

- **KDA arithmetic.** The rows kernel's inner loop runs at about 4.4 TFMA/s, roughly a third of GB10's FP32 peak. A
  tuned exact kernel could save up to about 12 ms of a 24-row round. That is the largest exact lever left on the
  projections.
- **Tensor cores.** They cannot reproduce the one-row launch's order. The int8 tensor-core kernel is exact against its
  own one-row launch, but it changes the output against the release build, so it needs the quality gate first.
- **Fewer drafts at 8 streams.** One draft a stream makes 16 rows instead of 24, which saves about 24 ms a round on one
  rank. Whether that pays depends on how many second drafts are accepted.
- **CUDA graphs for shared rounds.** Not built. Shared rounds run eager, and graphs would need keys for every
  stream's position and chunk count.
