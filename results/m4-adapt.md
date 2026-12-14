# M4: draft depth by load, and a faster exact projection kernel

Drafting for 8 streams on two Sparks gives 60.6 tok/s against 63.0 plain. This round adds two exact settings, both off
by default, and leaves a two-node run ready on gx10. Nothing here has been served yet.

- **Draft depth by load.** `TF_LING_MTP_DRAFTS_BUSY=N`: a shared round of N or more streams drafts one token a stream
  instead of two. Every stream still drafts. The served stats below suggest N=4.
- **Pair kernel.** `TF_LING_PAIR_ROWS=on`: shared rounds of 9-64 rows run their TFQ6 projections, except the head, on a
  new kernel where each thread sums two outputs per input it reads and turns weights into floats without conversion
  instructions. Every row is byte-equal to its one-row launch. The KDA projections run 6-8% faster from 16 rows.

Build: `/home/aj/code/tf-ling32-adapt`, branch `ling32-adapt`, on `46fe09776` (the M2 build). Built on nv01 in
Docker at `nv01:~/ling32-adapt/tf`; host tests (`test-ling test-ling-host test-environment-host`) pass.

## Why drafting loses at 8 streams

From the 14 Dec served run (`results/m1/served/summary.txt`, `TF_LING_MULTI=draft`). A round's cost is the streams
over the total rate; a drafted row's cost is the round's extra time over the extra rows it verified.

| Streams | Plain ms a token | Drafted ms a round | Verified drafts a stream round | ms a drafted row |
| --- | --- | --- | --- | --- |
| 2 | 28.7 | 81.2 | 1.30 | 9.2 |
| 4 | 20.1 | 118.1 | 0.78 | 12.1 |
| 8 | 15.9 | 188.6 | 0.55 | 14.1 |

- **Acceptance.** About 80% of first drafts are accepted, and about 65% of second drafts after an accepted first. So a
  first draft row returns 0.8 tokens and a second 0.5 tokens.
- **Second drafts.** At 4 streams a second draft costs about 23 ms a token (12.1 / 0.52), above the plain 20.1, and at
  8 streams about 27 ms against 15.9. At 2 streams it costs about 18 ms against 28.7, so it pays. Hence N=4.
- **First drafts.** At 8 streams a first draft costs about 17.6 ms a token (14.1 / 0.8) against 15.9 plain. That is
  why drafting cannot pay at 8 streams by depth alone: a drafted row must cost under about 12.7 ms served.
- **What the round loop already does.** It prices each stream's drafts and gives few to streams that accept little.
  At 8 streams only about 5% of stream rounds verified two drafts and 36% one (the x8 streams' `windows by drafts`
  lines). Capping at one removes the 5%; my estimate is about 1% at 8 streams (about 61 tok/s) and a few percent at 4.
  These are estimates from one run's stats, not served numbers.
- **Where a row's 14 ms goes.** On one rank the kernels add about 5 ms a drafted row (m3's table: experts about 3.4 ms,
  KDA projections about 1.6 ms). The rest is the shared draft pass, the TP exchange and eager launches. CUDA graphs
  for shared rounds are the larger lever, and they were not built in this round.

## The pair kernel

`tf_tfq6_decode_a16_pair_*` (`zig/kernels/cuda/tfq6_pair.cuh`, launch in `zig/src/cuda/tfq6_pair.zig`) has four
warps a block. Each warp sums the outputs of two of the rows kernel's eight, so each rotated input read from shared
memory feeds twice the sums. Weights become floats by placing each byte in a float's mantissa and subtracting the
bias, which gives the same small integers as a conversion instruction at full arithmetic rate. Each output's sums run
in the one-row kernel's order, with the same split.

`ling-wide-bench` (`results/m4/ling-wide-bench.log`), one GB10 (nv01), microseconds a launch, rows kernel against pair:

| Matrix | 8 rows | 16 rows | 24 rows | 32 rows | 64 rows |
| --- | --- | --- | --- | --- | --- |
| KDA projection 4096 x 4096, 3 bits | 53.5 / 51.4 | 92.8 / 86.5 | 120.3 / 112.8 | 159.3 / 147.5 | 305.0 / 280.4 |
| MLA q 6144 x 4096 | 93.6 / 92.9 | 156.6 / 152.9 | 216.1 / 208.3 | 277.9 / 265.7 | 519.2 / 494.9 |
| Head 78592 x 4096 | 1143 / 1244 | 2169 / 2378 | 3183 / 3459 | 4276 / 4698 | 8433 / 9232 |
| Round's projections, ms | 28.4 / 27.3 | 46.4 / 43.8 | 60.4 / 57.3 | 79.4 / 74.9 | 150.2 / 140.1 |

- **Exactness.** Every row of every count from 1 to 64 equals its one-row launch, for all eight matrices.
- **What helped.** A first version with only the paired outputs was 1-2% faster (`results/m4/ling-wide-bench-first.log`),
  so shared-memory reads were not the limit. Dropping the conversion instructions gave the rest.
- **Where it runs.** Rounds of 9-64 rows, every A16 projection but the head, which is slower on four warps. Up to 8
  rows the two kernels are within a few percent, so the rows kernel keeps them.
- **Served effect, estimate.** The round's projections less the head drop about 3.5 ms at 24 rows and 2.6 ms at 16 on
  one rank. Against a drafted 8-stream round of about 190 ms that is about 2%: roughly 61.5 tok/s against 60.6. Each
  drafted row gets about 0.3 ms cheaper, which is not enough on its own for drafting to pay at 8 streams.

## Two-node run (ready, not started)

`gx10:~/ling32-adapt/multi.sh` (copy in `tools/m4/multi.sh`) copies the adapt binary from nv01 to gx10 and gx11 and
the M2 binary to gx11, checking each copy's hash. It then serves four arms through `serve4.sh`, which takes each
node's GPU lock: `busy4` (`TF_LING_MTP_DRAFTS_BUSY=4`), `pair` (`TF_LING_PAIR_ROWS=on`), `both`, and base (the M2
build). Each runs the release settings with `--decode-share 0.5` and 8 slots at 131,072, and `multi_probe.py` at 1, 2,
4, 6 and 8 streams, plain and drafted. Each arm checks concurrent == solo and drafted == plain, and every reply is
compared with base's. About 2 h once both GPU locks are free.

```
ssh gx10 'cd ~/ling32-adapt && nohup ./multi.sh > multi.log 2>&1 < /dev/null &'
```

Results go to `~/ling32-adapt/out/summary.txt`, with `ADAPT-DONE` last.

## What is left

- **CUDA graphs for shared rounds.** Not built. They are the most likely way to bring a drafted row under 12.7 ms.
- **The projection kernel's limit.** The KDA projection still adds about 3.9 us a row past 8 rows. The weight decode's
  integer work and shuffles are the next suspects; profile with Nsight Compute before another kernel.
- **The busy threshold.** N=4 comes from one run's stats; the two-node run measures it at 1-8 streams.
