# M1: several streams at once (TF_LING_MULTI)

Today a round that holds several streams runs plain: only lone rounds draft, and each stream's draft pass runs on
its own. Rows past 16 would also leave the one-row expert kernels, so drafted shared windows were never exact. This
round builds two exact changes behind one switch, `TF_LING_MULTI` (off by default):

- `rows`: a shared round's routed experts run grouped by expert over every stream's rows, through a plan listed by
  one small block a layer (`tfq6_moe_plan.cuh`). The rows that pick one expert share one decode of its weights; each
  row keeps the one-row kernels' sums, so every row equals its own one-row launch, up to 64 rows (8 streams x 8).
- `draft`: `rows`, plus every stream of a shared round drafts. All streams' MTP passes run as one: their kept rows
  go through the MTP layer together, each step's head reads one row a stream in one launch, and the next step's rows
  go through the layer together (`draft_shared.zig`; rank 1 replays it from a new step kind).

Not built: long prompts cut into smaller chunks between other streams' decode steps (item 6, below).

Build: `/home/aj/code/tf-ling32-multi`, branch `ling32-multi`, 4 commits on `9d11691da` (`e0cda874e`, `c18891e1e`,
`276cdce88`, `b262012fe`). Built on nv01 in Docker; the serve binary is on gx10 and gx11 at
`~/ling32-multi/tf/zig-out/native`.

## Measured on one GB10 (nv01), kernels at a rank's shapes

`tf-cuda-test ling-multi-bench` (log `results/m1/multi-bench.log`): routed experts a layer (512 experts, 4096 -> 640 a rank, 2.5 bits), us, median of
7, arms alternating. Streams pick independently; within a stream each row shares 3 of its 8 picks with the row
before. Floor: the round's distinct experts at 210 GB/s.

| Streams x rows | Distinct experts | Floor | Wide (today) | Plan | Plan == one row |
| --- | --- | --- | --- | --- | --- |
| 1 x 1 | 8.0 | 93.7 | 123.4 | 127.2 | yes |
| 2 x 1 | 15.9 | 186.2 | 225.5 | 222.3 | yes |
| 4 x 1 | 31.3 | 365.9 | 385.2 | 385.5 | yes |
| 8 x 1 | 60.6 | 709.0 | 710.3 | 700.3 | yes |
| 1 x 3 | 17.9 | 209.6 | 265.8 | 252.9 | yes |
| 2 x 3 | 35.5 | 416.0 | 495.1 | 447.8 | yes |
| 4 x 3 | 68.1 | 797.6 | 942.1 | 814.4 | yes |
| 8 x 3 | 127.0 | 1486.8 | 1833.8 | 1461.8 | yes |

- Plain rounds gain nothing: streams rarely share an expert (8 streams: 60.6 distinct of 64 picks), and the wide
  launch already runs at the floor there.
- Drafted rounds gain: consecutive rows of one stream share experts. Over 68 MoE layers that is 3.2 ms a round at
  2 streams, 8.7 ms at 4 and 25.3 ms at 8 (an estimate from the bench, not a served number).
- The KDA projection (4096 x 4096, 3 bits) on the rows kernel: 37.8 / 40.9 / 46.2 / 53.8 / 96.8 / 123.9 / 161.5 /
  307.2 us at 1 / 2 / 4 / 8 / 16 / 24 / 32 / 64 rows. The kernel reads the weights once per 8 rows, so a 24-row
  round (8 streams drafting 2) pays the projections about 3.3 times. That is the next cost to cut (below).

Gates on one GPU: `ling-lanes` on layers 0-7 passes all 100 checks with `TF_LING_MULTI=off` and `=draft` (two and
three streams against their solo runs, drafted == plain, chunked prompts beside decode). With layers cut the MTP
layer does not load, so this checks the planned experts only; the shared draft pass is checked by the served run.
Host tests (`test-ling test-ling-host test-environment-host`) pass.

## Owed: the two-node run

`gx10:~/ling32-multi/multi.sh` (copy in `tools/m1/`) serves the multi build with `TF_LING_MULTI` off, draft and
rows, then the release build, each with 8 slots on the mtpft pack and the release settings, and runs
`multi_probe.py` at 1, 2, 4 and 8 streams, plain and drafted, 512 tokens greedy, eight prompts. It prints aggregate
and per-stream tok/s and two gates: every reply equals its prompt's solo plain reply, and drafted replies equal it
too; then how many replies of each arm equal the release build's. It takes both GPU locks itself (serve4.sh).
Start: `ssh gx10 'cd ~/ling32-multi && nohup bash multi.sh > multi.log 2>&1 &'`; results in
`~/ling32-multi/out/summary.txt`, `MULTI-DONE` last. About 1 h once the locks are free.

`draft` becomes the default only if it is faster than `off` at 2-8 streams with both gates passing.

## Left

- Item 6, prompt chunks between other streams' decode: the serve already reads a prompt a chunk at a time with
  other streams' rounds between, but at the engine's chunk size, because a smaller cut changes the prompt's bits
  (prompt passes are not chunk-invariant). Smaller chunks need chunk-invariant prompt kernels first.
- Rows kernel past 8 rows a weight read, with each row's split-K order unchanged: at 24 rows it would save most of
  the ~50 ms the projections add (estimate from the bench above).
- Shared windows still run eager (no CUDA graph); graphs keyed by total rows and bucket are the next host-side lever.
- The cost table for shared forwards (41.5 + 9 ms a row) is an estimate; replace it with timed values from the
  served run's `ling mtp timing` lines.
- A trimmed draft vocabulary (`TF_LING_DRAFT_VOCAB`) falls back to per-stream passes; the release does not use it.

## Served on two Sparks (14 Dec, 08:01-09:10; results/m1/served/summary.txt)

Total tok/s, 8 prompts x 512 tokens greedy, release pack and settings. Base is the release build (ling32-prefill).

| Streams | base plain | base drafted | MULTI=draft plain | MULTI=draft drafted | MULTI=rows drafted |
|---|---|---|---|---|---|
| 1 | 26.1 | 42.4 | 26.2 | 42.9 | 42.8 |
| 2 | 34.8 | 37.2 | 34.9 | **47.3** | 46.7 |
| 4 | 49.7 | 46.2 | 49.7 | **53.3** | 53.4 |
| 8 | 63.0 | 53.4 (off arm) | 63.0 | 60.6 | 60.0 |

Every arm passes concurrent == solo and drafted == plain; all 64 replies of the draft and rows arms equal the
release build's. Drafting for every stream (TF_LING_MULTI=draft) is kept: +27% at 2 streams, +15% at 4. At 8
streams drafting is still 4% below plain, so drafting should step aside at 8 busy streams.
