# M5: shared rounds as CUDA graphs

Shared multi-stream rounds ran eager. This round measures how much of such a round is launch and idle time, and adds
an exact setting that runs shared rounds as CUDA graphs: `TF_LING_MULTI_GRAPHS=on`, off by default. On one GPU the
eager launch and idle time is only 3-7% of a round, and it barely grows with rows. Graphs therefore make plain and
drafted rounds faster by about the same milliseconds. They do not on their own bring a drafted row under the 12.7 ms
that drafting needs to pay at 8 streams.

Build: `/home/aj/code/tf-ling32-graphs`, branch `ling32-graphs`, 3 commits on `3f2c6dbe3e`. Built on nv01 in Docker
at `nv01:~/ling32-graphs/tf`. Host tests (`test-ling test-ling-host test-environment-host`) pass. Logs: `results/m5/`.

## What was built

- **Shared verify rounds.** With the setting on, `steps.shared` runs a round through `cuda.keyed_graph`. A graph is
  held for each mix of model, streams, total rows, each stream's KDA state copy and MLA chunk count. A round with a new
  mix of rows per stream or new slots records again and updates the held graph in place, which costs 0.1-0.4 ms on
  8 layers. Every stream's MLA calls run the round's widest chunk count, rounded up to 8, as the one-stream graphs do.
- **Shared draft pass.** The MTP layer's shared pass (`absorbSegs`) takes the same route, under its own keys.
- **Exactness.** A replay launches the same kernels with the same arguments. Graphs drop when scratch may have moved,
  on the same signal as the one-stream graphs. Rank 1 runs the same rounds and reaches the same keys.
- **Bench.** `tf-cuda-test ling-shared-bench DIR` keeps three groups of slots on the same prompts and rounds: eager,
  graphs, and graphs updated every round. It compares every round's logits byte for byte.

## What a shared round spends on launches (nv01, one GB10)

Layers 8-15 of the TFQ6-xt pack (seven KDA layers and one MLA, all MoE), whole width, release settings (KV8, grouped
experts, `TF_LING_MULTI=draft`). Milliseconds a round, median of 10. Launch and idle is eager minus replay.

| Streams | Rows a stream | Eager | Replay | Updated | Launch and idle |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 9.06 | 8.46 | 8.55 | 0.60 (7%) |
| 2 | 1 | 10.97 | 10.22 | 10.35 | 0.75 (7%) |
| 4 | 1 | 14.87 | 13.86 | 13.99 | 1.01 (7%) |
| 8 | 1 | 23.09 | 21.37 | 21.49 | 1.72 (7%) |
| 2 | 2 | 13.41 | 12.64 | 12.79 | 0.77 (6%) |
| 4 | 2 | 20.40 | 19.31 | 19.44 | 1.10 (5%) |
| 8 | 2 | 37.41 | 35.49 | 35.76 | 1.93 (5%) |
| 4 | 3 | 29.41 | 28.29 | 28.47 | 1.12 (4%) |
| 8 | 3 | 49.96 | 48.15 | 48.58 | 1.81 (4%) |
| 8 | 1 or 2, changing | 32.67 | 31.74 | 31.50 | 0.93 (3%) |

- **Exactness.** Every round's logits were byte-equal to eager's, replayed and updated, in all 16 cells.
- **Rows.** At 8 streams the launch and idle time is 1.7-1.9 ms whether a stream sends 1, 2 or 3 rows. The extra rows
  cost kernel time: 1.77 ms a row on these 8 layers when replayed.
- **Updates.** Recording a round again and updating the graph costs about as much as a replay plus 0.1-0.4 ms. With
  rows that change every round (last row), every round updates, and graphs still beat eager.
- **Draft pass.** Not measured: a layer cut loads no MTP layer. The two-node run covers it.
- **Method.** Nsight Systems is installed on nv01, but the driver limits GPU profiling to admins. A replay of the same
  round is the kernel time with almost no gaps, so eager minus replay gives the launch and idle time directly.

## Estimated served effect (estimate, not measured)

Scaled from 8 to 72 layers, launch and idle is about 8-17 ms of an 8-stream round on one GPU. A TP=2 rank launches
as many kernels, each about half as long, so its idle time is likely the same or larger. Taking about 10 ms (4
streams) and 15 ms (8 streams) off both arms of the 14 Dec run:

| Streams | Plain today | Plain, graphs | Drafted today | Drafted, graphs |
| --- | --- | --- | --- | --- |
| 4 | 49.7 | about 57 | 53.3 | about 58 |
| 8 | 63.0 | about 71 | 60.6 | about 66 |

- **Why drafting still loses at 8 streams.** The time graphs remove is the same in plain and drafted rounds, about
  0.25 ms a drafted row over 72 layers. Taking the same milliseconds off both arms helps plain slightly more.
- **What could change that.** The shared draft pass runs only in drafted rounds, so graphing it helps drafting alone.
  Its served cost is unknown until the two-node run's `ling mtp timing` lines.

## Two-node run (ready, not started)

`gx10:~/ling32-graphs/multi.sh` (copy in `tools/m5/multi.sh`) copies the graphs build from nv01 to gx10 and gx11 and
the M2 build to gx11, checking each copy's hash. It serves four arms through `serve4.sh`, which takes each node's GPU
lock: `graphs` (`TF_LING_MULTI_GRAPHS=on`), `all` (graphs, `TF_LING_MTP_DRAFTS_BUSY=4` and `TF_LING_PAIR_ROWS=on`),
`off` (the same build with graphs off) and base (the M2 build). Each uses the release settings, `--decode-share 0.5`
and 8 slots at 131,072, and runs `multi_probe.py` at 1, 2, 4, 6 and 8 streams, plain and drafted. Each arm checks
concurrent == solo and drafted == plain, and every reply is compared with base's. About 2.5 h once both GPU locks
are free. Run it after the M4 run (`~/ling32-adapt/multi.sh`), not beside it.

```
ssh gx10 'cd ~/ling32-graphs && nohup ./multi.sh > multi.log 2>&1 < /dev/null &'
```

Results go to `~/ling32-graphs/out/summary.txt`, with `GRAPHS-DONE` last.

## What is left

- **The served numbers.** Make the setting a release default only if every reply equals base's and both plain and
  drafted rise at 4 and 8 streams.
- **A drafted row's kernels.** At 8 streams an extra row costs about 16 ms of kernels across the whole model on one
  GPU, so about 8 ms on a rank. Drafting at 8 streams needs that cut, which means the KDA projections' arithmetic
  (M3) or fewer expert bytes.
- **The draft pass on one GPU.** A bench of the shared draft pass needs the whole model with its MTP layer, or a
  layer cut that also loads the MTP layer.

## Served on two Sparks (14 Dec 16:11-17:27; results/m5/served-summary.txt)

Total tok/s, 8 prompts x 512 tokens greedy, 8-slot serve, release settings with TF_LING_MULTI=draft and
--decode-share 0.5. Base is the ling32-m2 build; off is the graphs build with the new settings off.

| Streams | base plain | base drafted | graphs plain | graphs drafted | all plain | all drafted |
|---|---|---|---|---|---|---|
| 1 | 26.0 | 42.3 | 26.1 | 42.9 | 26.2 | 43.1 |
| 2 | 34.7 | 47.5 | 39.5 | 50.2 | 39.5 | 49.9 |
| 4 | 49.6 | 52.9 | 55.8 | 56.2 | 56.0 | 56.7 |
| 6 | 46.2 | 52.5 | 51.9 | 53.7 | 52.0 | 54.0 |
| 8 | 63.3 | 59.9 | 70.5 | 62.0 | 68.7 | 64.3 |

all = graphs + TF_LING_MTP_DRAFTS_BUSY=4 + TF_LING_PAIR_ROWS=on. Every arm passes concurrent == solo and drafted ==
plain; graphs, all and off each give 80 of 80 replies equal to base. Kept for the release: all (best drafted total
at 4 and 8 streams, +7% and +7% on base). At 8 streams drafting still trails plain by 6%.
