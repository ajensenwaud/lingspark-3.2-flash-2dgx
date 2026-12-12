# S5: a cheaper MTP draft step

Build `ling32-draft` at `4fb144181` (on `2f2dba934`), built on nv01. Kernel numbers are from one GB10 (nv01) at a
rank's TP=2 shapes; served numbers are owed by `gx10:~/ling32-draft/run.sh` (not run yet).

## Where a draft's time goes

A served round at short context costs about 0.9 ms plus 2.25 ms a draft (`results/s1`), so two drafts take about
5.6 ms of a ~60 ms round. Measured parts, one GPU, `results/s5/tfq6.log` and `mla.log`:

| Part | Cost a draft step |
| --- | --- |
| A rank's half of the head (78,592 x 4,096 at 5 bits, 201 MB) | 1,102 us |
| The same, first 32,768 rows (84 MB) | 465 us |
| The same, first 16,384 rows (42 MB) | 235 us |
| The MTP layer's attention, 32 heads, 1 row, 2K keys | 39 us |
| ... 32K keys | 183 us |
| ... 128K keys (2-3 rows: 714-762 us) | 652 us |
| ... 256K keys | 1,277 us |

- **Head.** The head is half of every draft at short context: 1.1 ms of ~2.25 ms. The rest is the MTP layer's
  projections and experts, its two reduces, the head's gather and the host's pick.
- **Attention.** At short context the MTP layer's attention is negligible. It grows with depth like any MLA layer:
  a two-draft round reads it twice, about 1.4 ms at 128K and 2.6 ms at 256K. At 1M each rank reads half of 1M keys a
  step, about 5 ms a round.

## Token coverage for a trimmed draft vocabulary

TFQ6 packs the head in 128-row blocks, so a trimmed head takes whole blocks. The first n ids cover almost as much
as the best blocks by frequency (90.0% against 91.2% at 32K on a held-out quarter of the rows), and need no list,
so `TF_LING_DRAFT_VOCAB=n` keeps the first n ids. Share of next tokens below n on `gx11:~/ling32qg/rows/rows.jsonl`
(148 rows x 2,048 ids; `tools/s5/coverage.py`):

| n | wiki | code | agent | all |
| --- | --- | --- | --- | --- |
| 16,384 | 83.5% | 83.6% | 82.1% | 83.3% |
| 32,768 | 90.2% | 90.2% | 88.8% | 90.0% |
| 49,152 | 93.4% | 93.8% | 91.8% | 93.2% |
| 65,536 | 95.5% | 95.7% | 93.5% | 95.2% |

The best 32,768 ids picked one by one would cover about 94.7% (held-out estimate, capped by the sample), but they
spread over most of the head's blocks.

## What was built (default off)

- `TF_LING_MTP_WINDOW=n` (`928eb69d6`): the MTP layer's decode attention reads its newest n to n + 4,096 keys, on
  whole and split caches. The start moves in 4,096-position steps and is part of the graph key, so graphs hold.
- `TF_LING_DRAFT_VOCAB=n` (`001573564`): greedy drafts read a copy of the head's first n rows, whole on every rank,
  with no gather. Sampled drafts keep the whole head.
- `tfq6-rows-bench` times 16K and 32K draft heads (`4fb144181`).
- Host tests (`test-ling`, `test-ling-host`, `test-environment-host`): rc 0. Both benches PASS.

## Expected served effect

- **Window 8,192.** It saves about 1.3 ms a round at 128K (about +2%), 2.5 ms at 256K and about 5 ms at 1M. Its
  effect on acceptance is unknown; the served run decides.
- **Vocabulary 32,768.** It saves about 1.3 ms a round (+2%), but 10% of next tokens fall outside it. If acceptance
  drops by that share a draft, two-draft rounds lose more than they gain (about -5%). It is in the run as a check.
- Neither reaches 40 tok/s alone: drafting is about 9% of a short round. The verify rows (two extra rows at ~8 ms
  each) remain the larger cost.

## Owed

`gx10:~/ling32-draft/run.sh`: arms base, `TF_LING_MTP_WINDOW=8192`, `TF_LING_DRAFT_VOCAB=32768`, each as the short
battery (`~/ling32-exact/runs/vdr-*`) and 128K drafted (`~/ling32-draft/runs/d128-*`). Summary in
`~/ling32-draft/runs/run.txt`, marker `~/ling32-draft/DONE`.
