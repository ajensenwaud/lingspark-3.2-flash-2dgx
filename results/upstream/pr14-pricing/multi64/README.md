# PR 14 at 1, 2, 4 and 8 streams, 64K context

Head 14 `c5ed43b728` (the tree of `a1a3c4c4a9`, per-stream draft pricing), served at TP=2 on two GB10s with
`--parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5`, `multi_probe.py`, 512 tokens, greedy.

| Streams | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| Total tok/s, plain | 26.06 | 39.29 | 55.46 | 70.07 |
| Total tok/s, drafted | 42.53 | 47.76 | 55.37 | 66.19 |

- **Exactness.** Concurrent equals solo, and drafted equals plain: both gates PASS.
- **8 streams.** Drafting almost stops (about 24 drafts in 490 rounds a stream), yet drafted is 5.5% below plain.
  The cost left is the drafted mode itself, not the drafts: the MTP layer still runs every round to keep its own
  cache current. 4 streams are level (55.37 against 55.46).
- **122,880 context.** The same set at `--context 122880` (`multi-122880.txt`) gave 1, 2 and 4 streams (26.1 / 42.5,
  38.5 / 44.6, 49.6 / 54.1) and then the memory guard stopped the pair in the 8-stream plain round, gx11 at 4,066 MiB
  free (`guard-122880.log`). Eight 128K-class streams need the 8-bit cache, which the upstream series does not carry.
