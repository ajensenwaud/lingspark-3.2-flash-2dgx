# First TFQ6 serve: Ling-3.2-flash at TP=2 (10 Dec)

Engine: `~/code/tf-ling32-tfq` branch `ling32-tfq` at `c04ed5ebb` (main `ac51fc065` + #2340 + config admission + TFQ6
loader). Pack: `~/models/Ling-3.2-flash-TFQ6` (experts 2.53 bpw, KDA 4, MLA/shared/head 5). Settings: gx10 rank 0 +
gx11 rank 1, context 32,768, one stream, greedy, thinking off, 256 tokens, `tools/serve2.sh`, `decode_probe.py`.

## Correctness

| Check | Result |
| --- | --- |
| Synthetic, TFQ6 vs bf16 of the dequantised pack, TP=1 | logits rel L2 1.8-3.3% (rows 0-5); bf16 rounding control (nearest vs truncate of the same weights) 2.6-4.0%; both first differ at row 9 |
| Synthetic, TP=2 cut vs TP=1 whole, same pack | 33/33 greedy tokens equal, worst rel L2 2.1e-2 |
| Real pack, 8 layers, TP=2 vs TP=1 | rel L2 7-9e-3 (rows 0-5), tokens equal to row 12 |
| Verify windows of 4 and 16 rows vs 1 row, TP=1 (synthetic and real 8 layers) | kept rows byte-identical |
| Real pack served, drafted vs `"draft": false` | identical text on 5 prompts; non-vacuous on two (agent 72/117 drafts accepted, rewrite 188/225) |

## Memory per rank

Engine count: model 88.54 GiB a rank. MemAvailable 117 -> 24 GiB on both nodes once loaded (includes a 6.3 GiB prompt
cache and the 0.63 GiB 32K window). Load took 270 s.

## Speed

| Prompt | Plain tok/s | Copy drafts tok/s |
| --- | --- | --- |
| chat, code, agent, report (256 tokens) | 22.8 (some runs 19.2-19.6) | 20.3-22.8 (no drafts proposed on chat/code) |
| rewrite a module (drafts accepted 188/225) | 19.5-22.5 | 30.4-32.5 |

Prompt processing: 297 new tokens in 3.37 s, about 88 tok/s. Main has no A16 prompt kernel for TFQ6, so prompt rows
run through the decode kernel one row at a time.

Decode kernels, one row, rank 0 (nsys, 8-layer TP=2 run):

| Kernel | Shape a rank | us | GB/s |
| --- | --- | --- | --- |
| KDA projection, 4 bpw | 4096 x 4096 | 39.7 | 211 |
| Dense MLP gate/up, 4 bpw | 5120 x 4096 | 60.7 | 173 |
| Experts gate+up, 8 picks, ~2.53 bpw | 8 x 2 x 640 x 4096 | 129.4 | ~103 |
| Experts down, 8 picks | 8 x 4096 x 640 | 41.4 | ~160 |
| Shared expert gate, 5 bpw | 640 x 4096 | 13.5 | 121 |
| Head, 5 bpw | 78592 x 4096 | 1152.6 | 175 |

At TP=1 the same KDA shape (8192 x 4096) runs at 225 GB/s and experts gate+up (1280 wide) at about 156 GB/s. The
640-wide gate+up launch fills 40 blocks on 48 SMs: about 8.8 ms of a 44 ms token.
