# D1: what a block drafter must accept to beat MTP

A block drafter guesses 6 to 8 tokens at once, so the model must check 7 to 9 rows a round instead of today's 3.
I measured what those extra rows cost and worked out how many tokens a round such a drafter must keep to beat the
MTP layer we serve today.

- **Answer.** At 6 guesses a block drafter must keep about 3.3-3.5 tokens a round at short context and 3.5-3.6 at
  128K. At 8 guesses it must keep 4.2-4.4 and 4.4-4.6. Today's MTP keeps 2.27 from 2 guesses.
- **Cost.** Each extra row costs about 4-10 ms on a rank, so a 9-row round takes about 100 ms against
  55 ms for today's drafted round. Checking 9 rows also has a step of its own: it costs about 17 ms more than 8 rows.
- **Recommendation.** Do not build the block drafter now. Published block drafters on similar MoE models clear this
  bar on code and maths. On chat and agent text they report about 3-3.5 tokens a round, which is at or below it.

## How it was measured

`tools/d1/vcost.sh` ran `tf-cuda-test ling-tp` from the release build (`ling32-release`, `4c4145107b`) on nv01 at
TP=1 with the release settings and graphs on. The pack was `Ling-3.2-flash-TFQ6-xt`. Each step verifies a window of
1-9 rows and keeps one; the number is the median of 64 steps after 8 warm-up steps (32 at 128K). Logs:
`results/d1/`.

- **Slices.** Layers 0-11 and 0-19, both with the dense layers. Their difference is 8 MoE layers, 7 KDA and 1 MLA.
  Layers 12-71 are 7.5 such groups, so the whole model at TP=1 is slice 0-11 plus 7.5 times the difference.
- **One rank.** A TP=2 rank reads half of every layer's weights and heads, so its extra time for extra rows is half
  the TP=1 extra. This checks out: it predicts today's drafted round at 54.9 ms against the measured 55.0 ms.
- **Drafts.** At short context the prompt and drafts are 2,048 ids of real text and the text's next ids. Every
  later row matched its own step byte for byte. Random drafts gave the same times within 0.7 ms (`rA.log`).
- **128K.** Slice 0-11 ran after a 131,072-id random prompt at 1, 3, 5, 7 and 9 rows. Its extra time over the same
  slice at 2,048 ids is the depth cost of its one MLA layer; the whole model has 9. This model overstates the depth
  cost of a plain token at 5.6 ms against 3.9 ms served, so the 128K bars below are about 0.1-0.2 tokens too high.
- **Commit.** The KDA state commit after a round is not timed here. It sits inside the measured
  served round, which anchors every estimate.

## The cost curve

ms, one stream. Rank extra is a rank's added time over a one-row forward. Served is the plain served token (38.3 ms
short, 42.2 ms at 128K) plus the rank extra, without drafting.

| Rows | Slice 0-11 | Slice 0-19 | Whole model, TP=1 | Rank extra, short | Rank extra, 128K | Served verify, short | Served verify, 128K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12.34 | 18.33 | 57.3 | 0.0 | 0.0 | 38.3 | 42.2 |
| 2 | 12.67 | 20.34 | 70.2 | 6.5 | 7.9 | 44.8 | 50.1 |
| 3 | 13.77 | 22.55 | 79.6 | 11.2 | 14.1 | 49.5 | 56.3 |
| 4 | 15.13 | 24.74 | 87.2 | 15.0 | 23.7 | 53.3 | 65.8 |
| 5 | 17.27 | 29.38 | 108.1 | 25.4 | 39.9 | 63.7 | 82.1 |
| 6 | 18.75 | 32.53 | 122.1 | 32.4 | 45.6 | 70.7 | 87.8 |
| 7 | 20.81 | 36.03 | 135.0 | 38.9 | 50.8 | 77.2 | 93.0 |
| 8 | 22.77 | 39.01 | 144.6 | 43.7 | 57.6 | 82.0 | 99.8 |
| 9 | 29.13 | 49.05 | 178.5 | 60.6 | 76.7 | 98.9 | 118.8 |

- **Rows 2-4.** These cost about 4-6.5 ms each on a rank. The grouped expert kernel covers windows of 2-4 rows.
- **Rows 5-8.** These cost about 5-10 ms each. The step from 4 to 5 rows is the largest before 9.
- **Row 9.** It adds 17 ms on a rank against about 5 ms for row 8. I have not checked why. Without that step, 8
  guesses would need about 0.5 fewer tokens a round.
- **128K.** Rows 4 and 5 add more at depth than at short context. The even rows at 128K are interpolated.

## The break-even

A block round is today's measured MTP round (55.0 ms short, 63.2 ms at 128K) with its two MTP drafts and 3-row
verify taken out, and the block's verify, a 0.9 ms host step and the drafter's X ms put in. Tokens a round include
the model's own token, so the ceiling is guesses plus one. The 128K bar assumes MTP keeps 2.27 tokens there too.

| Guesses | Rows | X ms | Round, short | Tokens needed, short | Round, 128K | Tokens needed, 128K | Ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 5 | 1 | 65.7 | 2.71 | 85.5 | 3.07 | 5 |
| 4 | 5 | 3 | 67.7 | 2.80 | 87.5 | 3.14 | 5 |
| 4 | 5 | 6 | 70.7 | 2.92 | 90.5 | 3.25 | 5 |
| 6 | 7 | 1 | 79.1 | 3.27 | 96.3 | 3.46 | 7 |
| 6 | 7 | 3 | 81.1 | 3.35 | 98.3 | 3.53 | 7 |
| 6 | 7 | 6 | 84.1 | 3.47 | 101.3 | 3.64 | 7 |
| 8 | 9 | 1 | 100.9 | 4.17 | 122.2 | 4.39 | 9 |
| 8 | 9 | 3 | 102.9 | 4.25 | 124.2 | 4.46 | 9 |
| 8 | 9 | 6 | 105.9 | 4.37 | 127.2 | 4.57 | 9 |

- **Earlier estimate.** The earlier figures of about 3.4 tokens at 6 guesses and 4 at 8 hold at short context.
- **Gain.** At 6 guesses and 3 ms, keeping 4.5 tokens a round gives about 55 tok/s against 41.3
  today. Keeping 3.3 gives about 41 tok/s, which is no gain.
- **A third MTP draft.** For comparison, a third MTP guess costs about 6 ms a round. It pays only if that guess is
  kept more than about 52% of the time after two kept guesses. That has not been measured.
- **Drafter cost at depth.** X is taken as fixed. A DFlash-style drafter reads the model's features over the whole
  context, so its own cost grows at 128K unless it reads a window.

## What published block drafters report

These are the authors' claims, not our measurements. Tokens a round count the model's own token. In DFlash a block
of 16 holds 15 guesses and a block of 8 holds 7.

| Source | Model | Setting | Code | Maths | Chat |
| --- | --- | --- | --- | --- | --- |
| DFlash paper, Table 3 | Qwen3-Coder-30B-A3B (MoE) | block 16, one B200, SGLang | HumanEval 8.09, MBPP 7.23, LiveCodeBench 6.42 | - | - |
| DFlash paper, Table 11 | Qwen3.5-35B-A3B (MoE) | DFlash, 8 requests at once | HumanEval 7.9 | Math500 7.2 | MT-Bench 5.4 |
| Same table | Qwen3.5-35B-A3B, its own MTP | MTP | HumanEval 7.1 | Math500 6.9 | MT-Bench 5.2 |
| DFlash paper, Table 8 | block-size ablation, 8-layer drafter | trained and run at block 8 | HumanEval 4.61 | Math500 5.21 | MT-Bench 3.29 |
| Same table | same | block 16 | HumanEval 5.29 | Math500 6.33 | MT-Bench 3.50 |
| TensorFold recipe for Qwen4-35B-A3B, one DGX Spark | MoE, DFlash2 | greedy | Rust 3.37-3.45 | maths prompts up to 5.0 | 2.3-3.5 across prompts |
| Same recipe | same | sampled | Rust 2.6-3.0 | - | - |
| Qwen3.8-27B FP8 on one DGX Spark | dense, DFlash2 block 8 | greedy | mean 4.61 over chat, code, maths and refactor | - | chat clearly lowest |
| DFlash2 write-up | Qwen3.8-27B | five benchmarks | DFlash2 4.80 against the model's MTP 4.28 | - | - |

- **DSpine.** I found no published acceptance figures for DSpine.
- **Same engine and hardware.** The closest case to ours is the TensorFold DFlash2 recipe for Qwen4-35B-A3B on one
  DGX Spark. It keeps 2.3-3.5 tokens a round greedy and 2.6-3.0 sampled. That is at or below our 6-guess bar.
- **Large-GPU figures.** The 7-8 tokens a round on code come from blocks of 16 on one B200, where checking 16 rows
  costs little more than checking one. On a GB10 each extra row costs 4-10 ms, so those blocks would not pay here.
- **Strong MTP.** Where a model ships a strong MTP head, as Qwen3.5-35B-A3B does, DFlash beats it by 0.2-0.8 tokens
  a round. Our fine-tuned MTP layer keeps 78% of first guesses and 62% of second ones, so the bar is already high.

## Recommendation

No-go for now. A DFlash2-style drafter costs about 10-12 days of both Sparks to train, and it only wins if it keeps
more than about 3.4 tokens a round at 6 guesses on our real mix of chat, agent and code. Comparable MoE drafters
report that on code and maths, but not on chat or agent turns, and the one same-engine case sits below it.

Two cheaper steps would lower the bar first. One is the row-9 step and the cost of rows 5-8 in the verify forward.
The other is a measured third MTP guess. Revisit the block drafter if a rank's extra row drops to about 3 ms, or if
the served mix becomes mostly code.
