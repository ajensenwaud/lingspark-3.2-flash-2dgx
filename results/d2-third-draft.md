# D2: how often a third MTP guess would be kept

D1 found that a third MTP guess costs about 6 ms a round. It pays only if it is kept more than about half the time
after two kept guesses. I measured that rate on the held-out rows with the scorer behind the 78% and 62% figures.

- **Answer.** With greedy decoding, the fine-tuned layer's third guess is kept 60% of the time once the first two are
  kept. Sampled at the served settings (temperature 1.0, top-k 20,
  top-p 0.95), it is kept 59% of the time.
- **Verdict.** A third guess clears the bar, but only by a little. The d1 cost model predicts about 2-3% more speed
  greedy and less sampled, which matches the served short battery: 42.8 against 41.3 tok/s greedy, 39.5 against
  39.2 sampled.
- **Next.** `gx10:~/ling32-d3/run.sh` measures 2 against 3 drafts on the recipe at short context, 128K and 256K. It
  is ready and has not been started.

## The chain

148 held-out rows, 302,512 positions. P(d2 | d1) counts only positions where the first guess was kept, and P(d3 | d1,
d2) only those where both were. The bar is the third-guess rate at which 6 ms more a round breaks even on these
figures; d1's 52% used the served 2.27 tokens a round instead. The gain is the speed change the d1 cost model
predicts for a third guess (55.0 ms a round, 6 ms more with three guesses).

| Layer and decoding | P(d1) | P(d2 given d1) | P(d3 given d1, d2) | Tokens a round, 2 guesses | 3 guesses | Bar | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned, greedy | 78.5% | 67.6% | 60.0% | 2.32 | 2.63 | 48% | +2.5% |
| Fine-tuned, sampled as served | 72.4% | 65.2% | 58.8% | 2.20 | 2.47 | 51% | +1.5% |
| Fine-tuned, sampled at temperature 1.0 without top-k or top-p | 70.5% | 64.4% | 58.3% | 2.16 | 2.42 | 52% | +1.2% |
| Original, greedy | 78.1% | 53.5% | 40.0% | 2.20 | 2.37 | 57% | -3.0% |
| Original, sampled as served | 72.0% | 51.8% | 39.2% | 2.09 | 2.24 | 61% | -3.5% |

- **Same scorer.** With each depth fed the text's own tokens over every position, as `mtpft.py` scores, the
  fine-tuned layer keeps 78.5%, 62.5% and 51.9% at depths 1, 2 and 3. The original layer keeps 78.1%, 50.5% and 35.7%.
- **Conditioning.** Once two guesses are kept, the third is kept more often than its plain rate. Kept guesses mark
  easy text, so the chain rates sit above the plain ones at depths 2 and 3.
- **Fine-tuning.** The fine-tuned layer gains little on the first guess and most on the second and third.

## How it was measured

`tools/mtpft/d3score.py` ran on nv01 in `inkspark-exl3:latest` under nv01's GPU lock, about 9 minutes a layer.

- **Layer.** It uses `mtpft.py`'s torch layer and its scorer, carried one depth further. A third guess reads the
  second guess's output row and the token before it. It attends to the first-depth keys up to its position and to
  its own second- and third-depth keys, as a decode round does.
- **Weights.** The fine-tuned layer is run1's bf16 output over the FP8 checkpoint's layer 72. The served pack holds
  the same layer in TFQ6, which agreed with this torch layer on 94% of top-1 guesses in S8.
- **Greedy.** A guess counts as kept when it equals the pack's top-1. A position counts at depth 2 only when the text's
  next token equals the first guess, so the layer reads what a served round would feed it. That leaves 202,373
  positions at depth 2 and 123,069 at depth 3.
- **Sampled.** Exact verification keeps a guess with the pack's probability of it. That probability comes from the
  pack's top 32 at temperature 1.0, top-k 20 and top-p 0.95, weighted along the chain the same way.
- **Limits.** The rows are fixed text, not the model's own replies, and the chain only keeps positions where that
  text agrees with the guesses. The served test below is the deciding measurement.

## The served test, ready to run

`gx10:~/ling32-d3/run.sh` (copy in `tools/d3/run.sh`) runs the recipe as it ships: image
`lingspark32:401e05f0379f-video`, the fine-tuned pack and SHAPE=1m. For TF_LING_MTP_DRAFTS=2, then 3, it:

- **Start.** It waits for QUEUE9-DONE in `~/ling32-deep/queue9.out`, then for both nodes' GPU locks, then runs
  `./start.sh`.
- **Short battery.** `mtp_probe.py` runs 7 prompts on one stream, 512 tokens, greedy then sampled, each drafted and
  plain, so every drafted reply is checked against its plain twin.
- **Deep test.** `lc.py deep` runs 128K and 256K with three new requests a depth, drafted against plain, then the
  needle and the follow-up.
- **Output.** Results go to `~/ling32-d3/out/`, with a comparison in `out/summary.txt` and D3-DONE last. It took 14
  seconds end to end against a stand-in server; it has not touched a GPU.

Start it with `setsid nohup ~/ling32-d3/run.sh > ~/ling32-d3/run.out 2>&1 < /dev/null &` on gx10.
