# S8: fine-tuning the MTP drafter on the pack's own outputs

The MTP layer drafts 2 tokens a round and verification is exact, so a better drafter only raises acceptance. This
step builds the data and the trainer; the training run itself is the next step.

## The dump

`tf-cuda-test ling-tp DIR OUT --dump --ids SEQS [--mtp]` (TensorFold branch `ling32-mtpft`) runs the prompt pass alone
over each sequence in SEQS (u32 length, then its ids, repeated). Rank 0 writes `OUT/NNNNN.bin` a sequence, `TFLMD001`:

- The ids, and each position's final-norm hidden row in bf16 (4,096 values), which is the row the MTP layer reads.
- The pack's next-token distribution at each position as its top 32 (id, log-probability), taken from the full
  157,184-token logits.
- With `--mtp`, TensorFold's own MTP draft at each position the same way, for the parity check and the baseline.

An existing file is skipped, so a run resumes. A position takes about 8.5 KB, or 8.7 KB with `--mtp`. Reader: `read_dump` in `tools/mtpft/mtpft.py`.

## The data

`tools/mtpft/make_data.py` renders conversations with the checkpoint's chat template (thinking on for half), packs
each source into sequences of 2,048-4,096 ids and drops any sequence sharing a 32-id window with the 148 held-out rows.
It also writes a mask of assistant tokens, which the trainer weighs 1 against 0.25 for the rest.

| Source | What | Tokens | Assistant share |
|---|---|---:|---:|
| ise-uiuc/Magicoder-OSS-Instruct-75K | coding questions and answers | 1,600,873 | 44% |
| NousResearch/hermes-function-calling-v1 | tool calls in Ling's own format, agent turns | 1,200,051 | 19% |
| HuggingFaceH4/ultrachat_200k (test_sft) | multi-turn chat | 1,201,952 | 73% |
| local code (TensorFold, exllamav3, TFQ) | Zig, Python, CUDA files written out | 800,419 | 97% |
| wikimedia/wikipedia 20231101.en | articles as answers | 502,707 | 98% |
| wikimedia/wikipedia 20231101.zh | articles as answers | 303,434 | 99% |
| llamafactory/alpaca_gpt4_zh | Chinese instructions | 402,457 | 76% |
| **Total** | 1,942 sequences | **6,011,893** | |

The held-out set is the 148 rows of `gx11:~/ling32qg/rows/rows.jsonl` (100 wiki, 24 code, 24 agent; 303,104 ids),
dumped with `--mtp` and never trained on. In the function-calling source the tool lists in system prompts did not
parse into the template's `tools`, so those prompts carry the instructions without the tool schemas.

## The pilot

Four held-out rows (8,192 positions) on gx10 + gx11, TP=2, pack TFQ6-xt:

- The pack's top-1 equals the text's next token at 87% and 91% of positions; the top 32 hold 96-100% of the mass.
- TensorFold's MTP draft equals the pack's next-but-one top-1 at 82%, the acceptance proxy before fine-tuning.
- The dump ran at 370-430 positions a second, with the CPU taking each row's top 32.

## Parity

The torch MTP layer (`mtpft.py`, from the FP8 checkpoint's layer 72, its embedding and lm_head) against TensorFold's
MTP rows on the same four rows, 8,180 positions:

| | Value |
|---|---:|
| Top-1 equal, torch vs TensorFold | 94.0% |
| KL(TensorFold's draft, top 32 + tail, vs torch's) | 0.039 |
| Draft equals the pack's top-1, TensorFold (TFQ6 layer 72) | 81.9% |
| Draft equals the pack's top-1, torch (FP8 layer 72) | 83.4% |

The gap is the pack's own quantisation of layer 72: the torch layer reads the FP8 source, while the pack holds TFQ6.
The depth-2 draft agrees with the pack at 54% before training, against 85% at depth 1 on the smoke sequence.

## Generation job

`tools/mtpft/gen.sh full` on gx10, started 13 Dec 14:59: the held-out rows with `--mtp`, then the 1,942 training
sequences. It holds gx10's GPU lock for its life; each rank-1 container holds gx11's. gx10 has 44 GB free, so a mover
sends finished files to `nv01:~/ling32-mtpft/{heldout,data}/` every 5 minutes. Marker: `GEN-DONE` in
`gx10:~/ling32-mtpft/gen.txt`. At about 430 positions a second the whole job takes about 4 hours 10 minutes, ending
near 19:10 AEDT. About 51 GB lands on nv01.

## Trainer

`tools/mtpft/train.sh [RUN] [args]` on nv01 runs `mtpft.py train` in `inkspark-exl3:latest` under nv01's GPU lock.
It trains the layer's non-expert tensors: eh_proj, the norms, attention, router gate and the shared expert. The
routed experts, the embedding and lm_head stay frozen. The router bias only picks experts, so no gradient reaches it.

- The loss is KL from the pack's top 32 plus a tail bucket to the layer's draft, at depth 1.
- A depth-2 term, weighted 0.3, chains the layer's own output with the next token.
- Evaluation runs before and after training, on 40 validation sequences and on the 148 held-out rows.
- The defaults are 2 epochs, an accumulation of 4 sequences, lr 2e-5 with cosine decay, and AdamW.
- A smoke run of 3 steps took 6.3 s a 2,048-token step with depth 2. The full default run is about 3,900 sequence
  steps of about 3,100 tokens, which comes to roughly 9-10 hours; `--epochs 1` halves it.
- Output: `RUN/mtp72-trained-fp8.safetensors` holds the checkpoint's names with FP8 128x128 block scales, beside a
  bf16 copy, `train-log.json` and `train.log`. `TRAIN-DONE` ends the log.

## Into the pack

`tools/mtpft/pack.sh` (gx11, untested until a trained run exists) builds `Ling-3.2-flash-TFQ6-xt-mtpft`:

- In the pack, eh_proj and layer 72's MLA projections are TFQ6 in the dense shards. The norms, router weight, bias
  and g_proj sit in `residual.safetensors`. The shared expert sits in `moe_L72.tffp6` with the routed experts.
- The script makes a hard-linked overlay of the FP8 checkpoint whose index points layer 72's 28 trained tensors at
  `model-mtpft.safetensors`.
- It converts the dense side again with `tfq6-convert-cuda` (xt's rate plan, `--skip-experts --quality exact --a8`,
  as `conversion/kda30.sh`), then layer 72's experts with `tfq6-moe-convert-cuda` and `moe_trace.sh`'s flags.
- Every other file is hard-linked from TFQ6-xt, and the pack is copied to gx10.

## 14 Dec: served with the fine-tuned layer (pack Ling-3.2-flash-TFQ6-xt-mtpft, build ling32-prefill, final settings)

| One stream | Before (vfinal / prefill base) | Fine-tuned MTP layer |
| --- | --- | --- |
| Short, drafted greedy (7 prompts) | 41.0 | 41.3 (37.2-45.7) |
| Short, drafted sampled | 39.0 | 39.2 |
| 2 streams, drafted total | 36.0 | 38.9 |
| 128K drafted, mean of 3 requests | 34.4 / 35.0 | 35.9 (35.3-36.8) |
| 256K drafted, mean of 3 requests | 27.2 / 27.7 | 28.3 (27.2-30.0) |

Plain unchanged (26.1 short, 23.7 at 128K, 22.1 at 256K). Drafted == plain on every reply (22 short, 6 deep);
needle and follow-up FOUND. Gains are within run-to-run noise at short context and 2-4% at depth: the layer is
kept (no quality cost, never slower), the larger held-out gain on the second draft did not carry into served speed.
