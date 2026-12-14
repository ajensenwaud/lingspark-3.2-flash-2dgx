# LingSpark 3.2 v1

LingSpark 3.2 serves inclusionAI's Ling-3.2-flash on two DGX Sparks with TensorFold, from a TFQ6 pack at 2.61 bits a
weight, with pictures, video, tool calls and a 1M context window. It passed its release gate on 14-15 Dec 2026.

## What ships

- **Recipe.** `start.sh` and `stop.sh` run both ranks in Docker, with a GPU lock and a memory guard on each Spark.
  `SHAPE=1m` (the default) serves one conversation of 1,048,576 tokens, and `SHAPE=8x128k` serves eight of 131,072.
- **Engine.** TensorFold main with 63 Ling patches in `patches-zig/`: TFQ6 packs on two ranks, YaRN to 1M, MTP
  drafts, several streams at once, kept prompts, pictures and video.
- **Pack.** TFQ6 at 2.61 bits a weight, 174 GB, with Ling's MTP layer fine-tuned on the pack's own outputs.
- **Image.** TensorFold built on the base image, with a decode-only FFmpeg for video input.

## Pinned versions

| | |
|---|---|
| TensorFold | `ac51fc065e699532d6b3dffc13096bd1ad6d5899` (main, 9 Dec 2026) |
| Patched tree | `401e05f0379fa0954bfefcce3d6e1de84988156a`, from branch `ling32-release` at `4c4145107b` |
| Image | `lingspark32:401e05f0379f-video` on `qwen4spark-zig:0.17.0` |
| FFmpeg | 9.0.2, static, decode-only, LGPL 2.1 or later |
| Pack | `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw`; revision not pinned until the upload is final |

## Measured

| | Result | Run |
|---|---|---|
| One stream, short prompts, greedy, 1M window | 42.8 tok/s with the drafter, 25.7 plain | shipped image, 14-15 Dec |
| One stream at 128K / 256K, with the drafter | 35.9 / 28.3 tok/s | build `ling32-prefill`, 14 Dec |
| Cold 524K prompt at the 1M window | read in 2,028 s, then 18.9 tok/s | build `ling32-prefill`, 14 Dec |
| Eight streams, short prompts, total | 68.7 tok/s plain, 64.3 with the drafter | build `ling32-graphs`, 14 Dec |
| GSM8K, 500 questions | 97.0% (485) | shipped image, 14-15 Dec |
| KL divergence from the FP8 release, Wikipedia / code | 0.161 / 0.065 | the pack, teacher-forced, 13 Dec |

Pictures and video were answered correctly on two Sparks with the same prompt token counts as the checkpoint's own
processor, and drafted replies equal plain ones.

## Known limits

- Only the GSM8K score and the short one-stream row ran on the shipped image. The rest of the speed set needs a run
  on it.
- At eight streams the drafter is about 6% slower than plain decoding.
- Cold long prompts are slow: 34 minutes for 524K tokens.
- Video frames that need resizing use a slightly different bicubic filter from the checkpoint's.
- Answer agreement with the FP8 model on OmniDocBench and video questions has not been measured.
- `scripts/fetch_pack.sh` refuses to run until the pack's revision is pinned in `scripts/config.sh`.

## Credits

inclusionAI for the model, Ash Hart for TensorFold, and Tech2Wild for the vLLM recipe whose ideas shaped our serving
work. See `CREDITS.md`.
