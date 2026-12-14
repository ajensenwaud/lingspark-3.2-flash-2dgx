# LingSpark 3.2: Ling-3.2-flash on 2x DGX Spark (GB10) with TensorFold

inclusionAI's Ling-3.2-flash, a multimodal mixture-of-experts model with 560B parameters and 25B active a token, served
across two DGX Sparks with tensor parallelism. It runs on TensorFold's Zig engine (main plus 63 Ling patches in
`patches-zig/`) from our own TFQ6 pack at 2.61 bits a weight. Ling's MTP layer, fine-tuned on the pack's own outputs,
drafts tokens for speculative decoding.

Key settings: 2.61 bpw pack, 1M context for one conversation or 8 x 128K for agents, drafter on, pictures and video on.

## Running it

What you need:

- Two GB10 DGX Sparks joined by their CX7 ports (RoCE), with key login over ssh from the head to the worker.
- Docker with the NVIDIA runtime on both, and the base image `qwen4spark-zig:0.17.0` on the head.
- About 174 GB of free disk on each Spark for the pack, plus room for the image and the FFmpeg build.
- Nothing else on either GPU. At 1M the serve's lowest free memory was 5.4 GiB on one Spark.

Ports: 8888 (API), 29701-29702 (between the Sparks). Hosts, CX7 addresses and the RoCE device go in `scripts/local.sh`
(copy `scripts/local.sh.example`); every setting and its default is in `scripts/config.sh`.

```bash
scripts/fetch_pack.sh        # the pack from Hugging Face (pinned, about 174 GB) to both Sparks, every file checked
scripts/prepare.sh           # the image: TensorFold + patches-zig/ + FFmpeg, built here and copied to the worker
./start.sh                   # SHAPE=1m: one conversation of 1,048,576 tokens, OpenAI API on :8888
SHAPE=8x128k ./start.sh      # eight conversations of 131,072 tokens each
./stop.sh
```

`start.sh` refuses to start when either Spark's GPU lock is held, waits for the model to load (about 4 minutes) and
sends one warm-up request. `DRY_RUN=1 ./start.sh` prints both ranks' commands, and `./start.sh restart` stops first.

The pack: [ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw](https://huggingface.co/ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw).
`fetch_pack.sh` downloads the pack at the revision pinned in `scripts/config.sh` (`8a7dcb6`, 15 Dec 2026).

Settings in `scripts/config.sh` (override in `scripts/local.sh`):

- **Shape.** `SHAPE=1m` serves one conversation of 1,048,576 tokens; past the native 262,144 the engine turns on YaRN
  by itself. `SHAPE=8x128k` serves eight conversations of 131,072 tokens.
- **Drafts.** The MTP layer drafts two tokens a round. `MTP_DRAFTS=0` turns drafting off.
- **Memory.** A guard stops both ranks if either Spark falls under 4 GiB of free memory.

## What it serves

- **Chat.** `/v1/chat/completions` and `/v1/models`, model id `Ling-3.2-flash`.
- **Reasoning.** Thinking is on by default and arrives in `reasoning_content`. A request turns it off with
  `"chat_template_kwargs": {"enable_thinking": false}`.
- **Tools.** Requests with `tools` get OpenAI tool calls back, whole or streamed, with thinking on or off.
- **Pictures and video.** `image_url` parts, and `video_url` or `video` parts. Video frames are sampled and sized the
  way the checkpoint's own video reader does.

```bash
curl http://<head>:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Ling-3.2-flash", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Speed

Settings: the shipped image, 1M window, one conversation, short prompts, 512-token replies, greedy, 14-15 Dec 2026.

| | Plain | With the drafter |
|---|---|---|
| Decode, mean of 6 prompts | 25.7 tok/s | 42.8 tok/s (40.1-46.1) |

Settings: the shipped image, 1M window, one conversation, 512-token replies, greedy unless noted; short rows over 7
prompts, depth rows the mean of 3 requests; 15 Dec 2026 (results/final/drafts-summary.txt).

| Context | Plain | With the drafter | Reading the prompt |
|---|---|---|---|
| Short | 25.9 tok/s | 43.2 tok/s | |
| Short, temperature 1.0, top-k 20, top-p 0.95 | 26.0 tok/s | 41.2 tok/s | |
| 128K | 23.7 tok/s | 33.3 tok/s | 319 s cold (412 tok/s) |
| 256K | 22.1 tok/s | 29.0 tok/s | 426 s for the next 126K (296 tok/s) |

Settings: build `ling32-prefill` with the shipped pack, 1M window, one conversation, release settings, 512-token
replies, 14 Dec 2026.

| Context | Reading the prompt | Decode |
|---|---|---|
| 524K | 2,028 s cold (258 tok/s) | 18.9 tok/s |
| 900K | 2,721 s for the next 376K (138 tok/s) | 15.9 tok/s |
| 900K, follow-up turn | 8.8 s to the first token | 15.5 tok/s |

The model found a code planted in the middle of the 900K document, and a second fact in the follow-up turn.

Settings: build `ling32-prefill` with the shipped pack before its MTP layer was fine-tuned, a 262,144-token serve,
13 Dec 2026.

| Prompt | Time to first token | Reading the prompt |
|---|---|---|
| 4.6K | 9.3 s | 498 tok/s |
| 34K | 72.0 s | 478 tok/s |

Settings: the shipped image, SHAPE=8x128k, short prompts, 512-token replies, greedy, total tok/s over all streams;
every reply equals its solo reply and drafted equals plain; 15 Dec 2026 (results/final/streams-summary.txt).

| Streams | Plain | With the drafter |
|---|---|---|
| 1 | 25.9 | 42.3 |
| 2 | 39.2 | 47.9 |
| 4 | 54.8 | 57.1 |
| 6 | 50.9 | 52.8 |
| 8 | 68.6 | 62.6 |

Settings: build `ling32-keep` with kept rows in their slot and the release's decode share, eight conversations of
about 130K each, 512-token replies, 14 Dec 2026.

| | |
|---|---|
| Reading eight 130K prompts at once | 2,458 s |
| Decode, all eight at once, plain / with the drafter | 50.0 / 46.7 tok/s in total |
| Kept prompts reused on the next turn | 8 of 8 |
| A new 130K prompt beside seven decoding conversations | 394 s (330 tok/s); the seven decode at 3.0 tok/s each |

Performance varies for cold long prompts.

## Quality

Settings: the shipped image and pack at the 1M window, 14-15 Dec 2026.

| Task | LingSpark 3.2 | LingSpark 3.1, same items and settings, 64K window |
|---|---|---|
| GSM8K, 500 questions | 485 (97.0%, +-1.5) | 488 (97.6%) |

Settings: the pack against inclusionAI's FP8 release, 2,048-token rows scored on their second half, 13 Dec 2026. The
shipped pack adds the fine-tuned MTP layer, which these scores do not read.

| Text | KL divergence | Same top token | Perplexity against FP8 |
|---|---|---|---|
| Wikipedia, 100 rows | 0.161 | 88.6% | +6.8% |
| Code, 24 rows | 0.065 | 92.8% | +1.4% |

## Limits

- **Builds.** The 1M, short-prompt read, eight-agent and KL tables ran on earlier builds of the same patch series;
  the other tables and GSM8K ran on the shipped image.
- **Drafting under load.** At eight streams the drafter is slower than plain decoding: by 9% with short prompts and
  by 7% at 128K each. `MTP_DRAFTS=0` turns it off.
- **Long prompts.** A cold 524K prompt takes 34 minutes to read. While one conversation reads a new 128K prompt, the
  other seven drop to 42% of their decode speed.
- **Video.** Frames that need resizing use torch's antialiased bicubic, where the checkpoint uses OpenCV's, so their
  pixels can differ slightly. Token counts are the same.
- **Gaps.** Answer agreement with the FP8 model on document pictures (OmniDocBench) and video questions has not
  been measured.
- **Drafts a round.** Two. A third gained nothing at short context (+0.0% greedy, -0.8% sampled) and 1-2% at 128K
  and 256K (results/final/drafts-summary.txt), so the recipe keeps two.
- **Tool-call ids.** Two identical requests get the same tool-call ids, because TensorFold derives them from the
  request.

## Credits

Thanks to inclusionAI for Ling-3.2-flash, to Ash Hart ([@ashxhart](https://x.com/ashxhart)) for
[TensorFold](https://github.com/ashhart/TensorFold), and to Tech2Wild for
[Ling-3.2-flash-NVFP4-4x-DGX-Spark](https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark), whose ideas
shaped our serving work. Details in `CREDITS.md`.

## Licence

The recipe's own scripts are under the BSD 3-Clause licence in `LICENSE`. The model and the pack are under
inclusionAI's MIT licence. `patches-zig/` modify TensorFold and keep its Apache-2.0
licence. The image carries FFmpeg 9.0.2, built without GPL parts, under the LGPL 2.1 or later; see `NOTICE`.
