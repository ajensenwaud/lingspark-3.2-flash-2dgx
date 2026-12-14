# LingSpark 3.2: Ling-3.2-flash on 2x DGX Spark (GB10) with TensorFold

inclusionAI's Ling-3.2-flash, an MoE model (video/images) with 560B parameters and 25B active a token, served
across two DGX Sparks. It runs on TensorFold's inference engine from our own TFQ6 quants at 2.61 bits a weight. The recipe uses Ling's native MTP speculative decoding engine for accelerated decode.

## Running it

What you need:

- Two GB10 DGX Sparks joined by their CX7 ports (RoCE), with key login over ssh from the head to the worker.
- Docker with the NVIDIA runtime on both, and the base image `qwen4spark-zig:0.17.0` on the head.
- About 174 GB of free disk on each Spark for the pack, plus room for the image and the FFmpeg build.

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
`fetch_pack.sh` downloads the pack at the revision pinned in `scripts/config.sh` (`8a7dcb6`).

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

Settings: 1M window, one conversation unless noted, 512-token replies, greedy unless noted.

| | Plain | With MTP drafts |
|---|---|---|
| Decode, short prompt (tok/s) | 25.9 | 43.2 |
| Decode, short prompt, temperature 1.0 (tok/s) | 26.0 | 41.2 |
| Decode at 128K (tok/s) | 23.7 | 33.3 |
| Decode at 256K (tok/s) | 22.1 | 29.0 |
| Decode at 512K (tok/s) | 18.9 | |
| Decode at 900K (tok/s) | 15.9 | |
| Decode, 8 x 128K shape, 8 conversations, total (tok/s) | 68.6 | 62.6 |
| Prompt read, 128K cold (tok/s) | 412 | 412 |
| Prompt read, 512K cold (tok/s) | 258 | 258 |

## Quality

Settings: 1M window. GSM8K with thinking on; pictures and video greedy with thinking off.

| | LingSpark 3.2 | LingSpark 3.1 |
|---|---|---|
| GSM8K, 500 questions | 97.0% | 97.6% |
| KL divergence from FP8, Wikipedia | 0.161 | |
| Same top token as FP8, Wikipedia | 88.6% | |
| OmniDocBench page text, 100 pages, 1 - edit distance | 83.0 | |
| MVBench video, 100 questions | 72% | |

## Credits

Thanks to inclusionAI for Ling-3.2-flash, to Ash Hart ([@ashxhart](https://x.com/ashxhart)) for
[TensorFold](https://github.com/ashhart/TensorFold), and to Tech2Wild for
[Ling-3.2-flash-NVFP4-4x-DGX-Spark](https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark), whose ideas
shaped our serving work. Details in `CREDITS.md`.

## Licence

The recipe's own scripts are under the BSD 3-Clause licence in `LICENSE`. The model and the pack are under
inclusionAI's MIT licence. `patches-zig/` modify TensorFold and keep its Apache-2.0
licence. The image carries FFmpeg 9.0.2, built without GPL parts, under the LGPL 2.1 or later; see `NOTICE`.
