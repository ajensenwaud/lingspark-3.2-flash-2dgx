# LingSpark 3.2

LingSpark 3.2 is Ling-3.2-flash on 2x DGX Spark with TensorFold.

inclusionAI's Ling-3.2-flash served across two DGX Sparks with tensor parallelism, one half of the model on each. The
model runs on TensorFold's Zig engine (main, plus our Ling commits in `patches-zig/`) from our own TFQ6 pack. Ling's
own MTP layer, fine-tuned for this pack, drafts tokens for speculative decoding.

The default serves one conversation with the model's full 1M-token context window. A second setting serves eight
conversations of 128K tokens each, for agents working in parallel.

## Speed and quality

TODO: the measured tables, filled from the release runs by an independent review.

- **Decode.** TODO: one stream and eight streams, plain and drafted; see `results/s7-overall.md`.
- **Prompt read.** TODO: tokens a second and time to first token by prompt length; see `results/s9-prefill.md`.
- **Drafter.** TODO: the fine-tuned MTP layer against the original; see `results/s8-mtpft.md`.
- **Quality.** TODO: the pack against the FP8 original.

## Requirements

- Two DGX Sparks joined by their CX7 ports, with key login over ssh from the first to the second.
- Docker with the NVIDIA runtime on both, and the base image `qwen4spark-zig:0.17.0` on the first.
- About 180 GB free disk on each Spark for the pack.

## Run it

```bash
cp scripts/local.sh.example scripts/local.sh   # node names, CX7 addresses, NCCL interface and RoCE device
scripts/fetch_pack.sh                          # the pack to both Sparks (not published yet)
scripts/prepare.sh                             # the engine image, built here and copied to the second Spark
./start.sh                                     # 1M context, one stream, on port 8888
SHAPE=8x128k ./start.sh                        # eight streams of 128K
./stop.sh
```

`start.sh` refuses to start when either Spark's GPU lock is held, waits for the model to load (about 4 minutes) and
sends one warm-up request. `DRY_RUN=1 ./start.sh` prints both ranks' commands. The API is OpenAI-compatible:

```bash
curl http://<first spark>:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Ling-3.2-flash", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Settings

All settings live in `scripts/config.sh`, and `scripts/local.sh` overrides any of them.

- **Shape.** `SHAPE=1m` serves one stream with 1,048,576 tokens of context; past the native 262,144 the engine turns
  on YaRN by itself. `SHAPE=8x128k` serves eight streams of 131,072 tokens.
- **Drafts.** The MTP layer drafts two tokens a round (`MTP_DRAFTS`, 0 turns drafting off), reading the newest
  8,192 keys only.
- **Memory.** The latent cache is kept at 8 bits and whole on each rank. A guard removes both ranks if either Spark
  falls under 4 GiB of free memory.

## Engine

`scripts/config.sh` pins TensorFold by commit (`TF_COMMIT`) and the patched result by git tree (`ZIG_TREE`).
`scripts/build-image.sh` checks out that commit, applies `patches-zig/`, refuses any other tree, and compiles the
engine into the image. `scripts/make-patches.sh <branch>` regenerates `patches-zig/` from a TensorFold branch and
updates both pins.

## Licence

TODO: licences of the recipe, the pack and the engine.
