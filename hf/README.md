---
license: mit
base_model: inclusionAI/Ling-3.2-flash
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - tensorfold
  - tfq
  - dgx-spark
  - gb10
  - mixture-of-experts
---

# Ling-3.2-flash TFQ6, 2.61 bits a weight

inclusionAI's [Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) quantised to TensorFold's TFQ6
format, sized to serve on two NVIDIA DGX Sparks (GB10) with tensor parallelism. It is the pack the [LingSpark 3.2](https://github.com/ajensenwaud/lingspark-3.2-flash-2dgx)
recipe serves; the recipe's README has the full speed and quality tables.

## What is in it

- 187 GB in all, 2.61 bits a weight over the model's 572.6B parameters. Routed experts are 2.53 bits a weight on
  average, placed by a routing trace; attention, shared experts and the head keep more bits.
- Ling's MTP layer (layer 72) fine-tuned on the pack's own outputs, for drafting: first draft kept 78% of the time,
  second 62%, on held-out text.
- The vision tower and its projection in bf16 (`vision/model.safetensors`), for picture and video input.
- The checkpoint's tokenizer, chat template and processor config.

## Measured on two DGX Sparks (14-15 Dec 2026)

- One conversation, 1M window: 43 tok/s with drafts and 26 plain on short prompts; 33-35 tok/s with drafts at 128K.
- 1M context: a 900K-token conversation decodes at 16 tok/s and found a planted fact.
- GSM8K, 500 questions, thinking on: 97.0%.
- Against the FP8 release: KL 0.161 on Wikipedia, 0.065 on code.

## Serving

The pack needs TensorFold with the Ling-3.2-flash patches; it does not load in transformers or vLLM. Use the
[LingSpark 3.2 recipe](https://github.com/ajensenwaud/lingspark-3.2-flash-2dgx) (Docker, `start.sh` / `stop.sh`, 1M x 1 or 8 x 128K).

## Licence and credits

MIT, as the original model. Thanks to inclusionAI for Ling-3.2-flash and to Ash Hart for
[TensorFold](https://github.com/ashhart/TensorFold).
