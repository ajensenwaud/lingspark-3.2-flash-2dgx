# Recon: Ling-3.2-flash on two DGX Sparks

Read-only findings, 9 December 2026. Everything here was read from the checkpoint headers, the TensorFold tree, the
earlier LingSpark (Ling-3.1-flash) project and the two Sparks. Numbers marked *estimate* are arithmetic, not
measurements.

## The checkpoint

- `inclusionAI/Ling-3.2-flash`, revision `e3042e5f03c61d012b1574a0956bb03b16f464fc` (published 7 December 2026). MIT,
  not gated. 71 files, 574.7 GB, FP8 e4m3 in 128x128 blocks (vision, embeddings, head and a few small projections in
  BF16), 54 shards.
- `model_type` `bailing_moe_v3_vl` (`BailingMoeV3VLForConditionalGeneration`): a vision wrapper around a
  `text_config` of `model_type` `bailing_hybrid`.
- **The text model is Ling-3.1-flash's shape.** Every architecture field in `text_config` matches
  `Ling-3.1-flash-1019`'s config: 72 layers (63 KDA, 9 gated MLA, one MLA every 8th layer), 4 dense layers, 512
  routed experts of width 1280, top-8, 1 shared expert, hidden 4096, 64 heads, vocab 157,184, rope theta 6,000,000,
  the same SwiGLU clamp list. The new fields are the vision token ids and `mrope_section` [8, 12, 12].
- MTP: layer 72 is an MTP layer (`eh_proj`, `enorm`, `hnorm`, MLA attention, its own 512 experts). The model card
  says the weights ship but MTP is off by default. `text_config` no longer declares `num_nextn_predict_layers`, so
  the engine has to detect the layer from its weights.
- Context: native window 262,144. The card's 1M comes from YaRN, factor 4 over 262,144, passed in as a config
  override (SGLang and vLLM recipes on the card). The 1M window is reached only through that override.
- Sampling (card): temperature 1.0, top_p 0.95, top_k 20. Thinking is on by default and can be switched off per
  request (`enable_thinking: false`).
- Derivatives already up: NVFP4, MXFP4, GGUF (IQ2_M, VQ), an oQ3h-with-MTP pack, uncensored variants. **No DFlash2 or
  other external drafter exists for Ling-3.2.**

### Parameters (from the headers, `checkpoint_census.py`, 572.6B in all)

| Part | Params | Note |
| --- | --- | --- |
| Routed experts | 555.7B | 69 MoE layers (68 + MTP) x 512 x 3 x 4096 x 1280. 547.6B without the MTP layer |
| Attention | 13.4B | 63 KDA (q, k, v, f, g, o projections, short convs) + 10 MLA (9 + MTP) |
| Shared experts | 1.09B | 69 layers |
| Other | 1.22B | word embeddings 0.64B (gathered), 4 dense MLPs 0.50B, norms |
| lm_head | 0.64B | not tied |
| Vision tower | 0.42B | 27 ViT blocks, width 1152, patch 16, 2x2 spatial merge, temporal patch 2, out 4608, then `linear_proj` to 4096 |
| Router | 0.15B | sigmoid, grouped (8 groups, top 4), expert bias, scale 2.5 |

- Active a token (main model, without MTP): 8.6B routed + 15.6B dense (attention, shared, dense MLP, router, head).
  That matches the card's 25B active. **Dense is about 74% of a token's weight reads** at 2.5-bit experts and 4-bit
  dense, so the dense bits set decode speed and the expert bits set memory size.

## KV and state budget

- MLA keeps a latent cache: 512 latent + 64 rope = 576 values, BF16 = 1,152 B a layer a token. With the 9 MLA layers
  plus the MTP layer, that is 11,520 B a token for the whole model. LingSpark splits the cache over the two ranks
  (`TF_LING_KV_SPLIT`), so **5,760 B a token a rank**.
- 1 x 1,048,576: **5.6 GiB a rank**. 8 x 131,072: the same 5.6 GiB, plus 8 states.
- KDA state per stream: 63 layers x 32 heads a rank x 128 x 128 x FP32 = 128 MiB a rank. 8 streams = 1 GiB.
- The context requirement is cheap on this model. Weights decide the fit.

## Bytes a token and ceiling (*estimate*, one rank of two)

`budget.py docs/budget-rank.json` (output in `docs/budget-rank.out`). The 112 and 150 GB/s bandwidths are the
skill's GB10 calibrations. Plain decode, one stream, short context, before drafting and without the time the ranks
spend talking to each other:

| Experts / dense bits | GB a token a rank | Weights a rank | Plain tok/s at 112 / 150 GB/s |
| --- | --- | --- | --- |
| 2.0 / 4 | 4.96 | 70.6 GiB | 23 / 30 |
| 2.25 / 4 | 5.09 | 78.5 GiB | 22 / 29 |
| 2.5 / 3 | 4.25 | 85.6 GiB | 26 / 35 |
| **2.5 / 4** | **5.23** | **86.5 GiB** | **21 / 29** |
| 2.5 / 5 | 6.20 | 87.4 GiB | 18 / 24 |
| 2.75 / 4 | 5.36 | 94.5 GiB | 21 / 28 |
| 3.0 / 4 | 5.49 | 102.4 GiB | 20 / 27 |

For comparison, LingSpark 3.1 measured 32-35 tok/s for one stream at a 1M window and short prompts, drafting with the
model's own MTP layer on a 2.71 bpw EXL3 pack (KDA at 4 bits). Plain decode there was about 23.5 tok/s.

Deep context is not cheap. Each round reads the MLA layers' latent cache: 9 layers x 1,152 B a key, half the keys a
rank = 5,184 B a context token a rank. That is 0.68 GB at 128K and 5.4 GB at 1M, about as much again as the weights.
LingSpark 3.1 measured 25.9 tok/s after a 128K prompt and 18.5 tok/s at about 900K.

## Memory fit (*estimate*, a rank)

MemAvailable on idle gx11: 116.9 GiB; on idle gx10: 117.5 GiB. Budget is 114 GiB a
rank, 8 GiB overhead and at least 6 GiB headroom.

- 2.5-bit experts / 4-bit dense: weights 86.5 + KV 5.6 + state 0.1 + overhead 8 = 100.3 GiB, **13.7 GiB free at 1M**;
  12.9 GiB free at 8 x 128K. Fits comfortably.
- 2.75-bit experts: about 5.7 GiB free. Too tight.
- 3.0-bit experts: does not fit at 1M.
- **Expert ceiling: about 2.5 bpw on average. Whole pack about 185 GB (172 GiB), half on each Spark.** For scale,
  LingSpark 3.1's 197 GB pack left about 7 GiB free a Spark at 1M.

## Engine: TensorFold

- `ashhart/TensorFold` main at `c7c8c31c7` (9 December 2026). Latest tag v1.4.0 (`ebc4d296e`, 7 December), on main.
- **Ling on main:** the `ling` family is there for CPU and Metal only (Ling-3.0-tiny: KDA, MLA, routing, GGUF).
  It has no CUDA forward. Its config parser accepts only `bailing_hybrid` / `BailingMoeV3ForCausalLM`.
- **Ling-3.1-flash on CUDA is PR #2340** (ours, `ling-850-f`, +9,326 lines): EXL3, one or two GB10s, copy drafts,
  prompt cache. The maintainer marked it READY on 7 December and will resolve the merge conflicts himself. As
  submitted, it caps the context at 262,144 and refuses `rope_scaling`. The YaRN 1M path is only in LingSpark's own
  patches (`~/projects/lingspark-2dgx/docs/ENGINE.md`).
- **TFQ on CUDA:** TFQ v6 (TFP6) has shared CUDA MoE kernels (`zig/kernels/cuda/tfq6_moe.cuh`, rates 1.5 to 6.0
  bpw in 0.5 steps, mixed rates per 128-row block). Qwen4 and ERNIE 5.5 load TFQ6 routed experts on CUDA, with each
  rank on its half at two ranks. ERNIE's #6789 is the closest template. The converter is the external `tfq`
  (`ashhart/TFQ`): `--target-gib`, `--fit`, `--node R/N`, data-free or Hessian-calibrated, `--quantize-vision`. It
  isn't installed on gx10 or gx11.
- **Vision on CUDA:** `qwen3_5`, `gemma4` and `hy4_flash` serve image input through `cuda_vision_offer`. Ling's tower
  is a Qwen3-VL-style ViT (`qwen3_moe_vit`) with no deepstack and an external `linear_proj`. That is likely close to
  `qwen3_5`'s tower. Not checked yet.

### Blockers

1. **The VL wrapper is refused.** `zig/src/families/ling/config.zig:382` requires `model_type` `bailing_hybrid` at the
   top level. Ling-3.2 nests it under `text_config`. Fix: read `text_config` when the top level is
   `bailing_moe_v3_vl`. Small.
2. **No CUDA Ling on main.** Everything depends on #2340 landing. Fix: wait for the merge and stack on it, or carry it
   as a patch the way LingSpark did. No code from us.
3. **TFQ isn't a Ling format.** #2340 reads EXL3 and BF16 and refuses FP8 and NVFP4. Fix: load routed experts from
   TFQ6 shards through `tfq6_moe.launchMoe`, as ERNIE #6789 does. Dense weights also need a TFQ (or other) path.
   Medium.
4. **1M is refused.** #2340 refuses `rope_scaling` and contexts past 262,144. Fix: upstream LingSpark's YaRN patch
   (config fields, MLA rope frequencies, softmax mscale). Small to medium.
5. **MRoPE.** `mrope_section` [8, 12, 12] splits the MLA layers' 32 rope pairs into time, height and width. For text,
   all three positions are equal, so it reduces to the plain rope and text output is unchanged. Image and video
   tokens need 3D positions, combined with YaRN at 1M. KDA layers have no rope. Medium.
6. **Vision tower and processors.** The ViT, the 2x2 merge, `linear_proj`, image and video preprocessing (resize,
   patching, frame sampling), placeholder expansion and the chat template's vision tokens. Large. This is the
   biggest new piece.
7. **MTP drafter.** #2340 doesn't load layer 72. Fix: load it as a draft head (MLA, its own experts, `eh_proj`) and
   verify through the existing draft path. Medium.

### Not blockers

- KDA, gated MLA, grouped sigmoid routing, the SwiGLU clamp, TP=2 over RoCE, the prompt cache and CUDA graphs are all
  in #2340 and in LingSpark 3.1's measured build.
- Splitting the KV cache over the ranks already exists in LingSpark (`TF_LING_KV_SPLIT`).
- Disk: gx11 has 3.0 TB free and gx10 704 GB, enough for the 575 GB source plus the pack.

### Not checked

- How ERNIE's TFQ6 path stores dense (non-expert) weights, and whether TFQ6 dense kernels exist on CUDA for this
  family's shapes.
- Whether `qwen3_5`'s CUDA vision tower matches Ling's ViT block for block (position embeddings, merger, video).
- TFQ converter support for `bailing_moe_v3_vl` (names, the MTP layer, the vision tower left in BF16).
- gx10's idle MemAvailable.
- Prefill speed at 1M. LingSpark 3.1 took about 85 minutes to read a 900K-token prompt. Follow-up turns reuse the
  cache (7-8 s).
