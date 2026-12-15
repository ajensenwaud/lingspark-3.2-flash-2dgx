# PR texts 7-17

Shared `<details>` block, the same in every body from 7 to 17:

```
<details><summary>Setup</summary>

- **Model.** `inclusionAI/Ling-3.2-flash` at `e3042e5f`, served from the TFQ6 pack
  `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66` (2.61 bits a weight, with the fine-tuned MTP layer).
- **Hardware.** Two GB10s at TP=2 over RoCE, CUDA 13.0 kernels; one GB10 for the kernel and layer tests.
- **Lint.** On every head the lean checker counts 44 problems, as on #2340, and `zig fmt` is clean.
- **Host tests.** `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass on every head.
</details>
```

---

## 7. Ling-3.2-flash: Read the model's config and find its MTP layer

```markdown
Serving Ling-3.2-flash with the Ling family on CUDA stops before any weights load. Its config wraps the text model
inside a vision config and leaves out the MTP layer that the checkpoint ships, so the family finds neither. This PR
fixes that.

Stacked on #2340; only the three commits above it are new.

**What this changes**
- **Config.** The family reads the text model from the config's `text_config` and accepts Ling-3.2-flash's model type.
- **MTP layer.** The loader finds the MTP layer from its weights when the config leaves it out. Nothing drafts with it
  until a later PR.

**Checks**
- **Tests.** One host test parses the published config from an exact copy, and another finds the MTP layer that the
  config leaves out.

<details><summary>Setup</summary> … </details>
```

## 8. Ling-3.2-flash: Load TFQ6 packs on CUDA

```markdown
Ling-3.2-flash at 2.6 bits a weight is published as a TFQ6 pack, which the Ling family on CUDA cannot read. TFQ6
keeps the weights in its own shard files beside the config, a layout the family's loader does not know. This PR
teaches the loader to read them.

Stacked on #7; only the commit above it is new.

**What this changes**
- **Loading.** The loader reads a pack's projections and experts whole for one GPU, or cut in half for two along
  whole 128-wide blocks.
- **Refusals.** A matrix that mixes rates inside it is refused by name. Until the next PR, the engine also refuses to
  run TFQ6 weights.

**Checks**
- **Tests.** Host tests cover the pack reader and its cuts for two GPUs.

<details><summary>Setup</summary> … </details>
```

## 9. Ling-3.2-flash: Run TFQ6 packs on CUDA

```markdown
Once a TFQ6 pack loads, the Ling family on CUDA still cannot run it. Nothing sends its matrices to main's TFQ6
kernels, and on two GPUs the model's KDA layers stay whole on each. This PR fixes that.

Stacked on #8; only the four commits above it are new.

**What this changes**
- **Kernels.** Projections and experts run on main's TFQ6 kernels. A prompt's rows use the int8 kernels when the pack
  allows it, and decode uses bf16 activations.
- **Two GPUs.** The KDA layers are cut in half across the two ranks, like the other layers.

**Results**
- **Decode.** On two GB10s, 64 greedy steps of the 2.6-bit pack give the same tokens and logits bytes on every row as
  the later PRs in this series do.

<details><summary>Setup</summary> … </details>
```

## 10. Ling-3.2-flash: Faster drafted decode on CUDA

```markdown
Decoding Ling-3.2-flash with drafts on two GB10s ran at 25-30 tokens a second. Every row of a verify window read each
TFQ6 weight matrix again, so checking four draft tokens cost nearly four plain steps. This PR makes a window read each
matrix once, which took drafted decode to 31.5-37.2 tokens a second.

Stacked on #9, with the commits of #1, #2 and #4 below its own; only the last three commits are new.

**What this changes**
- **Projections.** A window's rows run on the rows kernel from #1.
- **Experts.** A window's experts share one launch, and rows that pick the same expert share its decode (#2).
- **Routing.** The router's partial sums go straight into the routing kernel from #4.

**Results**
- **Same output.** On two GB10s, every row of a four-row window has the same token and logits bytes as plain decode,
  over 64 steps.
- **Kernels.** On one GB10 the TFQ6 rows kernels pass their contract test, 56 of 56 expert cases equal the one-row
  launches, and every planted control fails as it should.

<details><summary>Setup</summary> … The speed figures are from the source branch, measured with the same kernels.
</details>
```

## 11. Ling-3.2-flash: Add the MTP drafter

```markdown
Serving Ling-3.2-flash, a reply only gets drafts when it repeats text from the context. The model ships an MTP layer,
a small extra layer that guesses the next tokens, but the server cannot use it. This PR drafts with it, two tokens a
round by default.

Stacked on #10; only the four commits above it are new.

**What this changes**
- **Drafts.** Each round the MTP layer drafts, and the model checks the drafts in one window.
- **Setting.** `--mtp-drafts` sets the drafts a round, up to 6, and 0 turns them off.
- **Depth.** Each stream times its own windows and drafts only as deep as those times pay for.

**Results**
- **Speed.** On two GB10s with `--mtp-drafts 2`, six short prompts decode at 43.6 tokens a second, against 26.2
  without drafts.
- **Same replies.** Every reply is identical with drafts on and off. The MTP layer's drafts are kept 64% of the time.

<details><summary>Setup</summary> … </details>
```

## 12. Ling-3.2-flash: Faster long context on CUDA

```markdown
Decoding Ling-3.2-flash at long context spends most of each token in attention over the cache, and reading a long
prompt spends much of its time building keys and values. The MTP layer also reads every key, so drafting slows as the
context grows. This PR speeds up all three.

Stacked on #11, with #3's commit below its own; only the last three commits are new.

**What this changes**
- **Decode.** Attention runs on the long-context kernel from #3.
- **Prompts.** A new kernel, `tf_ling_kvb`, builds each prompt chunk's keys and values on tensor cores.
- **Drafts.** `--mtp-window` sets how many of the newest keys the MTP layer reads, 8,192 by default.

**Results**
- **Same output.** On one GB10 the new kernel's 1.4 million outputs are bit for bit the same as the path it replaces,
  and a planted fault is caught.
- **Limits.** The kernel fits every SM from sm_80 to sm_121 under nvcc 13.0 and 13.3, and its contract records are
  filled.
- **Tests.** Host tests cover `--mtp-window` and its refusal for other families.

<details><summary>Setup</summary> … </details>
```

## 13. Ling-3.2-flash: Support a 1M context window

```markdown
The model card serves Ling-3.2-flash up to 1M tokens with YaRN, but the Ling family stops at 262,144. Past that, a
bf16 cache no longer fits beside the weights on each GPU of a pair. This PR adds YaRN behind `--rope-yarn` and, at
TP=2, splits the cache between the two GPUs past 262,144.

Stacked on #12; only the commit above it is new.

**What this changes**
- **YaRN.** `--rope-yarn 4` allows up to 1M tokens. Without it, a context past 262,144 is refused, so raising
  `--context` alone never changes a reply.
- **Cache.** Past 262,144, each GPU of a pair keeps every other 512-key chunk of the cache, so 1M fits in bf16.
- **Recipe.** `docs/recipes/ling-3.2-flash-cuda.md` gives the settings for one and two GB10s.

**Results**
- **Start.** With `--rope-yarn 4 --context 1048576`, two GB10s load the model with 12 GB to spare on the fuller one.
- **Speed.** Decode runs at 21.5, 18.2 and 13.8 tokens a second at 128K, 256K and 512K, and at 29.9, 24.9 and 17.6
  with drafts. Drafted replies equal plain ones.
- **Recall.** In a 512K prompt the model recalls a fact planted at about 393K, past the split.

<details><summary>Setup</summary> … </details>
```

## 14. Ling-3.2-flash: Faster decode with several streams

```markdown
When several conversations decode together on Ling-3.2-flash, only a lone stream drafts, and each stream reads the
expert weights on its own. A shared round also launches its kernels one by one. This PR lets every stream draft,
groups the streams' experts, and replays shared rounds as CUDA graphs.

Stacked on #13, with #5's commit below its own; only the last two commits are new.

**What this changes**
- **Drafts.** Every stream in a shared round drafts, in one pass of the MTP layer. With four or more streams, each
  drafts one token.
- **Experts.** Rows from different streams that pick the same expert share its decode (#5).
- **Graphs.** Shared rounds replay as CUDA graphs, with the same output as running them directly.

**Results**

| Streams | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| Total tokens a second, plain | 26.3 | 39.1 | 54.9 | 62.2 |
| Total tokens a second, drafted | 42.9 | 48.7 | 55.0 | 57.8 |

- **Same replies.** Every reply equals its plain reply when run alone.

<details><summary>Setup</summary> … </details>
```

## 15. Ling-3.2-flash: Keep each conversation's cache with many agents

```markdown
Running eight agents on Ling-3.2-flash, each kept conversation copied its cache rows aside, and the copies ran the
GPUs out of memory. A copy is needed only when another conversation takes the slot. This PR keeps those rows in the
conversation's own slot.

Stacked on #14; only the commit above it is new.

**What this changes**
- **Kept rows.** A kept conversation copies only its small recurrent state. Its cache rows stay in its slot.
- **Slots.** A returning conversation gets its own slot back, or one that no kept conversation needs.
- **Safety.** A write over a kept conversation's rows retires it, so it is never restored stale.

**Results**
- **Reuse.** On two GB10s, eight agents with 64K conversations each got their kept prompts back, 8 of 8.
- **Speed.** The eight decode at 53.6 tokens a second in total, or 47.9 with drafts. Drafted replies equal plain ones.
- **Reading beside decode.** A new 64K prompt read at 317 tokens a second while the other seven kept decoding with
  `--decode-share 0.5`.

<details><summary>Setup</summary> … </details>
```

## 16. Ling-3.2-flash: Add vision capability on CUDA

```markdown
Ling-3.2-flash ships a vision tower, which the Ling family on CUDA cannot load. The tower is main's Qwen tower with a
narrower first layer, and pictures and video need positions in time, height and width. This PR loads the tower and
gives pictures and video frames their positions, sampled and sized as the checkpoint does.

Stacked on #15; only the commit above it is new.

**What this changes**
- **Tower.** The family loads the tower through main's Qwen tower code.
- **Positions.** Pictures and video frames get their 3D positions, and a new kernel, `tf_ling_rope3`, applies them in
  the attention layers.

**Results**
- **Tower.** Against the checkpoint's own fp32 run, the tower's outputs reach a cosine of 0.9947 on a picture, 0.9996
  on an invoice and 0.9989 on a video clip. The checkpoint's bf16 run reaches 0.9923 and 0.9988 on the first and last.
- **Kernel.** `tf_ling_rope3` matches the plain rope and a float64 reference, and fits every SM under nvcc 13.0 and
  13.3.

<details><summary>Setup</summary> … </details>
```

## 17. Ling-3.2-flash: Accept images and video on the server

```markdown
With the vision tower loaded, the server still cannot send pictures or video to Ling-3.2-flash. A request's media never
reaches the model, and at TP=2 the second GPU never sees the tower's output. This PR fixes that.

Stacked on #16; only the commit above it is new.

**What this changes**
- **Server.** Image and video parts reach the model, and the server counts the tower's memory and a request's pixels.
- **Two GPUs.** The first GPU sends the tower's output to the second.

**Results**
- **Pictures.** On two GB10s, a red square and an invoice read 98 and 381 prompt tokens, as the checkpoint's processor
  does, and both are answered correctly.
- **Video.** A short clip is answered correctly, but reads 310 prompt tokens against the processor's 318. Main's Qwen
  video path groups frames the checkpoint's way, and #2340's base predates it.
- **Same replies.** Drafted replies equal plain ones in all three.

<details><summary>Setup</summary> … </details>
```
