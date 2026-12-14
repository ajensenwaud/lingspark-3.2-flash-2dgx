# Upstream plan: Ling-3.2-flash into TensorFold

Draft for Anders to review. Nothing here has been pushed, opened or posted.

## Where the work stands

- **Source.** The tested heads are `ling32-prefill` (`9d11691da`, the release text model), `ling32-vision`
  (`f8b20e31a`), `ling32-serve` (`0d80875fe`) and `ling32-multi` (`46fe09776`). `ling32-graphs` is left out.
- **Base.** All four sit on main `ac51fc065e` (9 Dec) plus #2340's head `536eb68b1`, merged as `c50b3560e`. Main has
  moved 1,224 commits since. A trial merge of the combined heads into main `bf6ef5563` conflicts in five shared
  lists: `docs/environment-names.md`, `docs/profiles.md`, `docs/recipes/README.md`, `zig/build/cuda_host_more.zig`
  and `zig/src/core/contract/registry_pending_test.zig` (plus `core/profile.zig`, `native/cuda_families.zig`,
  `tests/cuda/contract_family_sets.zig` and `tests/cuda/main.zig` merge with edits).
- **#2340.** Still open, labelled `synthena:needs-changes` and conflicting with main. On 5 and 7 December the
  maintainer wrote that the conflicts are his to resolve, that we should not rebase, and that what remains is his
  own two-GB10 device run. Everything for Ling-3.2 except the shared kernels stacks on it.

## Inventory

Lines changed (added + deleted) on top of #2340 merged with main `ac51fc065e`, for the four heads merged together.

| Area | Files | Zig src | Zig tests | CUDA | Other |
| --- | --- | --- | --- | --- | --- |
| TFQ6 kernels: rows decode, expert rows, grouping, plan | 12 | 297 | 301 | 752 | |
| MLA decode attention: rows form, 16-key stages, wide chunks, 8-bit cache | 5 | 197 | | 683 | |
| MoE glue top-k and GLM's router slices | 4 | 22 | 9 | 104 | |
| Ling family: config, TFQ6, MTP, YaRN, split cache, windows, streams, kept rows | 44 | 2,494 | 280 | 93 | 313 |
| Ling vision: tower adapter, 3D positions, MRoPE, pictures and video | 10 | 411 | 345 | 22 | |
| Server: Ling 3.2 reasoning and tool-call tests | 4 | 21 | 233 | | |
| Settings registry and its docs | 4 | 35 | | | 22 |
| Benches and `ling_tp.zig` | 6 | | 1,367 | | |
| **Total** | **89** | **3,477** | **2,535** | **1,654** | **335** |

"Other" is the 266-line Ling-3.2 config fixture and docs.

Against main alone (without #2340) the combined heads add 10,756 lines over 131 files: 7,473 Zig in `zig/src`,
6,962 in tests and 1,940 CUDA.

## What must go before upstream

Each item is either deleted or kept in the recipe as its own patch.

- **8-bit latent cache.** `TF_LING_KV8`, `mla_f8.cuh` and its launches are a lossy KV format, which the maintainer
  does not take, opt-in or not. The release runs with it on, so the recipe keeps it as a patch.
- **Rejected decode attention forms.** `TF_LING_ATTN` with `rows`, `k16` and `tiles`, and `mla_rows.cuh`. Only the
  default `k16w` (16-key stages on wide chunks) goes up.
- **Expert window arms.** `TF_LING_TFQ6_WINDOW` with `wide`, `rows`, `batched` and `fused`. The release runs `group`;
  that becomes the one path, with the one-row kernels as its fallback past four rows.
- **TFQ6 kernel arms.** `TF_LING_TFQ6_PROMPT` and `TF_LING_TFQ6_DECODE` (`dense`, `experts`, the A8 decode arm on
  the tensor-core kernel). The pack decides: A8 prompt rows, A16 decode.
- **Prompt key arm.** `TF_LING_MLA_PROMPT=lane`. Tensor-core prompt keys become the only path.
- **Several-stream arms.** `TF_LING_MULTI=rows` (no gain over `draft`) and `=wide` (only on `ling32-wide`, not in
  these heads). `draft` becomes the behaviour and the switch goes.
- **Diagnostic switches.** `TF_LING_GRAPHS` (graphs stay on, as in #2340) and `TF_LING_DRAFT_VOCAB` (bench only).
- **MTP logging.** The `ling mtp timing` and `windows by drafts kept` lines in the MTP pricing, and the extra
  start-up `std.log.info` lines in `native.zig`.
- **Benches.** `tfq6_rows_bench`, `mla_rows_bench`, `ling_vrow_bench`, `ling_multi_bench`, `ling_prefill_bench`
  and the timing half of the `ling_tp.zig` changes. Their row-equality checks move into contract tests; the timing
  stays in the recipe.
- **`TF_LING_YARN`.** The maintainer asked on #2340 that contexts past 262,144 need an explicit `--rope-yarn`, so
  raising `--context` alone never changes a reply. The environment switch becomes that flag.
- **Not present.** No `kda35` or mixed-KDA path is in these heads; the 3.5-bit KDA run was a pack experiment only.

Work that is missing rather than extra:

- **Kernel contract.** None of the new kernels has contract records yet: TFQ6 rows `r3`-`r12` and its mixed form,
  `moe_gu_half`, `moe_gu_finish`, `moe_gu_group`, `moe_down_group`, the plan kernels, MLA `k16`/`k16w`,
  `moe_glue`'s top-k, `tf_ling_kvb` and `tf_ling_rope3`. Each kernel PR needs its records, nvcc 13.0 and 13.3
  limits and a GB10 `SUMMARY` line.
- **A reduction-order change.** The 16-key MLA stages differ from main's tiles by 1.2e-4 to 2.4e-4. CONTRIBUTING
  asks for an FP64 reference per projection class before such a kernel lands.
- **Shared-path receipts.** Two edits change kernels other families run: the TFQ6 word loads (bit-equal by
  design) and narrow one-row experts splitting gate and up into their own blocks. Each needs main-against-branch
  token hashes and decode speed on an existing TFQ6 family.

## The series

Zig lines are changed lines in `*.zig`, tests included. The first two were cut and measured; the rest are
estimates from the source commits, after the clean-up above.

| # | Title | Base | Zig | CUDA |
| --- | --- | --- | --- | --- |
| 1 | TFQ6: Faster decode of several rows on CUDA | main | 363 | 213 |
| 2 | TFQ6: Faster MoE experts for several rows on CUDA | 1 | 120 (+~200 test owed) | 413 |
| 3 | MLA: Faster decode attention at long context on CUDA | main | ~310 | ~180 |
| 4 | MoE: Faster group-limited routing for a few rows on CUDA | main | ~40 | 104 |
| 5 | TFQ6: Faster MoE experts for several streams on CUDA | 2 | ~260 | 121 |
| 6 | Server: Test Ling-3.2-flash reasoning and tool calls | main | ~250 | |
| 7 | Ling-3.2-flash: Read the model's config and find its MTP layer | #2340 | ~190 | |
| 8 | Ling-3.2-flash: Load TFQ6 packs on CUDA | 7 | ~560 | |
| 9 | Ling-3.2-flash: Serve TFQ6 packs on one or two GB10s | 8 | ~450 | |
| 10 | Ling-3.2-flash: Faster drafted decode on CUDA | 2, 4, 9 | ~230 | |
| 11 | Ling-3.2-flash: Add the MTP drafter | 10 | ~480 | |
| 12 | Ling-3.2-flash: Faster long context on CUDA | 3, 11 | ~250 | 92 |
| 13 | Ling-3.2-flash: Add the 1M context window | 12 | ~420 | |
| 14 | Ling-3.2-flash: Faster decode with several streams | 5, 13 | ~230 | |
| 15 | Ling-3.2-flash: Keep each conversation's cache with many agents | 14 | ~180 | |
| 16 | Add vision capability to Ling-3.2-flash on CUDA | 15 | ~360 | |
| 17 | Ling-3.2-flash: Images and video on the server | 16 | ~520 | 22 |

The split latent cache (`TF_LING_KV_SPLIT`) is not in the table; see the open questions.

### Files by PR

1. `kernels/cuda/tfq6_rows.cuh` (new), `tfq6.cu`, `tfq6_common.cuh`, `src/cuda/tfq6.zig`,
   `tests/cuda/contract_tfq6_rows.zig` (new), `tests/cuda/main.zig`, `main_usage.zig`.
2. `kernels/cuda/tfq6_moe.cuh`, `tfq6_moe_half.cuh` (new), `tfq6_moe_group.cuh` (new), `tfq6_common.cuh`, `tfq6.cu`,
   `src/cuda/tfq6.zig`, `tfq6_moe.zig`, `tfq6_moe_launch.zig`, `tfq6_moe_group.zig` (new); owed: a contract test.
3. `kernels/cuda/common/mla_occ.cuh` (new), `mla.cu`, `src/cuda/mla.zig`, a contract test with an FP64 reference.
4. `kernels/cuda/moe_glue.cu`, `src/cuda/moe_glue.zig`, `families/glm/cuda_glue.zig`, `tests/cuda/contract_moe.zig`.
5. `kernels/cuda/tfq6_moe_plan.cuh` (new), `tfq6.cu`, `src/cuda/tfq6.zig`, `tfq6_moe_plan.zig` (new), a contract test.
6. `src/server/ling_reply_test.zig` (new), `server/root.zig`, `build/server.zig`.
7. `families/ling/config.zig`, `config_test.zig`, `fixtures/config_3_2.json`, `weights.zig`, `weights_cut.zig`,
   `weights_proj.zig`, `native.zig`, `core/profile.zig`.
8. `families/ling/weights_tfq.zig` (new), `weights_tfq_test.zig` (new), `weights.zig`, `weights_proj.zig`.
9. `families/ling/block_ffn.zig`, `block_mla_prompt.zig`, `cuda.zig`, `engine.zig`, `graph.zig`, `forward.zig`,
   `native.zig`, `state.zig`, `tests/cuda/ling_tp.zig`, `docs/recipes/ling-3.2-flash-cuda.md` (new).
10. `families/ling/block_ffn.zig`, `block_kda.zig`, `graph.zig`, `ops.zig`, `tests/cuda/ling_route.zig`,
    `tests/cuda/ling_tp.zig` (row checks only).
11. `families/ling/mtp.zig` (new), `engine.zig`, `kept.zig`, `lanes.zig`, `steps.zig`, `tp.zig`, `native.zig`,
    settings rows for the draft count.
12. `families/ling/ops.zig`, `block_mla_prompt.zig`, `engine.zig`, `graph.zig`, `kernels/cuda/ling_kvb.cuh` (new),
    `ling_glue.cu`, contract records for `tf_ling_kvb`.
13. `families/ling/rope.zig` (new), `config.zig`, `block_mla.zig`, `engine.zig`, `graph.zig`, `native.zig`,
    `tests/cuda/ling_ref_mla.zig`, the server's `--rope-yarn`.
14. `families/ling/draft_shared.zig` (new), `block_ffn.zig`, `engine.zig`, `forward.zig`, `graph.zig`, `lanes.zig`,
    `mtp.zig`, `tp.zig`.
15. `families/ling/kept.zig`, `engine.zig`, `lanes.zig`, `native.zig`.
16. `vision/qwen_cuda.zig`, `qwen_cuda_weights.zig`, `families/ling/vision_rope.zig` (new), `host_test.zig`,
    `build/ling_vision.zig` (new), `tests/ling_vision_main.zig` (new).
17. `families/ling/pictures.zig` (new), `block_mla.zig`, `ops.zig`, `state.zig`, `cuda.zig`, `engine.zig`,
    `lanes.zig`, `native.zig`, `tp.zig`, `kernels/cuda/ling_rope3.cu` (new), `core/engine_vision.zig`,
    `native/cuda_vision_offer.zig`, `server/images.zig`, `build/cuda_engines.zig`, `tests/ling_vision_more.zig` (new).

## First two branches

Cut by hand from the tested heads onto main `bf6ef5563`, in worktrees `tf-up-ling-1` and `tf-up-ling-2`.

| Branch | Head | Zig | CUDA | Lean | Host checks on nv01 |
| --- | --- | --- | --- | --- | --- |
| `up-ling-1` | `d0a596040` | 363 | 213 | 43, as main | pass, as main |
| `up-ling-2` | `f73c514d2` | 120 | 413 | 43, as main | pass, as main |

Host checks ran in `qwen4spark-zig:0.17.0` with no GPU, on each branch and on main `bf6ef5563` itself:

- **`test-cuda-host`.** 789 of 811 steps pass on both branches and on main. The one failure is main's own: a server
  test in `speech_encode.zig` does not compile in debug under Zig 0.17.0 ("disabled due to miscompilations").
- **`compile-cuda-tests`.** 16 of 16 steps on both branches, so the new contract test compiles.
- **Kernels.** `nvcc` builds `tfq6.cu` for sm_121a on both branches.
- **Lint.** `zig fmt --check` is clean, `env_names.py` reports 0 problems, `lean_check.py` counts 43 as on main,
  and `tools/pr_check.py` reports no errors.
- **Not run.** The device contract (`tfq6-rows-contract`) needs a GB10 and was not run, by design.

Changes made while cutting, against the tested heads:

- `tfq6.cu` would have reached 617 lines. The rows kernels moved into `tfq6_rows.cuh`, included where the
  mixed-rate switch it uses is still defined.
- `tfq6_moe.cuh` would have reached 687 lines. The split gate/up kernels moved to `tfq6_moe_half.cuh`, and the
  L2 prefetch helper moved to `tfq6_common.cuh`.
- Twelve two- and three-line comments were joined into single lines, and a main comment that the new word-load
  function had separated from its own function was put back above it.
- Ling-specific shape notes were taken out of the shared contract test's comments, and `zig fmt` fixed one
  line of it that the source head carried unformatted.
- The plan kernels for several streams stay out of both; they belong to PR 5.

## Draft PR texts

### 1. TFQ6: Faster decode of several rows on CUDA

When a TFQ6 model checks draft tokens, each extra row of the window reads every weight matrix again, so a
four-row window costs nearly four times one row. On Ling-3.2-flash at TP=2 an extra verify row cost 18 ms, which
held drafted decode to 25-30 tokens a second. This PR adds a decode kernel that reads each matrix once for up to
eight rows and gives every row the same bytes as its own one-row launch.

- **What this changes.** `matvecDecodeA16Rows` runs 2-8 rows from one read of the weights; one row, or an A8
  matrix, takes main's kernel as before.
- **Exactness.** `tfq6-rows-contract` checks each row of a window against its one-row launch at rates 8 and 10,
  with NaN and infinities in the input, and keeps main's row-split as a red control.
- **Checks.** `test-cuda-host` matches main, `compile-cuda-tests` passes, `tfq6.cu` builds for sm_121a, no new
  lint findings.

<details><summary>Receipts</summary>

Device results so far come from the Ling-3.2 work on main `ac51fc065e` plus #2340, with this PR and the next one
together: an extra verify row went from 18.1 to 8.2 ms on a GB10, and drafted decode from 25-30 to 31.5-37.2
tokens a second, with plain decode unchanged. They must be rerun on this head, alone. The contract's `SUMMARY`
line and main-against-branch hashes on an existing TFQ6 family are still owed.
</details>

### 2. TFQ6: Faster MoE experts for several rows on CUDA

A TFQ6 MoE window runs its routed experts one row at a time, and narrow experts leave most of the GPU idle. This
PR lets a window's rows share one launch, runs gate and up in their own blocks when experts are narrow, and lets
rows that pick the same expert share one decode of its weights. Every row keeps the bytes of its own one-row
launch.

- Stacked on #PR1; only the commit above it is new.
- **Checks.** As for #PR1. A contract test for expert rows is owed before this opens.

### 3-17

Each opens with Context, Issue, Resolution in three sentences, then Checks. Openings for review:

- **3.** At long context, decoding a GB10 MLA model spends most of each token reading the attention cache, and
  main's kernel runs one block an SM. This PR adds a kernel that reads the cache in 16-key stages on wider chunks,
  two blocks an SM. Receipts, including the FP64 reference, are to be measured on its head.
- **4.** Group-limited routing for a few decode rows launches a kernel sized for long prompts. This PR adds a
  top-k with one block a row and lets GLM's router hand back its K slices for callers that add them.
- **5.** When several conversations decode together, each one's experts are read separately. This PR groups
  every stream's rows by expert through a plan, so an expert's weights are read once a round.
- **6.** Ling-3.2-flash writes reasoning and tool calls in its own format. This PR adds host tests that the server
  already separates them correctly.
- **7.** The server refuses Ling-3.2-flash because its config wraps the text model and leaves out the MTP layer.
  This PR reads the wrapped config and finds the MTP layer from the weights.
- **8.** Ling-3.2-flash ships as a TFQ6 pack, which the Ling family cannot load. This PR loads TFQ6 packs at TP=1
  and TP=2 and refuses mixed row-block rates by name.
- **9.** With the loader in place the family still runs every projection as EXL3. This PR runs TFQ6 projections and
  experts, with prompt rows on the int8 kernels.
- **10.** A verify window on TFQ6 re-reads every weight per row. This PR runs windows on the rows kernels and the
  grouped experts from #1, #2 and #4.
- **11.** The server cannot use the model's own MTP layer, so drafts come only from repeated text. This PR drafts
  with the MTP layer, two tokens a round by default.
- **12.** Deep prompts and deep decode are slow on main's MLA kernels. This PR uses #3's decode kernel and a
  tensor-core kernel for the prompt keys.
- **13.** The model card allows 1M tokens through YaRN, but the family stops at 262,144. This PR adds YaRN behind
  `--rope-yarn`, so a longer `--context` alone never changes a reply.
- **14.** With several streams, only a lone stream drafts. This PR drafts for every stream in one MTP pass and runs
  their experts through #5's plan.
- **15.** With eight agents at 128K, kept conversation states copied their cache rows and ran the GPU out of room.
  This PR keeps those rows in the stream's slot.
- **16.** Ling-3.2-flash's vision tower is a Qwen tower with a narrower first merger. This PR loads it and gives
  pictures and video their 3D positions.
- **17.** This PR sends pictures and video through the server, adds MRoPE to the MLA layers and passes the rows to
  rank 1.

## Open questions

1. Stack the family PRs on #2340 as it stands, or wait for the maintainer's integration of #2340 first?
2. The release runs the 8-bit cache, which cannot go upstream. Upstream 1M then needs the bf16 cache: keep the
   split cache over two ranks (PR 13b, ~240 lines), or ship 1M at TP=2 without it if memory allows?
3. Make `slot` the only behaviour for kept rows (PR 15), or keep `copy` as the default?
4. `TF_LING_MTP_DRAFTS` and `TF_LING_MTP_WINDOW`: a server flag, a registered setting, or fixed at 2 and 8,192?
5. Keep the mixed-rate rows kernel in PR 1? Ling refuses mixed rates, so nothing reaches it yet.
6. Open PRs 1-6 on main now, ahead of the family?
