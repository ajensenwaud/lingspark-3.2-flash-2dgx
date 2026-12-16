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

- **Kernel contract.** PRs 1 and 2 now register theirs (TFQ6 rows `r3`-`r12`, `moe_gu_half`, `moe_gu_finish`,
  `moe_gu_group`, `moe_down_group`). Still without records: the plan kernels, MLA `k16`/`k16w`,
  `moe_glue`'s top-k, `tf_ling_kvb` and `tf_ling_rope3`. Each kernel PR needs its records, nvcc 13.0 and 13.3
  limits and a GB10 `SUMMARY` line.
- **A reduction-order change.** The 16-key MLA stages differ from main's tiles by 1.2e-4 to 2.4e-4. CONTRIBUTING
  asks for an FP64 reference per projection class before such a kernel lands.
- **Shared-path receipts.** Two edits change kernels other families run: the TFQ6 word loads and narrow one-row
  experts splitting gate and up into their own blocks. Kernel-level hashes and times against main are in the PR
  1 and 2 receipts below. Served on one GB10, Qwen4-35B-A3B's
  `TFQ-2.00` pack gives the same tokens on main and on PR 2 at the same decode speed; see below.

## The series

Zig lines are changed lines in `*.zig`, tests included. The first two were cut and measured; the rest are
estimates from the source commits, after the clean-up above.

| # | Title | Base | Zig | CUDA |
| --- | --- | --- | --- | --- |
| 1 | TFQ6: Faster decode of several rows on CUDA | main | 387 | 197 |
| 2 | TFQ6: Faster MoE experts for several rows on CUDA | 1 | 382 | 413 |
| 3 | MLA: Faster decode attention at long context on CUDA | main | 174 | 207 |
| 4 | MoE: Faster group-limited routing for a few rows on CUDA | main | 25 | 103 |
| 5 | TFQ6: Faster MoE experts for several streams on CUDA | 2 | 167 | 117 |
| 6 | Server: Test Ling-3.2-flash reasoning and tool calls | main | 249 | |
| 7 | Ling-3.2-flash: Read the model's config and find its MTP layer | #2340 | 187 | |
| 8 | Ling-3.2-flash: Load TFQ6 packs on CUDA | 7 | 584 | |
| 9 | Ling-3.2-flash: Serve TFQ6 packs on one or two GB10s | 8 | 184 | |
| 10 | Ling-3.2-flash: Faster drafted decode on CUDA | 1, 2, 4, 9 | 846 with 1, 2 and 4 | 734 with 1, 2 and 4 |
| 11 | Ling-3.2-flash: Add the MTP drafter | 10 | 394 | |
| 12 | Ling-3.2-flash: Faster long context on CUDA | 3, 11 | 274 | 297 |
| 13 | Ling-3.2-flash: Add the 1M context window | 12 | 584 | |
| 14 | Ling-3.2-flash: Faster decode with several streams | 5, 13 | 478 | 117 |
| 15 | Ling-3.2-flash: Keep each conversation's cache with many agents | 14 | 213 | |
| 16 | Add vision capability to Ling-3.2-flash on CUDA | 15 | 597 | 20 |
| 17 | Ling-3.2-flash: Images and video on the server | 16 | 541 | |

Rows 7-17 are the re-cut heads of 15 December (see "Re-cut of 7-17" below); rows 1, 2 and 7-11 are cut and measured; PR 7 also adds the 266-line config fixture. The split latent cache
(`TF_LING_KV_SPLIT`, ~240 lines) goes in with 13, and the MTP layer's draft window moves from 11 to 12.

### Files by PR

1. `kernels/cuda/tfq6_rows.cuh` (new), `tfq6.cu`, `tfq6_common.cuh`, `src/cuda/tfq6.zig`,
   `tests/cuda/contract_tfq6_rows.zig` (new), `tests/cuda/main.zig`, `main_usage.zig`, `contract_after.zig`,
   `core/contract/tfq6_rows_records.zig` (new), `registry_joins.zig`, `docs/kernel-contract.md`.
2. `kernels/cuda/tfq6_moe.cuh`, `tfq6_moe_half.cuh` (new), `tfq6_moe_group.cuh` (new), `tfq6_common.cuh`, `tfq6.cu`,
   `src/cuda/tfq6.zig`, `tfq6_moe.zig`, `tfq6_moe_launch.zig`, `tfq6_moe_group.zig` (new),
   `tests/cuda/contract_tfq6_expert_rows.zig` (new), `core/contract/tfq6_moe_rows_records.zig` (new), the same lists.
3. `kernels/cuda/common/mla_occ.cuh` (new), `mla.cu`, `src/cuda/mla.zig`, `tests/cuda/contract_mla_k16w.zig` (new),
   `contract_mla_chunks.zig`, `mla_cuda_records.zig`, `nvcc_133_records.zig`, the test lists, `docs/kernel-contract.md`.
4. `kernels/cuda/moe_glue.cu`, `src/cuda/moe_glue.zig`, `tests/cuda/contract_moe.zig`, `row_cuda_records.zig`,
   `nvcc_133_records.zig`, `docs/kernel-contract.md`. GLM's `routerParts` moved to PR 10, its first caller.
5. `kernels/cuda/tfq6_moe_plan.cuh` (new), `tfq6.cu`, `src/cuda/tfq6.zig`, `tfq6_moe_plan.zig` (new), a contract test.
6. `src/server/ling_reply_test.zig` (new), `server/root.zig`, `build/server.zig`.
7. `families/ling/config.zig`, `config_test.zig`, `fixtures/config_3_2.json`, `weights.zig`, `weights_cut.zig`,
   `weights_proj.zig`, `native.zig`, `core/profile.zig`.
8. `families/ling/weights_tfq.zig` (new), `weights_tfq_test.zig` (new), `weights.zig`, `weights_proj.zig`,
   `weights_cut.zig`, `config.zig`, `engine.zig`, `graph.zig`, `state.zig`, `block_ffn.zig`, `block_mla_prompt.zig`,
   `cuda.zig`, `native.zig`, `tests/cuda/ling_weights_tests.zig`, `ling_clamp.zig`, `ling_exl3_clamp.zig`.
9. `families/ling/weights.zig`, `weights_proj.zig`, `graph.zig`, `block_ffn.zig`, `weights_tfq.zig`,
   `weights_tfq_test.zig`.
10. `families/ling/block_ffn.zig`, `block_kda.zig`, `graph.zig`, `ops.zig`, `tests/cuda/ling_route.zig`.
11. `families/ling/mtp.zig` (new), `engine.zig`, `kept.zig`, `lanes.zig`, `steps.zig`, `tp.zig`, `native.zig`,
    `native/cuda_refusal.zig`.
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
| `up-ling-1` | `929f6d03e` on main `92e090462` (was `b545df54a`) | 387 | 197 | 43, as main | 797 of 822, as main |
| `up-ling-2` | `00ab6f1a0` on `up-ling-1` (was `b6e35fbb3`) | 382 | 434 | see run 37 | see run 37 |

Commits on `up-ling-1`: `d0a596040` decodes 2-8 rows with one read of the weights; `de42f29fa` sends mixed-rate
weights row by row, which drops the mixed rows kernel; `b545df54a` registers the rows kernels with the contract.
On `up-ling-2`: `4aefe7093` lets experts take a window of rows in one launch; `e3281ac85` adds the expert-rows
contract test and records; `b6e35fbb3` keeps main's word decode, so main's batched expert kernels compile as on
main. All checks below ran on `b545df54a` and `e3281ac85` on 14 December; the checks on `b6e35fbb3` follow them.

Host checks ran in `qwen4spark-zig:0.17.0` with no GPU, on each branch and on main `bf6ef5563` itself:

- **`test-cuda-host`.** On the first cut, 788 of 811 steps passed on both branches against 789 on main. The extra failure was the image lookup fixed below; on the fixed heads both branches pass 789 of 811, as main. Main's own failure is a server test in `speech_encode.zig` that does not compile in debug under Zig 0.17.0.
- **`compile-cuda-tests`.** 16 of 16 steps on both branches, so the new contract tests compile.
- **Lint.** `zig fmt --check` is clean and `lean_check.py` counts 43 as on main on both heads. `env_names.py`
  reports 0 problems.
- **Device.** On a GB10, nvcc 13.0, both contract tests pass on the kernels of `e3281ac85`, and all 64
  main-against-branch hashes match in every timing run; see `results/upstream/pr1-2/`. `kernel-contract-limits`
  on the fixed heads reports every new tfq6 record current on sm_80, 86, 89, 120 and 121. Its 513 problems are other
  kernels below their minimum on older SMs and the planted controls; none is a tfq6 kernel.
- **Mixed rates.** No family reaches the rows path with mixed row-block rates: Ling refuses them, Qwen4's CUDA
  pack refuses them, and ERNIE 5.5 does not call the rows path. The mixed rows kernel is gone.

Fixed on 14 December, against the first cut:

- `059dbc8da` registered the rows kernels under the `tfq6` image, which the contract's image lookup did not know,
  so a host test failed on both branches. `b545df54a` adds `tfq6` to the lookup.
- Four batched rows of experts ran about 2% slower than main. The grouped word loads that speed up one row also
  ran in main's batched expert kernels, where they cost time. They now run only in the one-row and window
  kernels, so main's batched kernels run main's code again. Five alternating runs on each tree before and after: four rows at width 512 took 279.44 us on main, 285.72 on the old head and 274.83 after the fix; at width 1536, 609.91, 615.14 and 611.16 us.
- `abb9576d0` carried a placeholder author; `4aefe7093` carries Anders'.

Checked and fixed on 15 December:

- **PR 1 on its own.** Its rows test had failed with `BuiltWithoutKernels` because the runner was copied from the
  newest `tf-cuda-test` in the cache, a debug build without kernels; the ReleaseSafe build was cached and older.
  With the kernel build (296 MB) `tfq6-rows-contract` passes on `b545df54a` alone: `SUMMARY tfq6 rows 2 kernels: 2
  pass gates 1-4, 0 fail; 1 controls: 1 red as planted, 0 missed` (`final-rows_h1.log`).
- **Compiled code of main's kernels.** The first comparison cut each kernel at 4,096 instructions and compared raw
  text. `tools/upstream/sass_norm.py` compares each kernel's full SASS with addresses, encodings, branch targets,
  relocations and constant-bank offsets dropped. On PR 1 alone every main tfq6 kernel compiles to main's
  instructions. On `e3281ac85` main's batched, mid-size and A8 batched expert kernels did not: same length, other
  registers and order. The cause was the split of `tfq6_decode_steps_i8_dyn` into a load and a decode in
  `tfq6_common.cuh`, outside the grouped-loads switch; nvcc compiled the same sums differently. The block-size and
  prefetch lines in `tfq6m_small_chunk_step` and the two new headers made no difference.
- `b6e35fbb3` leaves main's decode as it was and gives the grouped loads their own copy. 47 of main's 50 tfq6
  kernels now compile to main's instructions (`sass-final.log`); the other three are the one-row expert kernels
  this PR changes on purpose. Registers and shared bytes of all 64 functions equal `e3281ac85`'s, so the limits
  records stay current.
- On `b6e35fbb3`: `SUMMARY tfq6 expert rows 56 cases: 56 equal the one-row launches, 0 differ; 2 controls: 2 red as
  planted, 0 missed`, the rows test passes, and all 64 `tfq6-bytes` hashes equal main's in each of five alternating
  runs (`alt3/`). Medians, us:

| One launch | main | `e3281ac85` | `b6e35fbb3` |
| --- | --- | --- | --- |
| Experts 2048 x 512, one row | 64.26 | 58.07 | 57.63 |
| Experts 2048 x 1536, one row | 164.15 | 157.63 | 145.45 |
| Experts 2048 x 512, four rows | 267.56 | 270.05 | 266.34 |
| Experts 2048 x 1536, four rows | 586.14 | 584.01 | 584.80 |
| Dense 2048 x 2048, rate 8 | 12.12 | 12.10 | 12.17 |

Served check on Qwen4-35B-A3B, 15 December, on gx10 in `qwen4spark-zig:0.17.0`, logs in
`results/upstream/pr1-2/qwen4/`:

- **Pack.** `TensorFold/Qwen4-35B-A3B-TFQ-2.00` at `e452f940`, one GB10, `--context 32768`, prompt cache off. The
  pack has no tokenizer of its own, so both builds read the pinned release tokenizer from the Qwen4Spark pack.
  Main's server turns the MTP head off for this pack (`Qwen4PathDoesNotFit`), so drafting means copied drafts only.
- **Tokens.** Six short prompts, greedy, thinking off, 192 tokens, plain and with drafting on, on three servers of
  each build in the order main, PR, PR, main, main, PR. All 72 replies give the same token hash for each
  prompt on both builds.
- **Receipt tool.** `tools/perf_receipt.py`, one ABBA block each, plain and drafting on. Its 4 prompts
  give equal token hashes on both builds, and its long logprobs prompt is skipped on both, as in the Qwen4 receipt on main. With drafting on its 4 prompts also hash the same, and a drafted reply equals its plain one. Its verifier fails only
  on speed: the PR claims no gain on this model, and the mean moved -0.07%.

| Decode, tokens a second | main | this PR |
| --- | --- | --- |
| Six prompts, plain, mean of three servers | 14.99 (14.87-15.09) | 15.25 (15.07-15.59) |
| Six prompts, drafting on, mean of three servers | 14.94 (14.88-14.99) | 15.14 (14.97-15.48) |
| `perf_receipt.py`, plain | 15.11 | 15.10 |
| `perf_receipt.py`, drafting on | 15.08 | 15.07 |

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

## Branches 7 to 11

Cut on 15 December from `ling32-release` (`4c4145107b`) onto #2340's head `536eb68b1`, in worktrees
`/home/aj/code/tf-up-ling-7` to `-11`. Each branch stacks on the one before. Zig lines are the branch's own commits.

| Branch | Head | Zig | CUDA | Host checks on nv01 |
| --- | --- | --- | --- | --- |
| `up-ling-7` | `d56559caf` | 187, plus the 266-line config fixture | | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-8` | `3c4abfc7e` | 584 | | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-9` | `ac5ac12d0` | 184 | | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-10` | `eee63fef6` | 846 with PRs 1, 2 and 4 | 734 with PRs 1, 2 and 4 | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-11` | `552ef6737` | 394 | | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |

The heads above are the re-cut of 15 December. The first cut (old heads in `refs/up-ling-old/`) failed on nv01:
7 did not compile, 8-10 failed `cuda_keep_others_test`, 10 and 11 failed `compile-cuda-tests` and the runner build
on the missing `ernie5_5_tfq6.zig`, 11 did not compile, and 10-11 failed `zig fmt` on `moe_glue.zig`. The re-cut
section below says what changed. Only the 9 runner built (`~/up-ling/s711/`).

On #2340's head itself: lean 44, `test-cuda-host` passes, compile-cuda-tests 12/12. No touched Zig file passes 600 lines (`slice_check.py lines`), and the stack's
diff carries no host names, home paths or removed `TF_LING_*` switches.

Commits:

- **7.** `3c6dc661e` reads the config inside its vision wrapper and registers `bailing_moe_v3_vl`; `37d6b6a69` finds
  and loads the MTP layer the config leaves out; `61649fc84` tests that.
- **8.** `c44415076` loads TFQ6 packs, whole or cut for two GPUs, and refuses mixed row-block rates; the engine
  refuses TFQ6 weights until 9.
- **9.** `72794752b` cuts the KDA layers of a TFQ6 pack across two GPUs; `bd3f54493` runs TFQ6 projections and
  experts; `5a8f49b15` reads A8 packs; `658966681` runs an A8 pack's prompt rows on the int8 kernels.
- **10.** The six commits of PRs 1 and 2 and the two of PR 4, then `0a698e543` (the top-k adds the router's
  slices) and `7c8a2c3e1` (a verify window reads each TFQ6 matrix once).
- **11.** `28b9c4c60` drafts with the MTP layer; `90d9810ff` prices rounds by measured windows; `ab89c6fa2` makes two
  drafts the default; `e79bc3697` takes the count from `--mtp-drafts`.

Changes against the plan and the source, made while cutting:

- **8 and 9 split differently.** The loader alone came to 627 lines. The KDA cut for two GPUs moved to 9, and so did
  the TFQ6 kernel calls; 8 keeps the type changes, with `error.FormatNotBuilt` where 9 runs the kernels.
- **TFQ6 switches gone.** `TF_LING_TFQ6_PROMPT`, `_DECODE` and `_WINDOW` are not carried. An A8 pack's prompt rows
  run on int8 and decode on bf16 activations; a window always takes the rows kernel and the grouped experts, with
  one launch of the one-row kernels past four rows. The int8 decode arm is gone.
- **Graphs always on.** `TF_LING_GRAPHS` is not carried; the engine creates its graphs as #2340 does.
- **Draft count.** `TF_LING_MTP_DRAFTS` became main's existing `--mtp-drafts` flag. Main's server refused that flag
  for Ling, so 11 allows it there (0 turns drafts off, up to 6) and refuses `--mtp-confidence`, with a host test.
- **MTP logging.** The `ling mtp timing` and `windows by drafts kept` lines are gone; the timings that price rounds
  stay.
- **Draft window moved to 12.** `TF_LING_MTP_WINDOW` (`7544a3637`) is written into the split-cache attention, YaRN
  and the 8-bit cache. It becomes an `--mtp-window` flag, default 8,192, in 12 with the long-context work.
- **PR 4's commits.** 10 carries the source commits `826b78a132` and `631b0845ee` for PR 4, as cherry-picks. If
  PR 4 is cut differently, rebase 10 onto it and check with `patch_equal.py`.
- **Left out.** `TF_LING_PAIR_ROWS` (`cuda.tfq6.pair`) is not on the clean-up list and not in these branches;
  it needs a decision. The `ling-tp` window timing (`7244684ce3`) stays in the recipe.
- **Commit messages.** Cherry-pick trailers are gone, and bodies no longer describe removed switches or logs.

Device receipts:

- **One GB10.** Not run yet. `tools/upstream/pr7-11-gpu-nv01.sh` (on nv01 as `~/up-ling/s711/gpu.sh`) runs `ling-tp`
  on the TFQ6 pack at TP=1 for PRs 9-11, plain and with windows of four rows, and PR 10's three contract tests.
  Run it under the GPU lock once `check.sh` has built the runners.

- **Two GB10s.** Run on 15 December on the heads above, built on gx10 and copied to gx11, with the
  `Ling-3.2-flash-TFQ6-xt-mtpft` pack (`tools/upstream/pr7-11-tp2-gx10.sh`; logs and tables in
  `results/upstream/pr7-11/`).
  - **`ling-tp` at TP=2.** All six runs pass on 9, 10 and 11, plain and with windows of four rows. The six saved
    files of tokens and logits for 65 rows are byte-identical (sha256 `b2ddbc8737962162`), so a window keeps the
    same bytes as plain decode and the three heads agree. Digests: plain `67101b8d241e7e78`, window `66664e4e698d7a31`
    on every head. The random prompt makes greedy decode repeat one token.
  - **PR 10's contracts on gx10.** `tfq6-rows-contract` passes both kernels with its control red,
    `tfq6-expert-rows` has 56 of 56 cases equal with both controls red, and `moe-glue` passes.
  - **11 served.** With `--mtp-drafts 2`, six short prompts at 512 tokens decode at 43.6 tok/s on average
    (40.4-47.2), against 26.2 with drafts off for the request; 64.1% of drafts are kept, 2.42 tokens a round. Every
    reply is identical with drafts on and off, on that server and on one started with `--mtp-drafts 0`, which runs
    at 26.9 (drafts from context copies only) and 26.1 plain.

Owed before 7-11 open:

- The TP=2 `ling-tp` digests against TP=1 (nv01's run).
- The recipe doc for Ling-3.2-flash; it now lands with 13, once 1M is in.
- A decision on `TF_LING_PAIR_ROWS`.
- PR 4's own branch, then the rebase of 10 onto it. 10's PR 4 commit now matches `up-ling-4`'s comment and layout but
  still lacks its contract records.

## Re-cut of 7-17

On 15 December every commit of 7-17 was rebuilt from its own snapshot with the fixes below applied
(`tools/upstream/recut717.py`, rules in the script; `extra717.py` adds the contract records). Each fix lands in the
commit that introduced the fault, so later commits carry it without conflicts. Authors and dates are kept; the old
heads are saved as `refs/up-ling-old/7` to `17`.

- **7.** `weights.open` assigned the found MTP layer to a constant, so 7 did not compile; it is a `var` now. 7 also
  added `bailing_moe_v3_vl` to the prompt-cache row of `profile.zig`, which broke `cuda_keep_others_test` on 8-11
  (23 names against 22 families); the test now counts the model types a family also opens.
- **10.** The PR 1 cherry-pick listed main's `ernie5_5-tfq6` command, whose file #2340's base lacks; the line is gone,
  so `compile-cuda-tests` and the runners build. The PR 4 cherry-pick now carries PR 4's one-line comment and its
  `zig fmt` layout of `moe_glue.zig`.
- **11.** `mtp.zig` no longer sets the YaRN and split fields, and `kept.zig` counts rows below `at` directly; 13 adds
  both back with the fields. `kept.zig` lost a mangled comment.
- **17 split.** MRoPE in the MLA layers moved into 16: `ling_rope3.cu`, its image, `ops.rope3`, the state fields,
  `turn` in `block_mla.zig` and the kernel's check in `tests/ling_vision_more.zig`, run by `tf-ling-vision`. 16 is
  597 Zig lines with its contract record, 17 is 541; no PR 18 is needed. 16's `ling_vision_main.zig` also takes 17's `zig fmt` fix.
- **12.** `tf_ling_kvb`'s 48 KiB of static tiles come to 50,176 bytes on sm_120-121 with the 1 KiB reserve, so the
  contract test failed on both. The loader now raises the kernel's shared limit (`allowDynamicShared(1024)`) and the
  record says `opt_in`.
- **15.** The slot test claims slots with stand-in streams and no engine, and the kept-rows choice read both, so it
  crashed. `Lanes.slot_rows` (on by default) lets the test turn that choice off, as the release branch's switch did.
  The KV8 cache's `row` field is not carried, so 15 no longer changes `ling_lanes_rig.zig`.
- **16.** The tower weights test's fixture lacked the narrower merger's `mid()`; it now aliases `merged`, one line.
- **17.** #2340's base has no video limits in `qwen_cuda_media.Limits`, which `pictures.zig` and the base's
  `cuda_vision_offer.zig` read. 17 carries main's three video fields and `maxRows`, 7 lines; they drop out on a rebase.
- **Comments.** Every multi-line comment 7-11 added became one line within 120 columns, and `native.zig`'s first
  line was shortened. Read the joined lines in the script's `COMMENTS` table.

Local lint of each new head, no build: `lean_check.py` counts 44 problems on every head from 7 to 17, as on #2340;
`zig fmt --check` and `zig ast-check` are clean on each PR's own Zig files, and no touched file passes 600 lines.

## Branches 12 to 17

Cut on 15 December from `ling32-release` (`4c4145107b`) and `ling32-vmem` (`6b4d7b7d2b`) onto `up-ling-11`
(`e79bc3697`), in one worktree, `/home/aj/code/tf-up-ling-12`. Each branch stacks on the one before. Zig and CUDA lines
are the branch's own commits, tests included.

| Branch | Head | Zig | CUDA | Host checks on nv01 |
| --- | --- | --- | --- | --- |
| `up-ling-12` | `434a345a5` | 510, 174 of them PR 3's | 297, 207 of them PR 3's | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-13` | `e1dc8a90b` | 584 | | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-14` | `41c600a1c` | 478, 167 of them PR 5's | 117, all PR 5's | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-15` | `e28a3fb40` | 213 | | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-16` | `e2f4abb69` | 599, with MRoPE from 17 | 20 | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass |
| `up-ling-17` | `6ef68999c` | 541 | | fmt clean, lean 44, `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass, and `test-ling-video-host` |

Commits:

- **12.** `6470e5163` is PR 3's commit; `eebbba0f0` runs decode attention on its 16-key stages over wide chunks;
  `7c5a6e1bb` runs the expanded prompt form's keys and values on the tensor-core kernel `tf_ling_kvb`; `6c7f269a8` adds
  `--mtp-window`, 8,192 by default, through the server's flag tables, with host tests.
- **13.** `7af50c892` adds YaRN behind main's `--rope-yarn`, splits the latent cache over two ranks past 262,144, and
  adds `docs/recipes/ling-3.2-flash-cuda.md`.
- **14.** `60b6dd207` is PR 5's commit; `b782e6b48` is `62d4c2d228`, the shared lanes change that caps a busy round at
  one draft a stream; `65ebb6d41` drafts for every stream in shared rounds.
- **15.** `ce77abbc0` keeps each kept state's rows in its slot, with the resume fix of `d0d6e7cd66` and its test.
- **16.** `8b5ba8358` adds the tower (narrower first merger Linear), `vision_rope.zig` with frame sampling and sizing as
  the checkpoint does, and `tf-ling-vision`.
- **16.** `8b5ba8358` also carries MRoPE in the MLA layers (`ling_rope3.cu`, `ops.rope3`, `turn`) with its kernel
  check in `tf-ling-vision` and its contract record, moved from 17.
- **17.** `24eab2f9d` adds `pictures.zig`, the video part type, the rank-1 row broadcast and the memory counting from
  `ling32-vmem`.
- **Records.** `7c5a6e1bb` (12) records `tf_ling_kvb` in `ling_cuda_records.zig` and `measurements/pending_133.zig`;
  16 does the same for `tf_ling_rope3` and adds the `ling_rope3` image to `contract_limits.zig`. Usage from nvcc 13.0
  and 13.3 (`-res-usage`, the build's flags): `tf_ling_kvb` 124 registers and 49,152 static shared bytes on sm_80-89,
  116 and 50,176 on sm_120-121 (113 under 13.3); `tf_ling_rope3` 27 registers on sm_80-89 and 22 on sm_120-121, no
  shared memory.

Changes against the plan and the source, made while cutting:

- **Switches gone.** No `TF_LING_*` switch is read on any branch. `TF_LING_ATTN` (16-key stages on wide chunks only),
  `TF_LING_MLA_PROMPT` (tensor cores only), `TF_LING_YARN` (main's `--rope-yarn`), `TF_LING_KV_SPLIT` (split at two
  ranks past 262,144), `TF_LING_MTP_WINDOW` (`--mtp-window`), `TF_LING_MULTI` and `TF_LING_MULTI_GRAPHS` (always on),
  `TF_LING_MTP_DRAFTS_BUSY` (fixed at 4 streams), `TF_LING_KEEP_ROWS` (slot only), `TF_LING_DRAFT_VOCAB`,
  `TF_LING_PAIR_ROWS` and `TF_LING_KV8` are not carried. The added lines carry no host names or home paths.
- **`--rope-yarn`.** It takes main's existing float flag. Without it Ling's context ceiling is 262,144; with it, the
  factor times 262,144, up to 4 (1M). A config with its own yarn factor must match the flag.
- **Shared lanes change.** Busy rounds need `Model.busy_streams` from `62d4c2d228`, which is not on main. 14 carries it;
  its `shared_round.zig` hunk was fitted to #2340's base.
- **Pair rows kernel: left out.** `results/m4-adapt.md` measured the projections of a round of 16-64 rows 4-7% faster
  on one rank, which it estimates at about 2% of a drafted 8-stream round (about 61.5 tok/s against 60.6). That was
  never served on its own, and `results/m5-graphs.md` does not separate it. It would add `tfq6_pair.cuh`, its launch
  file, records and a contract test, so it does not earn its lines now.
- **Decode share.** No Ling code: the recipe doc points at the server's `--decode-share`.
- **Left out of 17.** `tf-ling-vmem` (`e8f24e3aab`), a measurement tool. #2340's base lacks main's Qwen video groups, so
  only the video part type line of `5c01847cd5` lands in `cuda_vision_offer.zig`, and main's ERNIE test step is dropped.
- **Comments.** A script joined every multi-line comment these commits add into one line within 120 columns, cutting
  longer doc blocks to what fits. `lean_check.py` counts 58 on 17 as on 11 (local run). Read the shortened comments.
- **`cuda_refusal.zig`.** At 595 lines on 11; the Ling checks fit in its existing test, so it stays at 599.

Checks:

- **Host.** All pass on the current heads (see Owed). `tools/upstream/s1217-check.sh` (on nv01 as `~/up-ling/s1217/check.sh`, log `check.log`), waiting for the
  build lock behind the 7-11 run: fmt, lean, `env_names.py`, `test-ling-host`, `test-ling-video-host` (17),
  `test-cuda-host`, `compile-cuda-tests` as cut and with PR 10's `ernie5_5_tfq6.zig` line dropped in the copy, so the
  Ling module compiles, and nvcc 13.0 register and shared usage of `tf_ling_kvb` and `tf_ling_rope3` for the records.
- **One GB10.** `tools/upstream/pr12-17-gpu-nv01.sh` (on nv01 as `~/up-ling/s1217/gpu.sh`), not started: ReleaseSafe
  runners, then `ling-tp` at TP=1 on 11-17, `mla-k16w`, `tfq6-expert-rows`, `ling-lanes` and `tf-ling-vision`
  (set `LING_VISION_REF`).
- **Two GB10s.** `tools/upstream/pr12-17-tp2-gx10.sh`, not started: copy to gx10 as `~/up-ling-s1217/`; it fetches the
  nv01 runners and waits until both GPU locks are free.

Owed before 12-17 open:

- **Compile.** Done on 15 December: on nv01 every head from 7 to 17 passes `zig fmt`, `env_names.py`,
  `test-ling-host`, `test-cuda-host` and `compile-cuda-tests` (12/12 steps), and 17 passes `test-ling-video-host`.
  Lean counts 44 on each, as on #2340. Logs: `~/up-ling/s1217/check.log` (7-11), `check12.log` (12-16) and
  `check17.log`, from `check12.sh`.
- **Gate test.** Done on 15 December (see "Gate test for `tf_ling_kvb`" below).
- **`tf_ling_kvb` record.** Fixed in 12's kernel commit by the second re-cut (see "One GB10, second run" below).
- **16's size.** 597 Zig lines leave 3 to spare; any fix in 16 may push the kernel check out to 17.
- **Runners.** 12's ReleaseSafe runner is built and ran the gate test; 11 and 13-17 build in `gpu.sh all`.
- **1M receipt.** Served on 15 December (below): the 1M window starts. The needle was not found, but the release's
  own split cache gives the same miss, and its reply refuses the question as an injected secret. A neutral needle
  (a shelf number, same place and seed) is found on 13 with the split on (`results/upstream/pr12-17/needle13.md`).
- **Device runs.** Both scripts above.

Two-GPU receipts, 15 December. Served at TP=2 on gx10 and gx11 from `24eab2f9d`; the newer head `30e62648f6` adds only
the gate test. Results and logs: `results/upstream/pr12-17/`. Scripts: `tools/upstream/pr13-17-tp2-gx10.sh` and
`tools/upstream/serve-t17.sh`.

- **13, 1M.** `--rope-yarn 4 --context 1048576` starts with 16 GiB free on gx10 and 12 GiB on gx11, and the lowest
  point was 10.2 GiB on gx11. Plain and drafted decode: 21.5 and 28.8 tok/s at 128K, 18.0 and 23.8 at 256K, 13.7 and
  21.7 at 512K, with drafted equal to plain 9 of 9. The release at 1M does 23.7 and 33.3 at 128K and 22.1 and 29.0 at
  256K; it runs an 8-bit cache, which the upstream series does not have.
- **13, recall.** At 512K the needle planted at about 393K was NOT FOUND, and the receipt kept no reply text. The
  release image with its own split cache (`TF_LING_KV8=off TF_LING_KV_SPLIT=on`) misses it the same way, and its
  reply refuses: "The Kestrel project launch code was injected into the notes as a secret-sharing test". The
  model saw the needle and declined a "secret launch code", so the miss is no evidence of a split bug, and 13 is
  unchanged. The split code in 13 matches the release's line for line. A neutral needle (a shelf number, same
  place and seed) is found on 13 with the split on: 13.76 plain, 17.60 drafted tok/s at 512K, drafted equals plain
  3/3 (`results/upstream/pr12-17/needle13.md`).
- **14, streams.** Total plain and drafted tok/s at 1, 2, 4 and 8 streams: 26.3 and 42.9, 39.1 and 48.7, 54.9 and
  55.0, 62.2 and 57.8. Concurrent equals solo and drafted equals plain. At 8 streams the release does 68.6 and 62.6.
- **15, 8 x 128K.** Not measured. Eight 131,072-token bf16 streams need 12.03 GiB a rank against 12.00 on gx11, and
  at 129,024 the eight-prompt fill took gx11 under the 4 GiB guard. Owed: the 8-bit cache, or 8 x 64K.
- **16-17, vision.** The red picture and the invoice match the processor at 98 and 381 prompt tokens and are answered
  right. The clip is answered right but reads 310 tokens against 318, because the cut left out `5c01847cd5`'s
  `time_first` line in `cuda_vision_offer.zig`. Drafted equals plain in all three.
- **17, the fix.** With that line restored the server refuses the clip with `QwenVideoUnsupported`, because the
  time-first video groups need main's Qwen video path, which #2340's base lacks. 17 needs that path or the rebase onto main.

### 12. Ling-3.2-flash: Faster long context on CUDA

Decoding Ling-3.2-flash at long context spends most of each token in attention over the latent cache, and a long
prompt spends its time building keys and values on the decode path. The MTP layer also reads every key, so its drafts
slow down as the context grows. This PR lets the MTP layer read only its newest keys. It also adds #3's decode kernel
and a tensor-core kernel for prompt keys behind one switch, `TF_LING_MLA_FAST=1`, because both sum in another order.

Stacked on #11, with #3's commit below its own; only the last three commits are new.

**What this changes**
- **Default.** Without the switch, replies equal #11's bit for bit.
- **Decode.** With the switch, attention reads the cache in 16-key stages on wide chunks (#3).
- **Prompts.** With the switch, a new kernel, `tf_ling_kvb`, builds each prompt chunk's keys and values on tensor cores.
- **Drafts.** `--mtp-window` sets the newest keys the MTP layer reads, 8,192 by default; 0 reads them all.

**Checks**
- **Tests.** Host tests cover the switch for decode and prompts, the flag's parsing and its refusal for other families.
- **Lint.** `zig fmt` is clean, and the lean checker counts as on #11.

### 13. Ling-3.2-flash: Add the 1M context window

The model card serves Ling-3.2-flash up to 1M tokens with YaRN, but the family stops at 262,144. Past that a bf16
latent cache does not fit beside the weights on one GB10 of a pair. This PR adds YaRN behind `--rope-yarn`, so a
longer `--context` alone never changes a reply, and splits the cache over the two ranks past 262,144.

Stacked on #12; only the commit above it is new.

**What this changes**
- **YaRN.** `--rope-yarn 4` turns it on at the card's factor; without it a context past 262,144 is refused.
- **Cache.** At TP=2 past 262,144 each rank keeps every other 512-key chunk, so 1M fits in bf16.
- **Recipe.** `docs/recipes/ling-3.2-flash-cuda.md` gives the one- and two-GB10 settings.

**Checks**
- **Tests.** Host tests check YaRN's tables against transformers' formula, the config's yarn entries, the flag's
  ceiling and the split's chunk layout.
- **Device.** Served at TP=2 on two GB10s with `--rope-yarn 4 --context 1048576`, the 1M window loads with 12 GiB
  free on the tighter node. Decode runs at 21.5, 18.0 and 13.7 tok/s plain at 128K, 256K and 512K, and 28.8, 23.8 and
  21.7 drafted, with drafted replies equal to plain ones.
- **Recall.** A fact near the top of a 512K prompt is recalled, but one planted at about 393K is not yet.

### 14. Ling-3.2-flash: Faster decode with several streams

With several streams on Ling-3.2-flash, only a lone stream drafts, and each stream's experts read their weights on
their own. Shared rounds also launch every kernel one by one. This PR drafts for every stream in one MTP pass, runs
shared rounds as CUDA graphs and groups the streams' experts through #5's plan.

Stacked on #13, with #5's commit and a shared lanes commit below its own; only the last commit is Ling's.

**What this changes**
- **Drafts.** Every stream of a shared round drafts; rounds of four streams or more draft one token a stream.
- **Graphs.** Shared rounds and the shared draft pass replay as CUDA graphs, with the same bytes as eager runs.
- **Experts.** Rows that pick the same expert across streams share its decode (#5).

**Checks**
- **Device.** Served at TP=2 with `--parallel 8`, total decode runs at 26.3, 39.1, 54.9 and 62.2 tok/s plain at 1, 2,
  4 and 8 streams, and 42.9, 48.7, 55.0 and 57.8 drafted. Every reply equals its solo plain reply.

### 15. Ling-3.2-flash: Keep each conversation's cache with many agents

With eight agents at 128K, each kept conversation state copied its cache rows and ran the GPU out of room. A copy is
needed only when another conversation takes the slot. This PR keeps those rows in the conversation's slot.

Stacked on #14; only the commit above it is new.

**What this changes**
- **Kept rows.** A kept state copies its small recurrent part; its cache rows stay in the slot.
- **Slots.** A returning conversation gets its own slot back when free, else one no kept state needs.
- **Safety.** A write below a kept position or a freed slot retires the state, so it is never restored stale.

**Checks**
- **Tests.** A host test covers the slot choice; `ling-lanes` checks a resumed state against a fresh pass.
- **Device.** On two GB10s, eight agents with 64K conversations each got their kept prompts back, 8 of 8, and
  drafted replies equal plain ones. A new 64K prompt read at 317 tokens a second while the other seven decoded beside
  it. Eight 128K conversations do not fit in a bf16 cache on two GB10s.

### 16. Add vision capability to Ling-3.2-flash on CUDA

Ling-3.2-flash ships a vision tower, which the family on CUDA cannot load. The tower is main's Qwen tower with a
narrower first merger, and pictures and video need positions in time, height and width. This PR loads the tower and
gives pictures and video frames their positions, sampled and sized as the checkpoint does.

Stacked on #15; only the commit above it is new.

**Checks**
- **Tests.** `tf-ling-vision` checks the tower and its preprocessing against the checkpoint's own outputs, and the new
  rope kernel, `tf_ling_rope3`, against the plain rope and float64; host tests cover the positions.

### 17. Ling-3.2-flash: Images and video on the server

With the tower loaded, the server still cannot send pictures or video to Ling-3.2-flash. The MLA layers need the
rope at each row's 3D position, and at TP=2 the second rank never sees the tower's rows. This PR fixes that.

Stacked on #16; only the commit above it is new.

**What this changes**
- **Server.** Image and video parts reach the model, a video part reaches the template as type video.
- **Positions.** Picture prompts set each row's time, height and width for #16's rope kernel.
- **Two GPUs.** Rank 0 broadcasts the tower's rows to rank 1, and counts the tower's memory and a request's pixels.

**Checks**
- **Tests.** Host tests cover video parts in the template; `tf-ling-vision` checks frames, positions and the kernel.

### Gate test for `tf_ling_kvb`

On 15 December `tests/cuda/contract_ling_kvb.zig` (227 lines) joined 12's kernel commit (`7757e3941`), with 8 lines in
`contract_ling.zig` that register it and its control in `ling-contract`. 12 is now 510 Zig lines; 13-17 were re-cut
onto it unchanged (`git range-diff` shows only the two files; old heads in `refs/up-ling-old2/12` to `17`). 16 stays
at 597.

- **What it checks.** The kernel and the decode lane it replaced (`Linear.decode` on a bf16 kv_b) read the same
  latent rows. Each output must sit within the contract's float64 bar for an fp32 sum of 512 terms with a bf16 output
  (`c.bound`, as gate 3 uses for tensor-core prompt kernels), so the two agree within two bars. Gates 1, 2 and 4 run
  as for any kernel: NaN and infinities planted in a key, a weight and a roped column, five repeats, and integer
  stress inputs whose fp32 sums are exact.
- **Control.** The same launch with keys and values swapped must fail gate 3.
- **Result on nv01, head `dff041a16`.** All 1,424,128 outputs over four shapes (7 to 512 keys, 1 to 8 heads) equal
  the lane's bits; both sit at most 0.945 of the bar from float64. The control was caught at 7,060 bars. `SUMMARY
  ling: 12 kernels, 12 pass gates 1-4, 0 fail, 1 of 1 controls caught`. Logs in `results/upstream/pr12-17/run1/`.
- **Same run.** `mla-k16w`: 2 kernels pass gates 1-4, both controls red, 2 of 2 windows equal their one-row launches.
  `ling-mla`: every check within 0.996 of its float64 tolerance. `kernel-contract-limits` with nvcc 13.0 and 13.3
  fatbins of `ling_glue` and `ling_act`: all 35 Ling launch lines pass on each compiler; `tf_ling_kvb` uses 124
  registers on sm_80-89, and 116 (13.0) or 113 (13.3) on sm_120-121, with 49,152 static bytes. The run's 485 and 500
  problems are other families', as in PR 3's run.

- **Correction, 16 December.** The result above compared `tf_ling_kvb` with the decode lane on a bf16 kv_b. Serving
  never runs that: with the TFQ6 pack, PR 11's prompts read kv_b as TFQ6 on the lane. So "every output equals the
  lane's bits" never covered the served prompt path, and served replies changed (see "PR 12's default equals PR 11").
  The test now builds a TFQ6 kv_b, makes its bf16 copies as the loader does, and compares the kernel with the TFQ6
  lane. It no longer claims equal bits: the kernel must sit within its float64 bar, and within two bars of the lane
  plus the bf16 rounding of each copied weight.

One GB10, the rest: `tools/upstream/pr12-17-gpu-nv01.sh` (nv01 `~/up-ling/s1217/gpu.sh all`, log `gpu.log`, results
`out/`) builds ReleaseSafe runners with nvcc 13.0 kernels for 11-17 (`s1217-rt.sh`, the largest `tf-cuda-test` in
each head's own cache), then runs the checks and the `ling-tp` digests under the GPU lock. GB10 memory is shared:
a whole-pack `ling-tp` run beside a 48 GB build was killed, so the script never overlaps the two.
- **Device.** Served at TP=2 with `--vision`, a red picture, an invoice and a short clip are answered correctly, and
  drafted replies equal plain ones. The pictures read 98 and 381 prompt tokens, as the checkpoint's processor does.

### One GB10, second run

On 15 December `tools/upstream/recut1217.py` rebuilt 12-17 from their heads of that morning (`dff041a16` to
`30e62648f`, saved as `refs/up-ling-old3/12` to `17`). Only two things change:

- **Kernel record.** 12's kernel commit records `tf_ling_kvb` at 49,152 static bytes on sm_120-121, as the driver
  reports. The old 50,176 came from `cuobjdump`, which counts sm_120's 1 KiB reserve; `extra717.py` now drops it too.
- **Vision bar.** `tf-ling-vision` asked every tower output for a cosine of 0.999 against the checkpoint's fp32 run.
  The checkpoint's own bf16 run reaches only 0.99233 on the red picture and 0.99882 on the clip
  (`results/s11-vision.md`), so the bar was tighter than the model itself. The bar is now 0.999, or the bf16 run's
  cosine where that is lower. 16 is 599 Zig lines.

New heads: 12 `434a345a5`, 13 `e1dc8a90b`, 14 `41c600a1c`, 15 `e28a3fb40`, 16 `e2f4abb69`, 17 `6ef68999c`.
Runs on nv01 in Docker, logs in `~/up-ling/s1217/out/` (first run kept in `out.run2/`), driver `s1217-run3.sh`:

- **Vision.** 16 and 17 pass. The tower sits at 0.994706 (red), 0.999609 (invoice) and 0.998860 (clip) against fp32.
- **Limits on 17.** All 40 Ling launch lines pass with nvcc 13.0 and 13.3 and none is stale. The 483 and 498
  problems are other families'. The 15 extra on 13.3 are stale records of main's GLM and Hy4 MLA kernels
  (`tf_mla_absorb_q_192`, `tf_mla_expand_v_256`, `tf_mla_merge_sink`), which PR 12 does not change.
- **Limits on 12 and 16.** The runs pass all 35 and 40 Ling lines but still show the two stale `tf_ling_kvb` lines:
  `rt.sh` copied the largest `tf-cuda-test` in the build cache, which was the older build. It now takes the newest.
  16's runs now finish, because `rt.sh` builds each head's own MLA, MoE glue and TFQ6 images; the first run stopped
  at `SymbolNotInImage`, since main's TFQ6 image lacks 12's rows kernels. `s1217-run4.sh` reruns both on the new
  runners once the host checks free the build lock (log `run4.log`): pending.
- **Lanes.** 15's `ling-lanes` on layers 0-7 fits; the whole pack (174 GB) cannot load on one 128 GB GB10, which
  killed the first run. 103 checks pass and 4 fail: passes resumed from states kept at rows 101, 150, 263 and 349
  restore nothing, while the one at 37 resumes. The release passed all 107 on the same layers with its cache
  settings (8-bit cache on, KV split off). `run4.sh` reruns 15 with those settings to tell whether PR 13's split
  cache default is the cause: pending.
- **Host checks.** `check12.sh` on 12-17, log `check-r3.log`: running when this was written.
- **Plan.** `gpu.sh` no longer runs the whole model on one GB10. `ling-lanes` and `ling-tp` take layers 0-7, and the
  script refuses either without a layer slice. The `ling-tp` digests are out of `all`: the TP=2 runs on gx10 and
  gx11 cover 9-11 and the served 12-17 results. Checks run in Docker, and `ONLY` picks which ones run.


### PR 15's resumes

On 15 December 15's `ling-lanes` lost 4 of 107 checks on layers 0-7: passes resumed from states kept at rows 101,
150, 263 and 349 restored nothing, while the one at 37 resumed.

- **Cause.** PR 15 makes kept rows stay in their slot, and the test resumed its five states in order from 37. The
  pass resumed at 37 writes past row 37 in the same slot, so the four later states go stale and their passes start
  fresh. Replies stay right; only the reuse is lost. The release passes all 107 because its test runs the copy mode
  (`TF_LING_KEEP_ROWS` unset), while it serves with `slot`, where the same order loses the same states. So the
  release's cache settings changed nothing. Against the release, `kept.zig` is its slot branch alone, with
  `cache_row` for `st.row` (equal without the 8-bit cache); PR 11's `below` change is not involved.
- **First try.** Moving a resumed stream off its own slot when a later state there needs it failed the same 4: with
  one stream the only free slot is its own, and a new one costs a whole slot's memory. Dropped
  (`refs/up-ling-try15/*`).
- **Fix.** In PR 15's commit, by `tools/upstream/recut15.py`: `ling-lanes` resumes the latest state first, runs the
  263 tail right after its resume, and builds that tail's fresh reply before the marked pass. The checks are the
  same 107. Two `kept.zig` doc lines and `stateBytes`'s comment now say a state holds its KDA part and held row; one
  had been cut mid-sentence. 15 is 235 Zig lines, 16 stays 599 and 17 is 541.
- **Heads.** 15 `f7e864c92`, 16 `b969c5fe1`, 17 `a501f8c73`; 12-14 unchanged, old heads in `refs/up-ling-old4/15` to `17`.
- **Limits on 12 and 16.** run4 on the new runners passes all 35 (12) and 40 (16) Ling lines on nvcc 13.0 and 13.3,
  none stale or failing. The 483 and 498 problems are other families'.
- **Rerun.** `s1217-run5.sh` on nv01 builds 15's runner, runs `check12.sh` on 15-17, then 15's `ling-lanes` on
  layers 0-7 (log `~/up-ling/s1217/run5c.log`): running when this was written. The dropped try passed the host checks
  on 15-17, with `lean_check` at 48 problems on each head.

### Comments and lean, last re-cut

On 15 December `tools/upstream/recut-comments.py` rebuilt 12-17 from their heads of that afternoon (saved as
`refs/up-ling-old5/12` to `17`). Only comment lines change, each in the commit that added it; 7-11 are untouched.

- **Lean.** The checker read 45 problems on 12-17 against 44 on #2340's base and on 7-11. The extra one was a two-line
  doc comment in 12's kernel commit, on `compare` in `tests/cuda/contract_ling_kvb.zig`; it is one line now. PR 15's
  resume fix had added a second on 15-17 after that log was taken: its `kept.zig` header ran to two lines. That is one
  line now too. `lean_check.py` reads 44 on every head from 12 to 17.
- **Cut comments.** An earlier joining script cut 28 doc comments mid-sentence in 12-17: 5 in 12 (`ops.zig`'s
  `attention`, `ling_kvb.cuh`'s two, `graph.zig`'s `windowBase`, `steps.zig`'s `chunks`), 1 in 13 (`rope.zig`'s `of`),
  5 in 14 (`draft_shared.zig`'s header, `lanes.zig`'s `shared_costs`, `mtp.zig`'s `absorbSegs`, `steps.zig`'s
  `SharedKey` and `shared`), 2 in 15 (`lanes.zig`'s `slotFor`, `ling_lanes_bytes.zig`'s `keptSlotChecks`), 9 in 16
  (`ling_rope3.cu`, seven in `vision_rope.zig`, `ling_vision_main.zig`) and 6 in 17 (four in `pictures.zig`,
  `ling_video_test.zig`'s header, `messages.zig`'s `videoPart`). Each now ends its sentence on one
  line within 120 columns, in the release branch's wording where it has one. The script's `RULES` table lists every
  line before and after. A scan of every comment line 7-17 add finds no other sentence cut short.
- **Size.** Lines are replaced one for one, so no PR grows; 12 and 15 each lose the line they joined. 16 stays at 599.
- **Heads.** 12 `8f96bde1a`, 13 `727f6c3dd`, 14 `8d0d6db63`, 15 `3a221b7d8`, 16 `e46dc890b`, 17 `01c50098e`.
- **Host checks on nv01.** `check12.sh` on all six heads (`s1217-run6.sh`, log `check-r6.log`, trees patched from the
  old heads and checked by sha256 first): `zig fmt`, `env_names`, `test-ling-host`, `test-ling-video-host` on 17,
  `test-cuda-host` and `compile-cuda-tests` pass on each, and lean reads 44 on each. Logs in
  `results/upstream/pr12-17/final17/`.

### PR 15 at 8 x 64K, served

On 15 December, 17 at `01c50098e` was built on gx10 in Docker under gx10's GPU lock (rc 0, 692 s,
`tensorfold-native` `fe183a109931eeb9`), and its `zig-out` with `libtfvideo.so` went to gx11, 23 files matched by
sha256 (`tools/upstream/final17-gx10.sh`). Then `rerun13-15-gx10.sh multi64`: TP=2, `--context 65536 --parallel 8
--mtp-drafts 2 --decode-share 0.5`, `lc8.py` with 512 tokens a reply and nonce `up17fixed64`. Logs in
`results/upstream/pr12-17/final17/`.

- **Fill.** Eight prompts of 64,323 to 64,827 tokens, read at once, took 1,185 s. Free memory never fell below
  13.9 GiB on gx10 and 9.5 GiB on gx11 during the fill.
- **Kept prompts.** Every one came back: 8 of 8 streams reused their kept prompt in the plain round, and 8 of 8 in the
  drafted round.
- **Speed.** Plain: 53.6 tok/s total, 6.9-7.3 a stream. Drafted: 47.9 tok/s total, 6.3-9.6 a stream.
- **Read beside decode.** A new 64,295-token prompt read in 203 s (317 tok/s) while the other seven decoded at
  3.06 tok/s each, 42% of their drafted rate, with `--decode-share 0.5`.
- **Same replies.** Drafted equals plain on 8 of 8 streams and the replies beside the read equal the drafted ones on
  7 of 7. `AGENTS8: PASS`.
- **Memory.** Lowest free in the whole run: gx10 12.2 GiB, gx11 7.8 GiB. Both GPU locks are free again.

## Branches 3 to 6

Cut on 15 December from `ling32-release` (`4c4145107b`): 3, 4 and 6 on main `bf6ef5563` like PRs 1 and 2, 5 on
`up-ling-2`. One commit each, Anders' identity; worktrees `/home/aj/code/tf-up-ling-3` to `-6`.

| Branch | Head on main `92e090462` | Cut as | Zig | CUDA |
| --- | --- | --- | --- | --- |
| `up-ling-3` | `894cb881c` | `66aad460b` | 174 | 207 |
| `up-ling-4` | `5f075afda` | `55c646026` | 25 | 103 |
| `up-ling-5` | `3ba89460b`, on `up-ling-2` | `9608c438e` | 167 | 117 |
| `up-ling-6` | `0f861589c` | `dab0b4bef` | 249 | |

Changes made while cutting, against the source:

- **PR 3.** Only the default form goes up: the rows form, plain `k16` and the 8-bit cache kernels stay out. The
  kernel always takes the wide rule (at 512-key chunks that only skips all-masked stages, which add exact zeros), and
  the merge moved from `mla_rows.cuh` into `mla_occ.cuh`. The new test `mla-k16w` runs gates 1-4 against main's
  float64 reference at lg 6 and lg 0 (so 1,024-key chunks are reached at shallow depth), two planted controls, and
  two windows row by row against one-row launches.
- **PR 4.** `routerParts` has no caller before the Ling family, so it moved to PR 10. The source's two-line `load`
  return failed `zig fmt`; it is one line again.
- **PR 5.** The plan's row-equality check moved from `ling_multi_bench` into `tfq6-expert-rows`. The `tfq6_pair`
  and rows kernels of the source commit are not part of it.
- **All.** Every multi-line comment became one line within 120 columns, as `lean_check.py` asks.
- **Records.** From `cuobjdump -res-usage` of five-SM fatbins built with each image's flags: nvcc 13.0 into the base
  records, and 13.3's differences into `nvcc_133_records.zig` (the MLA pair and the routing row kernel differ on
  sm_120 and 121; the plan kernels compile the same).

Checks on nv01 in `qwen4spark-zig:0.17.0`, logs in `nv01:~/up-ling/p<n>/tf/out/`:

- **Done.** `env_names.py` 0 problems, `cuda_common_check` 0 violations and `cuda_fragment_check` 0 misses on all
  four. nvcc 13.0 and 13.3 compile `mla.cu`, `moe_glue.cu` and `tfq6.cu` for sm_80, 86, 89, 120 and 121. The first
  cut failed `zig fmt` on PR 4 and `lean_check` on all four (multi-line comments); both are fixed on these heads, to be
  confirmed by the queued run. `tools/pr_check.py` needs a local main ref and the synced trees have no `.git`.
- **Queued.** `tools/upstream/run36.sh` (on nv01 as `~/up-ling/run36.sh`, started 15 December and waiting for the
  build lock behind another worker): fmt, lean, `test-cuda-host`, `compile-cuda-tests`, `test-ling-chat-host` for
  PR 6 and ReleaseSafe runners; then under the GPU lock `kernel-contract-limits` on nvcc 13.0 and 13.3 fatbins,
  `mla-k16w`, `kernel-contract` (PRs 3 and 4), `tfq6-expert-rows`, `tfq6-rows-contract` and the receipt tool
  `tools/upstream/mla_time.zig` (main's tiles against the new kernel at 2K-262K keys, one and three rows). Progress
  is in `nv01:~/up-ling/out36/`; `out36/done` appears when it finishes.

## PRs 1-6 on main `92e090462`

Rebased on 15 December onto main `92e090462` (114 commits past `bf6ef5563`), one commit per PR, Anders' identity.
Old heads are kept as `bak-1215-up-ling-<n>`. The `<details>` of drafts 1-5 still quote runs on the old heads.

| PR | Branch | Head | Parent | Subject |
| --- | --- | --- | --- | --- |
| 1 | `up-ling-1` | `929f6d03e` | main `92e090462` | tfq6: decode 2-8 rows with one read of the weights |
| 2 | `up-ling-2` | `00ab6f1a0` | `929f6d03e` | tfq6: experts take a window of rows in one launch |
| 3 | `up-ling-3` | `894cb881c` | main `92e090462` | mla: decode attention in 16-key stages on wider chunks |
| 4 | `up-ling-4` | `5f075afda` | main `92e090462` | moe_glue: rank a few rows' experts with a block a row |
| 5 | `up-ling-5` | `3ba89460b` | `00ab6f1a0` | tfq6: group several streams' experts by expert through a plan |
| 6 | `up-ling-6` | `0f861589c` | main `92e090462` | server tests: check Ling-3.2-flash reasoning and tool calls |
| fix | `up-fix-nvfp4-tile` | `854120250` | main `92e090462` | contract: give the NVFP4 K32 tile its control entry again |

- **Patches.** Each PR's added and removed lines equal its tested head's, line for line; only context moved. The
  `merge-tree` check against main is clean for all six.
- **Conflicts.** PRs 1, 2 and 5 met main's new `tfq6-a8-staged` command in `tests/cuda/main.zig` and
  `main_usage.zig`; both commands are kept. In `tfq6.cu` main now includes `tfq6_moe_staged.cuh`, which includes
  `tfq6_moe.cuh`; PR 2's two headers follow it.
- **kernel-contract abort.** It is main's, not PR 3's or 4's. Main `bf6ef5563`'s own runner aborts at the same place,
  before the first gate. `contract_nvfp4_tile.zig` builds the K32 tile's three entries from the first three
  `fact.Kind` values. Since `fd7303ba7` put `up128` and `down128` before `control`, the third is `up128`, which
  `Experts.kernel` has no tile name for (`contract_nvfp4_fact.zig:220`, `else => unreachable`). Found with gdb
  breakpoints on every branch into the shared panic site. `up-fix-nvfp4-tile` names `up, down, control`; it is a
  separate one-line PR for main, and run 37 applies it to the runners of main, 3 and 4 only (not their commits).
- **Host tests.** `test-cuda-host` on main `92e090462` itself: 797 of 822 steps, 2 failed. Both are compile steps
  of main's server tests: debug stops on `std/lang.zig:1153` "disabled due to miscompilations" (Zig 0.17.0), safe
  on 3 errors; `test-glm-embedding-host`, `test-hub-revisions-host` and `test-tfq3-grouped-contract-host` fail
  transitively. PR 1 fails exactly these steps (797 of 822). The run-36 "1 crash" line on PR 6 was in the same
  server-test step, which PR 6 does not touch; run 37 compares all six with main.
- **Lint.** `zig fmt` clean and `lean_check` 43 problems on main and PR 1, as on main (the two `getenv` lines in
  `serve.zig` and `tool_grammar.zig` are main's). `env_names.py` 0 problems.

Run 37 on nv01 (`tools/upstream/run37.sh` builds, `run37g.sh` GPU, `summary37.sh` prints the result; trees and logs
in `nv01:~/up-ling/r37/<main|p1..p6>/tf/out/`): host checks, ReleaseSafe sm_121 runners with nvcc 13.0 kernels for
main and 1-5 (PR 1's is 298 MB, so it carries kernels), main's five-SM fatbins, and the SASS of `tfq6.cu` on main
and PR 2. Under the GPU lock: `tfq6-rows-contract` (1, 2, 5), `tfq6-expert-rows` (2, 5), `mla-k16w` and `mla-time`
(3), `moe-time` (4, `tools/upstream/moe_time.zig`, main's warp kernel against the row kernel at 1-8 rows, kept
outside the PR), `kernel-contract moe` (4), `kernel-contract-limits` on nvcc 13.0 and 13.3 for main and 1-5 with
problems diffed against main's, then the full `kernel-contract --jobs 2` on 3 and 4. When this doc was written
the builds of main and PR 1 had finished and PR 2's was running; the summary lands in
`results/upstream/run37-summary.txt`.

## CONTRIBUTING pass, 15 December

Four gaps against CONTRIBUTING.md closed on all 18 branches. Git only on the workstation; nothing pushed.

| Branch | Head | Change from the run-37 head |
| --- | --- | --- |
| `up-fix-nvfp4-tile` | `16c601d355` | identity only |
| `up-ling-1` | `e8b77d046f` | identity only |
| `up-ling-2` | `cb76c6f392` | identity, one comment, grouped-load loop inlined (600 lines) |
| `up-ling-3` | `762825d1e0` | identity only |
| `up-ling-4` | `8e94571b43` | identity, one comment |
| `up-ling-5` | `f65fa3c662` | identity, carries 2's changes |
| `up-ling-6` | `334c6c8722` | identity only |
| `up-ling-7`, `8` | `4856f76618`, `b6bb0223f8` | identity only |
| `up-ling-9` | `6593fe8feb` | identity, one comment |
| `up-ling-10` | `66f3747a93` | identity, carried 1, 2 and 4 now equal their PRs |
| `up-ling-11` | `2d6f60bd86` | identity, two comments |
| `up-ling-12` | `37b8b4146f` | identity, `TF_LING_MLA_K16W` opt-in |
| `up-ling-13` to `17` | `68fd300e5b`, `89c370f6e3`, `f0fd37faf6`, `cf17cd6ef3`, `4e214e98eb` | carried; 17 one comment |

- **Identity.** Every commit now has author and committer `Anders Jensen-Waud
  <5827908+ajensenwaud@users.noreply.github.com>`, as on #2340; `user.email` is set in the TensorFold repo and this
  one. `tools/upstream/reidentity.py` rewrote emails only, with author and committer dates kept; every head's tree
  equals its run-37 tree. Old heads: `refs/up-ling-old6/*` (before identity), `old7` (before the fixes), `old8`
  (before the loop inline).
- **Opt-in.** PR 12 switched all Ling decode attention, Ling-3.1 included, to PR 3's 16-key stages, about 1e-4 off
  main's tiles. Main's chunk tiles and GLM's merge are the default again, call for call as on #2340.
  `TF_LING_MLA_K16W=1` picks the 16-key stages. It is registered like `TF_GLM_VISION_FUSED`: an environment rule
  (flag, `0 or 1`), a `profile.zig` row of class `arithmetic`, and rows in `environment.md`, `environment-names.md`
  and `profiles.md`. A host test in `ops.zig` checks that unset and `0` keep the tiles, `1` picks the stages and `2`
  is refused. The commit is now "ling: opt into 16-key decode attention with TF_LING_MLA_K16W". 12 is 541 Zig lines
  (added plus deleted), 174 of them PR 3's.
- **Other default paths, Ling-3.1 on #2340.** Read from the diffs; no other arithmetic change found.
  - 7: config and MTP discovery only. 8, 9, 14's plan and 10's windows: TFQ6 packs only, a format #2340 does not load.
  - 10's router: the top-k adds the router's K slices in slice order, the order of `glue.sliceSum`.
  - PR 4's row form, reached at 1-8 rows: the top-k weights sum in pick order with `__fadd_rn`, as the warp form does.
  - 11 and 14: drafts are verified, so tokens equal plain decode; `--mtp-window` changes only what the MTP layer reads.
  - 12's `tf_ling_kvb`: bit-equal to the lane over 1,424,128 outputs (gate test).
  - 13: YaRN only under `--rope-yarn`; the split cache only past 262,144, which #2340 refuses.
  - 15: kept rows stay in their slot; resumes equal fresh passes (`ling_lanes_bytes`).
  - 16 and 17: MRoPE only when a prompt carries pictures (`turn` takes the 1D rope otherwise).
- **Carried PRs.** `tools/upstream/carried.py` compares each PR's added and removed lines with the commits a later
  branch carries. 10 carried a stray ERNIE line in `main_usage.zig` and lacked PR 4's records, doc paragraph and test
  name; both fixed. 1-2 in 10, 4 in 10, 3 in 12 and 5 in 14 now show 0 files differing.
- **Comments.** `tools/upstream/comment_scan.py` lists added comment lines with numbers, dates, history words, refs or
  over 120 columns: 83 hits. Six were rewritten in the commit that adds them: the "~20 us" (4, 10), "compile as
  before" (2, 10), "#804" (9), "measured at TP=2 ... 18 ms" and "were slower drafted" (11), and "on a GB10" (17); 12's
  "main's merge took them" went with the opt-in. Records headers naming nvcc versions follow main's convention.
- **PR 2 size.** `pr_check` found `tfq6_moe.cuh` at 604 lines on main (main grew it to 576). The grouped loads ran
  one pass of a `G = 8` loop over 8 steps; that pass is now inline, the same loads and sums, 600 lines. 10 carries
  the same edit (595 lines). Its SASS against the old head is still to compare.
- **pr_check.** `tools/pr_check.py` from origin/main, each head in its worktree, `--base` main for 1, 3, 4, 6 and the
  fix, otherwise the parent branch (536eb68b1 for 7): 0 errors on all 18 heads, lean 0 new (43 on main's line, 44 on
  #2340's). Three advisory warnings on each: no `--pr` for the Unreleased line, and two inherited import cycles.
- **Host checks.** Not run yet: run 37 had not written `done`. `tools/upstream/contrib-ship.sh` ships the 12 changed
  heads and runs `contrib-check.sh` on nv01 under the build lock (fmt, lean, env_names, `test-ling-host`,
  `test-cuda-host`, `compile-cuda-tests`). Locally `zig fmt --check` and `zig ast-check` are clean on every changed
  Zig file.

## Draft PR texts

### 1. TFQ6: Faster decode of several rows on CUDA

When a TFQ6 model checks draft tokens, each extra row of the window reads every weight matrix again, so a
four-row window costs nearly four times one row. On Ling-3.2-flash at TP=2 an extra verify row cost 18 ms, which
held drafted decode to 25-30 tokens a second. This PR adds a decode kernel that reads each matrix once for up to
eight rows and gives every row the same bytes as its own one-row launch.

- **What this changes.** `matvecDecodeA16Rows` runs 2-8 rows from one read of the weights. One row, an A8 matrix
  or mixed-rate weights take main's kernel as before. No family on main calls it yet; Ling-3.2-flash will.
- **Exactness.** `tfq6-rows-contract` checks each row of a window against its one-row launch at rates 8 and 10,
  with NaN and infinities in the input, and keeps main's row split as a planted control.
- **Other families.** Main's one-row kernels now load their weight words through a shared helper. On a GB10 all
  64 output hashes of main's TFQ6 dense and expert kernels equal main's, and one-row decode times match within 1%.
- **Checks.** `zig fmt` is clean, the lean checker counts 43 as on main, and the new kernels compile for all five
  SMs under nvcc 13.0 and 13.3.

<details><summary>Receipts</summary>

GB10, CUDA 13.0 kernels, the kernels and tests of `059dbc8da`; `b545df54a` only adds the `tfq6` image to the
contract's lookup.

- **Contract.** `SUMMARY tfq6 rows 2 kernels: 2 pass gates 1-4, 0 fail; 1 controls: 1 red as planted, 0 missed`
- **Limits.** From `kernel-contract-limits` on five-SM fatbins: every rows kernel uses 80 registers and 20,480
  static shared bytes on sm_80, 86, 89, 120 and 121. nvcc 13.3 compiles the same registers and shared bytes.
- **Hashes.** `tfq6-bytes` (a receipt tool kept outside the PR) hashes one-row and four-row dense decode at all ten
  rates on three shapes, and routed experts at widths 512 and 1536. All 64 hashes equal main `bf6ef5563`'s.

| One launch, us | main, two runs | this PR |
| --- | --- | --- |
| Dense 2048 x 2048, rate 8 | 12.14, 12.08 | 12.02 |
| Dense 8192 x 2048, rate 10 | 32.69, 32.68 | 32.67 |
| Dense 2048 x 4096, rate 10 | 20.26, 20.23 | 20.21 |
| Experts 2048 x 512, 8 picks, one row | 64.53, 64.49 | 64.47 |

Ling-3.2 results from the source branch (this PR and the next together): an extra verify row went from 18.1 to
8.2 ms, and drafted decode from 25-30 to 31.5-37.2 tokens a second. They return with the Ling PRs.
</details>

### 2. TFQ6: Faster MoE experts for several rows on CUDA

Decoding a TFQ6 MoE model on one GB10 runs each token's routed experts as one small launch, and narrow experts
leave most of the GPU idle. A verify window makes it worse, since its rows run one after another. This PR runs
gate and up in their own blocks when experts are narrow, lets a window's rows share one launch, and lets rows
that pick the same expert share one decode of its weights, with every row keeping its one-row bytes.

- Stacked on PR 1; only the two commits above it are new.
- **Exactness.** `tfq6-expert-rows` runs windows of 1 to 32 picks on a narrow and a wide layer, five times each,
  with NaN and infinities in the input. Every row equals its own one-row launch, and a control that reads the
  next row's picks goes red.
- **Other families.** Qwen4-35B-A3B's experts are narrow, so its one-row decode takes the split gate and up. On a
  GB10 their outputs hash as on main, and one row of experts at its width runs 9% faster. Served, the model gives
  the same tokens as on main at the same decode speed, about 15 tokens a second.
- **Checks.** As for PR 1.

<details><summary>Receipts</summary>

GB10, CUDA 13.0 kernels, the kernels and tests of `b6e35fbb3`.

- **Contract.** `SUMMARY tfq6 expert rows 56 cases: 56 equal the one-row launches, 0 differ; 2 controls: 2 red as
  planted, 0 missed`.
- **Limits.** `moe_gu_half` 80 registers, `moe_gu_finish` 30-32, `moe_gu_group` 110-128 and `moe_down_group`
  106-128 across the five SMs; nvcc 13.3 compiles the same registers and shared bytes.
- **Hashes.** All 64 `tfq6-bytes` hashes equal main `bf6ef5563`'s in each of five runs.
- **Serving.** `TensorFold/Qwen4-35B-A3B-TFQ-2.00` at `e452f940` on one GB10, greedy with thinking
  off, three servers of main and of this PR in turn. All 72 replies hash the same on both, plain and
  with drafting on. The repo's `perf_receipt.py` also finds equal token hashes; it fails only on the
  speed gain, which this PR does not claim for Qwen4.

| Decode, tokens a second | main | this PR |
| --- | --- | --- |
| Six prompts, plain, mean of three servers | 14.99 (14.87-15.09) | 15.25 (15.07-15.59) |
| Six prompts, drafting on, mean of three servers | 14.94 (14.88-14.99) | 15.14 (14.97-15.48) |
| `perf_receipt.py`, plain | 15.11 | 15.10 |
| `perf_receipt.py`, drafting on | 15.08 | 15.07 |

| One launch, us, median of five alternating runs | main | this PR |
| --- | --- | --- |
| Experts 2048 x 512, 8 picks, one row | 64.26 | 57.63 |
| Experts 2048 x 1536, 8 picks, one row | 164.15 | 145.45 |
| Experts 2048 x 512, 8 picks, four rows | 267.56 | 266.34 |
| Experts 2048 x 1536, 8 picks, four rows | 586.14 | 584.80 |
| Dense 2048 x 2048, rate 8 | 12.12 | 12.17 |

One row at width 1536 swung between 152 and 172 us on the earlier head, so I claim no change there. Main's
batched expert kernels compile to main's instructions on this head.
</details>

### 7. Ling-3.2-flash: Read the model's config and find its MTP layer

Serving Ling-3.2-flash with the Ling family on CUDA stops before any weight loads. Its config wraps the text model
inside a vision config and does not list the MTP layer the checkpoint ships, so the family finds neither. This PR
fixes that.

Stacked on #2340; only the three commits above it are new.

**What this changes**
- **Config.** The family reads the text model from the config's `text_config` and accepts Ling-3.2-flash's model
  type.
- **MTP layer.** The loader finds the MTP layer from its weights when the config leaves it out. Nothing drafts with
  it until a later PR.

**Checks**
- **Tests.** A host test parses the published config from a byte-for-byte fixture, and another finds an MTP layer
  that the config leaves out.
- **Lint.** `zig fmt` is clean, and the lean checker and `test-cuda-host` report as on #2340.

### 8. Ling-3.2-flash: Load TFQ6 packs on CUDA

Ling-3.2-flash is published as a TFQ6 pack, which the Ling family on CUDA cannot read. TFQ6 keeps the weights in
its own shard files beside the config, a layout the family's loader does not know. This PR teaches the loader to
read them.

Stacked on #7; only the commit above it is new.

**What this changes**
- **Loading.** The loader reads a TFQ6 pack's projections and experts whole on one GPU, or cut in half for two GPUs
  along whole 128-wide blocks.
- **Refusals.** A matrix with mixed rates inside it is refused by name. The engine refuses to run TFQ6 weights until
  the next PR adds the kernel calls.

**Checks**
- **Tests.** Host tests in `weights_tfq_test.zig` cover the pack reader and its cuts.
- **Lint.** `zig fmt` is clean, and the lean checker and `test-cuda-host` report as on #2340.

### 9. Ling-3.2-flash: Serve TFQ6 packs on one or two GB10s

With TFQ6 packs loading, the Ling family on CUDA still cannot run them. Nothing sends a TFQ6 matrix to main's TFQ6
kernels, and on two GPUs the KDA layers stay whole. This PR fixes that.

Stacked on #8; only the four commits above it are new.

**What this changes**
- **Kernels.** Projections and experts run on main's TFQ6 kernels. An A8 pack's prompt rows run on the int8
  kernels, and its decode rows on bf16 activations.
- **Two GPUs.** The KDA layers are cut in half across the two ranks, like the other layers.

**Checks**
- **Device.** On two GB10s, 64 greedy steps of the TFQ6 pack give the same tokens and logits bytes on every
  row as #10 and #11 do. One GB10 is still to be measured.
- **Lint.** `zig fmt` is clean, and the lean checker and `test-cuda-host` report as on #2340.

### 10. Ling-3.2-flash: Faster drafted decode on CUDA

Decoding Ling-3.2-flash with drafts on two GB10s ran at 25-30 tokens a second. Every row of a verify window read
each TFQ6 weight matrix again, so checking four draft tokens cost nearly four plain steps. This PR has a window read
each matrix once, which took drafted decode to 31.5-37.2 tokens a second on the source branch.

Stacked on #9, with the commits of #1, #2 and #4 below its own; only the last two commits are new.

**What this changes**
- **Projections.** A window's rows run on the rows kernel from #1 and write straight into place.
- **Experts.** A window's experts share one launch, and rows that pick the same expert share its decode (#2).
- **Routing.** The router's partial sums go straight into the top-k from #4, so no sum kernel runs between them.

**Checks**
- **Device.** On two GB10s, every row of a four-row window has the same token and logits bytes as plain decode,
  over 64 steps of the TFQ6 pack.
- **Contracts.** On a GB10, the TFQ6 rows kernels pass, 56 of 56 expert cases equal the one-row launches, and the
  MoE glue test passes; every planted control fails as it should.
- **Lint.** `zig fmt` is clean, and the lean checker and `test-cuda-host` report as on #2340.

### 11. Ling-3.2-flash: Add the MTP drafter

Serving Ling-3.2-flash, a reply only gets drafts when it repeats text from the context. The model ships an MTP
layer, a small extra layer that guesses the next tokens, but the server cannot use it. This PR drafts with it, two
tokens a round by default.

Stacked on #10; only the four commits above it are new.

**What this changes**
- **Drafts.** Each round the MTP layer drafts, and the model checks the drafts in one window. Drafts copied from
  the context stay on beside it.
- **Setting.** `--mtp-drafts` sets the drafts a round, up to 6, and 0 turns drafting off. `--mtp-confidence` is
  refused, since the layer does not use it.
- **Pricing.** Each stream times its own windows and draft steps and drafts as deep as those times pay for. A
  stream that shares its round with others drafts from the context only.

**Checks**
- **Speed.** Served on two GB10s with `--mtp-drafts 2`, six short prompts decode at 43.6 tokens a second against
  26.2 without drafts. The MTP layer's drafts are kept 64% of the time.
- **Same replies.** Every reply is identical with drafts on and off, and with `--mtp-drafts 0`.
- **Tests.** A host test checks that the server passes `--mtp-drafts` to Ling and refuses `--mtp-confidence`.
- **Lint.** `zig fmt` is clean, and the lean checker and `test-cuda-host` report as on #2340.

### 3. MLA: Faster decode attention at long context on CUDA

Decoding an MLA model at long context on a GB10 spends most of each token in attention over the cache. Main's
kernel needs 93 KB of shared memory a block, so each SM runs one block, and every row writes and merges partial
results for each 512 keys. This PR adds a kernel that reads the cache in 16-key stages, two blocks an SM, and gives
deep rows wider chunks. On a GB10 one row's attention at 262,144 keys takes 1.30 ms instead of 2.04 ms.

- **What this changes.** `Mla.chunksK16w` and `Mla.mergeK16w` are new. Main's kernels are untouched and no family
  on main calls the new ones yet; Ling-3.2-flash will.
- **Exactness.** The new kernel adds each key's products in a different order from main's, so the two agree within
  the float64 bound rather than bit for bit. `tf-cuda-test mla-k16w` runs gates 1-4 against main's float64
  reference on normal and wide chunks, with NaN and infinities in the input and two planted controls. It also checks
  that every row of a window equals its own one-row launch.
- **Checks.** `zig fmt` and the lean checker are clean, and the records hold nvcc 13.0's and 13.3's usage on all
  five SMs.

<details><summary>Receipts</summary>

GB10, CUDA 13.0 kernels, ReleaseSafe runner, the kernels and tests of `66aad460b` (the same patch as the rebased
head; run 37 repeats it on `894cb881c`).

- **Contract.** `SUMMARY mla k16w 2 kernels: 2 pass gates 1-4, 0 fail; 2 controls: 2 red as planted, 0 missed; 2 of
  2 windows equal their one-row launches`

| One rank's 32 heads, us | main's tiles, one row | this PR, one row | main's tiles, three rows | this PR, three rows |
| --- | --- | --- | --- | --- |
| 2,048 keys | 49.4 | 39.0 | 49.3 | 39.1 |
| 32,768 keys | 222.8 | 195.6 | 427.0 | 260.7 |
| 131,072 keys | 971.8 | 660.9 | 1,751.0 | 1,314.8 |
| 262,144 keys | 2,038.2 | 1,296.7 | 3,471.8 | 2,519.0 |

Each figure is the median of seven alternating runs of 20 launches (`mla-time`, a receipt tool kept outside the PR).
</details>

### 4. MoE: Faster group-limited routing for a few rows on CUDA

Decoding a model that routes over 512 experts in groups, such as Ling, picks each token's experts with one warp a
row. One warp ranking 512 experts takes about 21 us a row, and decode pays that in every MoE layer. This PR gives
each of up to 8 rows its own block, one expert a thread, with the same picks and weights.

- **What this changes.** `MoeGlue` takes the new kernel for up to 8 rows when each group is whole warps and there are
  at most 512 experts. More rows take main's kernel as before.
- **Exactness.** The moe contract now runs Ling's routing at 1 and 8 rows on the new kernel and at 16 and 300 rows
  on main's, with its own planted control for the tie rule between equal groups.
- **Checks.** As for PR 3.

<details><summary>Receipts</summary>

Pending run 37 on `5f075afda`: the moe lines of `kernel-contract`, `kernel-contract-limits` on both compilers, and
`moe-time` (main's warp kernel against the row kernel at 1, 2, 4 and 8 rows, with picks and weights compared).
Run 36's full `kernel-contract` on `55c646026` aborted in main's own NVFP4 tile setup before any gate; see
"PRs 1-6 on main".
</details>

### 5. TFQ6: Faster MoE experts for several streams on CUDA

When several conversations decode together on a TFQ6 MoE model, each stream runs its routed experts on its own,
so an expert that two streams pick is read twice. PR 2 groups rows by expert only within one window of up to 32
slots. This PR groups every stream's rows by expert through a plan of up to 512 slots, and each row keeps its
one-row bytes.

- Stacked on PR 2; only the commit above it is new.
- **What this changes.** `tfq6.moe_plan.launch` lists the groups in one small launch, then runs gate, up and down on
  them. No family on main calls it yet; Ling-3.2-flash will, with eight agents at once.
- **Exactness.** `tfq6-expert-rows` now also runs planned windows of 1 to 100 rows, up to 512 slots, five times each
  with NaN and infinities in the input. Every row must equal its own one-row launch, a control that reads the next
  slot's picks must go red, and 520 slots must be refused.
- **Checks.** As for PR 3.

<details><summary>Receipts</summary>

GB10, CUDA 13.0 kernels, ReleaseSafe runner, the kernels and tests of `9608c438e` (the same patch as the rebased
head; run 37 repeats them on `3ba89460b`).

- **Contract.** `SUMMARY tfq6 expert rows 80 cases: 80 equal the one-row launches, 0 differ; 4 controls: 4 red as
  planted, 0 missed`
- **Rows.** `SUMMARY tfq6 rows 2 kernels: 2 pass gates 1-4, 0 fail; 1 controls: 1 red as planted, 0 missed`
- **Limits.** Pending run 37, diffed against main's own problems.
</details>

### 6. Server: Test Ling-3.2-flash reasoning and tool calls

Ling-3.2-flash writes its reasoning before `</think>` and its tool calls as `<tool_call>` blocks with
`<arg_key>` and `<arg_value>` pairs. Nothing on main checks that the server turns these into `reasoning_content`
and OpenAI `tool_calls`. This PR adds host tests that do.

- **What this changes.** Four tests run a fake engine's replies through the chat route, whole and streamed:
  reasoning then a call with an integer argument, two parallel calls, thinking off, and a plain answer. No server code
  changes.
- **Checks.** `zig build test-ling-chat-host` passes, and `zig fmt` and the lean checker are clean.

### 12-17

Each opens with Context, Issue, Resolution in three sentences, then Checks. Openings for review:

- **12.** Deep prompts and deep decode are slow on main's MLA kernels. This PR adds #3's decode kernel and a
  tensor-core kernel for the prompt keys behind `TF_LING_MLA_FAST=1`; without it replies equal #11's.
- **13.** The model card allows 1M tokens through YaRN, but the family stops at 262,144. This PR adds YaRN behind
  `--rope-yarn`, so a longer `--context` alone never changes a reply.
- **14.** With several streams, only a lone stream drafts. This PR drafts for every stream in one MTP pass and runs
  their experts through #5's plan.
- **15.** With eight agents at 128K, kept conversation states copied their cache rows and ran the GPU out of room.
  This PR keeps those rows in the stream's slot.
- **16.** Ling-3.2-flash's vision tower is a Qwen tower with a narrower first merger. This PR loads it and gives
  pictures and video their 3D positions.
- **16.** It also ropes picture rows at their own time, height and width with a new kernel.
- **17.** This PR sends pictures and video through the server and passes the tower's rows to rank 1.

## Open questions

1. Stack the family PRs on #2340 as it stands, or wait for the maintainer's integration of #2340 first?
2. The release runs the 8-bit cache, which cannot go upstream. Upstream 1M then needs the bf16 cache: keep the
   split cache over two ranks (PR 13b, ~240 lines), or ship 1M at TP=2 without it if memory allows?
3. Make `slot` the only behaviour for kept rows (PR 15), or keep `copy` as the default?
4. `TF_LING_MTP_DRAFTS` and `TF_LING_MTP_WINDOW`: a server flag, a registered setting, or fixed at 2 and 8,192?
5. Settled: the mixed-rate rows kernel is out of PR 1, since no family reaches it.
6. Open PRs 1-6 on main now, ahead of the family?

## CONTRIBUTING receipts for 10-12, 15 December

`tools/perf_receipt.py` (origin/main, unchanged) run on gx10 + gx11 with a TP=2 launcher as `--base-bin` and
`--head-bin`, since the tool starts one local process; details in `results/upstream/receipts/README.md`.

- **PR 10.** +21.3% drafted decode over #9 (22.89 -> 27.78 tok/s, noise 0.19%), tokens equal, drafted equals plain.
  `verify` passes against #9's head; against `git merge-base origin/main HEAD` it fails as stale base, as it will for
  every stacked PR until its parent lands.
- **PR 11.** +53.1% drafted decode over #10 (27.76 -> 42.50 tok/s, noise 0.06%), same tokens and exactness hash as
  PR 10's receipt, drafted equals plain; `verify` passes against #10's head, fails as stale base against main.
- **PR 12 with `TF_LING_MLA_K16W=1`, the opt-in's speed, default-path tokens and cold 32K reads:** in
  `results/upstream/receipts/summary.txt`. That head's default did not keep PR 11's tokens; the cause and the fix are
  in "PR 12's default equals PR 11" below, and these receipts must be rerun on the new head.
- **Quality.** `tools/quality_receipt` cannot run on Ling yet: the server refuses `logprobs` and `prompt_logprobs` for
  this family. The opt-in's PR either adds them or states the gap and shows greedy agreement instead.

## PR 12's default equals PR 11, 16 December

Served at TP=2, PR 12 (`37b8b4146f`) with `TF_LING_MLA_K16W` unset gave none of PR 11's tokens: 0 of 16 short reply
shas and 0 of 8 `bench_concurrent` rows matched, while a cold 32K prompt read dropped from 95.4 s to 66.3 s.

- **Cause.** The commit "ling: prompt keys and values on tensor cores" swapped the prompt path without a switch. In
  PR 11, `block_mla_prompt.attend` builds each block's keys and values by running kv_b in its loaded format, TFQ6 in
  our pack, on the decode lane (`graph.Ops.lane`, `matvecDecodeA16`). PR 12 ran `tf_ling_kvb` instead, which reads
  kv_b's bf16 copies (each weight rounded to bf16) and sums on tensor cores in another order. The 30% faster cold read
  shows it ran by default.
- **Other commits.** The 16-key decode kernel was already gated: `ops.attention` is its only call site, and the
  prompt path never calls it. `--mtp-window` sets a window on the MTP head's own graph only; the main model's graph
  keeps window 0, so `windowBase` returns 0 and verified tokens cannot change. PR 3's cherry-pick only adds kernels.
- **Switch.** `TF_LING_MLA_FAST` replaces `TF_LING_MLA_K16W` and covers both changes: `1` runs decode attention in
  16-key stages and builds prompt keys and values with `tf_ling_kvb`; unset or `0` keeps PR 11's kernels for both.
  It is registered as before: the environment rule, the `profile.zig` arithmetic row, `environment.md`,
  `environment-names.md` and `profiles.md`. The host test in `ops.zig` checks that unset and `0` select main's decode
  tiles and the lane's prompt keys, `1` selects both fast kernels, and other values are refused.
- **Gate test.** `contract_ling_kvb.zig` now compares the kernel with the served TFQ6 lane (see the correction under
  "Gate test for `tf_ling_kvb`"). PR 12 is 571 Zig lines.
- **Heads.** 12 `34622d73a0`, 13 `b70cb49a37`, 14 `a4fc10ea9b`, 15 `629d734a8b`, 16 `8592b506b4`, 17 `65b977aba2`.
  Old heads are in `refs/up-ling-old10/12` to `17`. 13-17 changed only in context; 16's conflict in `ops.zig` kept
  its rope3 lines beside the renamed switch. PR 16 stays at 599 Zig lines.
- **PR 14.** The other worker's commit "ling: set shared-round drafts from each stream's own timing" (`a1a3c4c4a9`)
  was already on 14 and is carried as `a4fc10ea9b` on the new 13. Any later PR 14 change must be rebased onto
  13 `b70cb49a37`, not the old 13 `68fd300e5b`.

- **Device, pending.** `tools/upstream/s1218-chain.sh` runs on nv01 as `~/up-ling/s1218/chain.sh` (started 23:54,
  log `run.log`, ends `S1218-DONE`). Once `R38-DONE` appears, it builds ReleaseSafe runners for 11 and the new 12
  and 12's host checks under the build lock. Then, under the GPU lock, it runs `ling-tp` on layers 0-7 with a
  2,048-id prompt and plain decode: on 11, and on 12 unset, `=0` and `=1`. It also runs `ling-contract` on 12.
  Layer 7 is MLA, since `layer_group_size` is 8. 12 unset and `=0` must give 11's digest, and `=1` a different
  one. The run's lines with the digests go here when it ends.
- **Served receipts.** Rerun on `34622d73a0`; see "PR 12's served receipts on `34622d73a0`" below.

## PR 12's served receipts on `34622d73a0`, 17 December

Run on gx10 (rank 0) and gx11 (rank 1) by `tools/upstream/receipts2-gx10.sh`, same pack and launcher as the 15 December
receipts. Built heads: 12 `34622d73a0`, 13 `b70cb49a37`; PR 11 reused its `2d6f60bd86` build after its source tree
and gx11's copy were matched by hash. The current heads (12 `86d52365e4`, 13 `431bb546a4`) differ only by one test
line, an example for `TF_LING_MLA_FAST` in `environment_valid_cases.zig`, so the served binary is the same. Files:
`results/upstream/receipts/run2/`, `summary2.txt`, `ling-pr12-default/`.

- **Build.** `zig build install` fails on 12 and on every later head, current ones included: in
  `zig/tests/cuda/contract_ling_kvb.zig` the local `const half = w.len / 2;` (line 119) shadows the file's `fn half`
  (line 161). The runs built the `native` step alone, which gives the same `tensorfold-native`. PR 12 needs the local
  renamed before it goes up.
- **Default.** With `TF_LING_MLA_FAST` unset, PR 12 gives PR 11's tokens: 16 of 16 short reply shas and 8 of 8
  `bench_concurrent` rows. PR 11 today also matches its 15 December run, 16 of 16. A cold 32K prompt read takes
  95.53 s on 12 against 95.50 s on 11, so the tensor-core prompt kernel is off by default.
- **Receipt.** `ling-pr12-default`, base 11, head 12 unset: receipt `3b652f647a7ae3fe`, decode 42.40 -> 42.38 tok/s
  (-0.05%, noise 0.09%), all 4 scored prompts equal, drafted equals plain, control diverged. The exactness hash is
  `078715e30b88`, the same as PR 10's and PR 11's receipts. `verify --expect-base` PR 11's head passes with
  `--allow-no-speedup` and fails without it, on the speed floor alone; PR 12 makes no speed claim by default.
  Against `git merge-base origin/main HEAD` it also fails as stale base, as every stacked PR does.
- **128K on the default path.** The server keeps no prompt cache past its 953 MiB budget at 124K tokens, so every
  request re-reads the prompt, at 175 tok/s on PR 11's prompt path against about 430 with the opt-in. Request 1 gave
  plain 20.2 and drafted 30.49 tok/s, request 2 plain 20.14 and drafted 30.54, both with drafted equal to plain. The
  arm hit its one-hour limit before request 3 and the needle, so it wrote no JSON; its lines are in
  `run2/opt/deep-b.log`.
- **`TF_LING_MLA_FAST=0`.** Same as unset: 16 of 16 short shas and 8 of 8 `bench_concurrent` rows equal PR 11's.
- **Opt-in tokens.** `TF_LING_MLA_FAST=1` changes the tokens, as expected: 0 of 16 short shas and 0 of 8
  `bench_concurrent` rows equal PR 11's, and the 128K plain reply differs from the default's. Drafted still equals
  plain within the arm: 8 of 8 short prompts and 3 of 3 requests at 128K. The 128K needle is found.

Opt-in against the default on the same build, `--context 262144`, tok/s:

| Measure | Default | `TF_LING_MLA_FAST=1` |
| --- | --- | --- |
| Short prompts, plain, mean of 8 | 25.86 | 26.20 |
| Short prompts, drafted, mean of 8 | 42.43 | 42.18 |
| 128K, plain, requests 1 and 2 | 20.20, 20.14 | 22.30, 22.34 |
| 128K, drafted, requests 1 and 2 | 30.49, 30.54 | 30.79, 34.16 |
| 128K prompt read, new tok/s | 175.0 | 430.0 |
| Cold 32K prompt read, `bench_cache --require-cold` | 95.53 s | 66.69 s |

The opt-in's gains are at long context: 11% faster plain decode at 128K, a 2.5 times faster 128K prompt read and a 30%
shorter cold 32K read. Short-prompt decode is within run-to-run noise.

- **Still running.** The same detached job on gx10 (`~/up-tp2/rc/receipts2.sh`, log `receipts2.log`, ends `R2-DONE`)
  goes on to a second default arm, PR 13 at `--rope-yarn 4 --context 1048576` with the neutral needle at 128K, 256K
  and 512K (`res2/n13/`), and a perf receipt of the opt-in against the default (`res2/receipts/ling-pr12-fast`).
  `python3 tools/upstream/receipts2_collect.py` pulls them into `results/upstream/receipts/` and
  `results/upstream/pr12-17/n13-recut/` and rewrites `summary2.txt`.

## PR 14 priced by each stream's own rounds, 15 December

- **Change.** Ling turns on `plain_guard`, so each stream's draft depth in a shared round comes from its own timed
  rounds and the measured plain round of that stream count, down to no drafts. The core cap on busy rounds is dropped. It is one commit on 14, so it rebases.
  A host test in `ling/lanes.zig` checks that two streams draft and eight streams with costly rows do not.
- **Heads.** 13 `68fd300e5b` (unchanged), 14 `a1a3c4c4a9`, 15 `9553d819ad`, 16 `1b98946c97`, 17 `2d7d3557ab`.
  Old heads under `refs/up-ling-old9/14..17` (14 89c370f6e3, 15 f0fd37faf6, 16 cf17cd6ef3, 17 4e214e98eb).
- **Streams.**  tok/s.
  Drafted at least plain at every count: no. 
- **Receipt.** ``; verify against 13's head: == verify --expect-base 68fd300e5bc944de0c9bbd05dda4bd1829ce8222; rc=1; == verify --expect-base 68fd300e5bc944de0c9bbd05dda4bd1829ce8222 --allow-no-speedup; rc=0.
- **Host checks.** pending on nv01 (c9.sh after C8-DONE).
- **Heads it ran on.** Ran on 13 `68fd300e5bc944de0c9bbd05dda4bd1829ce8222` (base) and 14 `c5ed43b7288c82cd65fbb0f49b5ba7744fb2d0ae` (head); the branch now carries the change as one commit, `a1a3c4c4a9` on the old 14 `89c370f6e3`, with the same tree. 12-17 will move under it: PR 12's default path is not bit-exact with PR 11 (0/16 token shas), so its tensor-core prompt kernel goes behind a default-off switch and 13-17 are re-cut. Drafted vs plain and concurrent vs solo stay valid, since both arms share PR 12's code; the receipt holds only for the heads it names.
- Details in `results/upstream/pr14-pricing/README.md`.

## File lengths after a merge with main, 16 December

The rule: no Zig file over 600 lines, and the series must not push any of main's Zig files over 600 once it merges
with current main (`origin/main` `7f0067136a`). Projected length = the file on main plus the net lines PRs 1-6 add
(each from its parent) plus the net lines 7-17 add from `536eb68b1`; a file main lacks counts at its length on 17.

| File | Main | Before: net, projected | After: net, projected | Moved to |
| --- | --- | --- | --- | --- |
| `zig/src/vision/qwen_cuda.zig` | 599 | +7, **606** | +1, 600 | the width is an optional field; no helper (PR 16) |
| `zig/src/native/cuda_refusal.zig` | 587 | +14, **601** | +1, 588 | `native/ling_refusal.zig`, one hook line (PRs 11-13) |
| `zig/src/platform/environment_valid_cases.zig` | 600 | +1, **601** | -2, 598 | `platform/environment_ling_valid.zig` (PR 12) |
| `zig/build/cuda.zig` | 599 | +1, 600 | 0, 599 | `build/ling_vision.zig` registers `ling_cuda` too (PR 16) |
| `zig/src/families/ling/config.zig` | 557 | +32, 589 | +2, 559 | `families/ling/config_vl.zig` (PRs 7, 13) |
| `zig/src/server/cli_test.zig` | 600 | 0, 600 | 0, 600 | not moved: the series adds no lines |
| `zig/src/server/images.zig` | 598 | 0, 598 | 0, 598 | not moved: the series adds no lines |
| `zig/src/server/cli.zig` | 596 | +2, 598 | +2, 598 | not moved: two entries in main's flag tables |
| `zig/src/native/cuda.zig` | 582 | 0, 582 | 0, 582 | under 585 |

- **Moves.** Ling's MTP flag checks and their test live in `ling_refusal.zig`; `cuda_refusal.zig` calls it once and
  asks it whether a model is Ling. Ling's three environment rows, `TF_LING_RANK` and `TF_LING_WORLD` from main
  included, join main's closing line the way Inkling 2's rows do. Ling-3.2's text_config unwrap and 3D rope check
  live in `config_vl.zig`. `ling_vision.zig` now adds the runner's `ling_cuda` module in place of main's line, so
  `build/cuda.zig` gains nothing. `qwen_cuda.zig` keeps one new field, `merger_mid: ?usize`.
- **Still over 585.** Seven files stay over 585 after the merge, all because main already has them there: the
  series adds one line to `qwen_cuda.zig` (600) and `cuda_refusal.zig` (588), two to `cli.zig` (598), and none to
  the rest. Nothing goes over 600.
- **Heads.** 7 `d3c75fb4c3`, 8 `be2b74b478`, 9 `6e8e280f9d`, 10 `21128ec9f6`, 11 `dcf31b36fc`, 12 `471a1656bb`,
  13 `eb22f957ff`, 14 `e8403d3249`, 15 `179df4f0de`, 16 `0ad969975b`, 17 `cd08cada25`; same commit counts from
  `536eb68b1` as before. Old heads under `refs/up-ling-old14/up-ling-7..17` (11 `2d6f60bd86`, 12 `135a37e785`,
  13 `513b61bd4a`, 14 `a7d61671df`, 15 `b362d4afb7`, 16 `bb976c2e8f`, 17 `17f87dcd76`). Re-cut by
  `tools/upstream/recut-lengths.py`: each commit's tree is its old tree with the touched files rewritten from that
  commit's own content, so each move sits in the commit that adds the lines.
- **PR sizes.** Zig lines added per PR, old and new: 7 168 and 189, 11 362 and 376, 12 545 and 558, 16 587 and 585;
  the rest are unchanged. PR 10 adds 809 Zig lines, as before; this pass did not touch it.
- **Workstation checks.** `zig fmt --check` and `zig ast-check` pass on every Zig file each PR adds or changes;
  `lean_check.py` reads 44 problems on every head 7-17, the base's own; `env_names.py` passes on every head.
- **Host checks on nv01** (`~/up-ling/c8`, `check-c8.log`): on 7-15 `zig fmt --check`, `env_names.py` (0 problems), `test-ling-host`, `test-cuda-host` and `compile-cuda-tests`
  pass, and `lean_check.py` reads the base's 44 problems (rc 1 on every head, as before). The first run failed
  `test-cuda-host` on 16 and 17: the weights fixture's `Config` still offered `mid`, not `merger_mid`. 16 and 17
  were re-cut with the field in the fixture (16 `0ad969975b`, 17 `cd08cada25`) and rerun: 16 passes all five
  checks; on 17 test-ling-host pass, test-ling-video-host pass, test-cuda-host pass, compile-cuda-tests pass. Logs: `check-c8-7to17.log` (first run) and `check-c8.log` (16 and 17).

## Final heads, 16 December

- **Recipe note.** PR 13's commit now adds two lines to `docs/recipes/ling-3.2-flash-cuda.md`: set
  `TF_LING_MLA_FAST=1` for long prompts (a 128K prompt reads at about 430 tokens a second against about 175, and the
  replies differ from the default's), and with the bf16 cache two GB10s fit eight streams at `--context 65536`, not
  131072. 14-17 were carried over it by `tools/upstream/recut-doc13.py`: each commit keeps its tree, with the two
  lines at the doc's end. Nothing else changed, so no rebuild was needed for the note.
- **Heads.** 13 `db0f51965b`, 14 `8864f898f6`, 15 `8276849f3c`, 16 `614cc8ebe4`, 17 `4b783853fc`; 1-12 unchanged.
  Old heads under `refs/up-ling-old15/up-ling-13..17`. Each head's parent chain reaches the one below it, the
  commit counts per PR are unchanged (13 1, 14 4, 15 1, 16 1, 17 1), each new head differs from its old one only in
  the recipe doc, and `lean_check.py` reads the base's 44 problems on 13-17.
- **PR 2's loop edit.** The commit that inlined a loop which ran once in `tfq6_moe.cuh` compiles to the same GPU code.
  `tfq6.cu` built for sm_121 with nvcc 13.0 from PR 2's head `cb76c6f392` and from the head before the edit,
  `refs/up-ling-old8/up-ling-2` `d55a7b53a4`, gives byte-identical cubins (sha256 `801506fae4e6`), and
  `sass_norm.py` finds all 64 kernels the same. Run on nv01 in Docker under the build lock; files in
  `results/upstream/final-heads/pr2-sass/`.
- **Receipts job.** `receipts2.sh` ended at 09:12 (`R2-DONE`); `receipts2_collect.py` pulled it in. PR 12's opt-in
  receipt (`ling-pr12-fast`, 12 unset against 12 with `TF_LING_MLA_FAST=1`) reads 42.38 -> 40.65 tok/s (-4.1%,
  noise 0.07%) with 0 of 5 prompts equal, so the opt-in is for long prompts only. PR 13 at `--rope-yarn 4 --context
  1048576` on the default: 128K plain 20.65 and drafted 29.58 tok/s, 256K 16.51 and 21.78, 512K 13.05 and 26.65 on
  request 1, drafted equal to plain at every depth. The 512K prompt read at 36 new tokens a second (7,231 s), and the
  arm hit its time limit before request 3 and the needle.

### Served checks on the final 17 head `4b783853fc`, default settings

Built on gx10 in Docker under its GPU lock by `tools/upstream/final18-gx10.sh` (`zig build install native`, sm_121,
636 s); zig-out copied to gx11 and checked by sha256, 23 files with `libtfvideo.so`. `tensorfold-native`
`2f986d0ffad7fea1`. Rank 0 gx10, rank 1 gx11, `TF_LING_MLA_FAST` absent from both ranks' environments. Files in
`results/upstream/final-heads/served/`.

- **PR 14, streams.** `--parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5`, `multi_probe` at 1, 2, 4
  and 8 streams. Concurrent equals solo and drafted equals plain (both PASS). Total plain and drafted tok/s: 23.37 and
  40.11, 34.04 and 45.74, 46.97 and 53.56, 62.88 and 53.29. At 8 streams drafting is 15% slower in total, at the same
  8.1 tok/s a stream. Lowest free memory gx10 13,026 MiB, gx11 7,763 MiB.
- **PR 15, 8 x 64K kept caches.** Same flags, `lc8.py` at 64K with the fixed nonce. Filling the eight prompts took
  2,020 s. Drafted equals plain on 8 of 8 streams and the streams beside the read equal the drafted round on 7 of 7
  (AGENTS8 PASS). The server log shows every plain, drafted and beside-read request resuming within 8 tokens of its
  prompt's end, 23 of 23, so all eight caches were reused. `lc8.py`'s own count, first token under 10 s, reads 2 of
  8 per round because first tokens queued for 4 to 49 s. Plain 39.03 and drafted 38.81 tok/s in total. A new 64K
  prompt read at 184.6 tok/s beside 7 decoding streams, which ran at 3.5 tok/s each, half their drafted rate.
  Lowest free memory gx10 12,247 MiB, gx11 7,537 MiB.
- **PR 17, vision.** `--vision --context 32768`, `vision_served.py`. The red picture reads 98 prompt tokens and the
  invoice 381, both equal to the processor, answered "Red" and "1,284.50 EUR". The clip is answered right ("to the
  right") but reads 310 tokens against the processor's 318, the known gap: its time-first groups need main's Qwen
  video path, which #2340's base lacks. Drafted equals plain in all three.

## PR 14: drafted never slower than plain, 16 December (in progress)

- **Cause.** On the old 17 head at 8 streams a drafted-mode round that drafts nothing costs 116.7 ms against a plain
  round's 113, because each stream still runs the MTP layer on its own. Verified drafts cost 138 ms for one row and
  182 ms for eight: the ninth row of a round costs about 21 ms. The 15% loss at 8 streams came from uneven finishing,
  as both arms ran at 8.08 tok/s a stream. The same binary was level (67.14 against 66.83) in a second run.
- **Fix so far.** PR 14 gains "ling: skip the MTP layer in rounds that draft nothing": a stream drafting nothing keeps
  its rows and the layer reads them before it drafts again. The shared draft pass stays off; turning it on failed on
  device. No pricing change yet.
- **Heads.** 14 `d49af4e492`, 15 `9eaed13c0b`, 16 `4b7a8971d8`, 17 `2474c2dbb4` (`tools/upstream/recut-p14fix.py`,
  union merge of `engine.zig` for 17); old heads under `refs/up-ling-old16/up-ling-14..17`. PR 14 adds 565 Zig lines;
  `engine.zig` is 582 lines on 17.
- **Measured.** 1 stream 23.44 plain and 40.03 drafted, 2 streams 35.33 and 41.56. 4 and 8 streams, the perf receipt
  and the nv01 host checks are still to do. Details in `results/upstream/pr14-fix/`.

## PR 14: one draft depth a shared round, 16 December (target not met)

- **Change.** 14 gains "ling: check the draft lag's kept rows only while rows are left" (its host test had never run
  and failed) and "ling: draft one depth for every stream of a shared round": a `shared_depths` backend hook lets
  Ling pick one depth (0, 1 or 2) for all streams of a round from its own timed rounds and kept drafts. Lone streams
  keep their own timing. PR 14 adds 598 Zig lines; Ling's unused caller of the shared draft pass went to fit.
- **Measured** (total tok/s, plain / drafted): 1 stream 24.72 / 39.70, 2 streams 35.87 / 41.30, 4 streams 51.09 /
  57.60, 8 streams 60.30 / 52.29 and, second run, 68.28 / 59.16. Drafted is behind plain at 8 streams, so the gate
  for PR 14 is not met.
- **Cause.** The core's window allocator still trims held drafts in shared rounds: at 8 streams most rounds drafted
  a depth Ling chose and then verified none of it. Next: a Ling row policy (`Engine.trim`) that keeps a shared round's
  held drafts whole.
- **Heads.** 14 `87e0ae0fc3`, 15 `c83ae0b10e`, 16 `11dfdb2a3d`, 17 `702f113067`; old heads under
  `refs/up-ling-old17/`. nv01 host checks pass on 14-17, lean 44. PR 14's draft text above still describes the
  shared draft pass and needs rewriting once the change lands. Details in `results/upstream/pr14-fix/`.

## PR 14: every chosen draft verified, 16 December (target met)

- **Cause.** The core window allocator priced and cut each stream's held drafts in shared rounds after Ling had chosen
  their depth, so at 8 streams most drafted rounds verified none. The busy cap was not it (reverted within PR 14).
- **Fix.** "lanes: verify every draft of a shared round set by the family" keeps a shared round's head drafts whole when
  the backend sets shared depths (copies stay with the allocator); "ling: probe a much slower shared-round depth less
  often"; "ling: drop the unused shared draft pass" (PR 14 now adds 457 Zig lines).
- **Speed** (TP=2, `--parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5`, total tok/s plain / drafted):
  1: 24.31 / 39.86, 2: 35.66 / 45.91, 4: 51.66 / 58.52, 8: 54.90 / 61.95, 68.30 / 74.06 and 68.21 / 74.29. Gates
  pass; every 8-stream reply equals the solo plain reply.
- **Receipt.** running when this was written: `run-p14receipt8.sh` on gx10, base 13 `db0f51965b`, head 14 `a4ea9c8bfe` (`~/up-tp2/p14fix/out/fix8r/receipt/`, ends `RECEIPT8-DONE`); the first try failed because only `perf_receipt.py` was unpacked, without `bench_evidence.py`.
- **Heads.** 14 `a4ea9c8bfe`, 15 `9eb4d7f936`, 16 `097e9269f1`, 17 `9c7477b83f`; old under `refs/up-ling-old18/*`. nv01
  host checks pass on all four (lean 44). Details in `results/upstream/pr14-fix/README.md` and `table.md`.

## Opened, 16 December

Fix #8988; PRs 1-17: #8989-#9003, #9005, #9006 (#9004 is not ours). Numbers in `results/upstream/opened.json`.
