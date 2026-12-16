# Upstream PR texts

Titles, in opening order:

- fix. Contract: Let the full CUDA kernel contract finish on main
- 1. TFQ6: Faster decode of several rows on CUDA
- 2. TFQ6: Faster MoE experts for several rows on CUDA
- 3. MLA: Faster decode attention at long context on CUDA
- 4. MoE: Faster group-limited routing for a few rows on CUDA
- 5. TFQ6: Faster MoE experts for several streams on CUDA
- 6. Server: Test Ling-3.2-flash reasoning and tool calls
- 7. Ling-3.2-flash: Read the model's config and find its MTP layer
- 8. Ling-3.2-flash: Load TFQ6 packs on CUDA
- 9. Ling-3.2-flash: Run TFQ6 packs on CUDA
- 10. Ling-3.2-flash: Faster drafted decode on CUDA
- 11. Ling-3.2-flash: Add the MTP drafter
- 12. Ling-3.2-flash: Faster long context on CUDA
- 13. Ling-3.2-flash: Support a 1M context window
- 14. Ling-3.2-flash: Faster decode with several streams
- 15. Ling-3.2-flash: Keep each conversation's cache with many agents
- 16. Ling-3.2-flash: Add vision capability on CUDA
- 17. Ling-3.2-flash: Accept images and video on the server

## fix. Contract: Let the full CUDA kernel contract finish on main

```markdown
## What this changes

Running `tf-cuda-test kernel-contract` on main on a GB10 stops with a panic in two of main's own tests. The NVFP4 K32 tile test builds its third entry from `up128` since `up128` and `down128` joined `fact.Kind` before `control`, and the sparse pool test reads one element past `keys` for blocks no row closes. This PR fixes both tests; no kernel changes.

- Issue: n/a: a test fix
- Stacked on: main
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `b3d92fc05e`
- Lean checker: 43 on the base and on this head, 0 new findings.
- Tests run: `zig build test-cuda-host` fails the same 2 steps as main does (main's server tests stop on Zig 0.17.0's "disabled due to miscompilations"); every other step passes.
- CI: runs when the PR opens.

## Receipt

- **Main against branch.** On main the run aborts before the first gate of the K32 tile and in the sparse pool test. With this PR both suites pass on a GB10 and their planted controls go red.
- **Still failing on main, not touched here.** The run then stops in `contract_prompt_swiglu.zig` (integer overflow in `gates.prepare`), shows 2 gate failures in Qwen3.5's FP8 decode attention (finite where float64 gives NaN) and 815 stale limit records in other families.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
```

## 1. TFQ6: Faster decode of several rows on CUDA

```markdown
## What this changes

Checking draft tokens on a TFQ6 model runs a window of several rows, and each extra row reads every weight matrix again, so a four-row window costs nearly four single rows. This PR adds a decode kernel that reads each matrix once for 2 to 8 rows and gives every row the same bytes as its own one-row launch. No family on main calls it yet; Ling-3.2-flash does in a later PR.

- Issue: Refs #850
- Stacked on: main
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `e8b77d046f`
- Lean checker: 43 on the base and on this head, 0 new findings.
- Tests run: `zig build test-cuda-host` fails the same 2 steps as main does (main's server tests stop on Zig 0.17.0's "disabled due to miscompilations"); every other step passes; `tf-cuda-test tfq6-rows-contract` passes on a GB10.
- CI: runs when the PR opens.

## Receipt

- **Main against branch.** Main's one-row kernels now load their weight words through a shared helper. All 64 output hashes of main's TFQ6 dense and expert kernels equal main's, and one-row decode times match within 1%.
- **Speed claims.** None on main, since no served path reaches the new kernel yet.
- Runs: Device runs used this commit's content on main `bf6ef5563`; the rebase onto main changed only surrounding lines.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

<details><summary>Kernel contract</summary>

- **Kernels.** `tf_tfq6_decode_a16_rows_r3` to `_r12`, one a rate, replacing a row-by-row loop over `tf_tfq6_decode_a16`.
- **Control.** Main's row-count split posing as the rows kernel goes red at 3x5120x4096.
- **SUMMARY.** `tfq6 rows 2 kernels: 2 pass gates 1-4, 0 fail; 1 controls: 1 red as planted, 0 missed`.
- **Limits.** No new problem lines against main under nvcc 13.0 or 13.3.

</details>

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 2. TFQ6: Faster MoE experts for several rows on CUDA

```markdown
## What this changes

Decoding a TFQ6 MoE model runs each token's routed experts as one small launch, and narrow experts leave most of a GB10 idle; a verify window runs its rows one after another. This PR splits gate and up into their own blocks for narrow experts, lets a window's rows share one launch, and lets rows that pick the same expert share one decode of its weights. Every row keeps its one-row bytes.

- Issue: Refs #850
- Stacked on: #1; only the commit above it is new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `cb76c6f392`
- Lean checker: 43 on the base and on this head, 0 new findings.
- Tests run: `zig build test-cuda-host` fails the same 2 steps as main does (main's server tests stop on Zig 0.17.0's "disabled due to miscompilations"); every other step passes; `tf-cuda-test tfq6-expert-rows` and `tfq6-rows-contract` pass on a GB10.
- CI: runs when the PR opens.

## Receipt

- **Main against branch.** Main's own batched TFQ6 kernels compile to the same SASS on sm_121. Qwen4-35B-A3B's experts are narrow, so its one-row decode takes the split gate and up: served from `TensorFold/Qwen4-35B-A3B-TFQ-2.00` at `e452f940` on one GB10, all 72 replies hash the same on main and on this PR, plain and drafted.
- **Decode speed.** Qwen4 decodes at 14.99 tok/s on main and 15.25 on this PR (means of three servers each); `tools/perf_receipt.py` gives 15.11 and 15.10 with equal token hashes. No speed claim for Qwen4.
- Runs: Device runs used this commit's content on main `bf6ef5563`; the rebase onto main changed only surrounding lines.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

<details><summary>Kernel contract</summary>

- **Kernels.** `tf_tfq6_moe_gu_half`, `tf_tfq6_moe_gu_finish`, `tf_tfq6_moe_gu_group` and `tf_tfq6_moe_down_group`, replacing one launch a row of main's expert kernels.
- **Controls.** Two windows that read the next slot's picks; both red.
- **SUMMARY.** `tfq6 expert rows 56 cases: 56 equal the one-row launches, 0 differ; 2 controls: 2 red as planted, 0 missed`.
- **Limits.** No new problem lines against main under nvcc 13.0 or 13.3.

</details>

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 3. MLA: Faster decode attention at long context on CUDA

```markdown
## What this changes

Decoding an MLA model at long context on a GB10 spends most of each token in attention over the cache, and main's kernel fits one block an SM. This PR adds a kernel that reads the cache in 16-key stages, two blocks an SM, with wider chunks for deep rows: at 262,144 keys one row's attention takes 1.34 ms against main's 2.06 ms. No family on main calls it; Ling-3.2-flash offers it behind an opt-in in a later PR, since its sums run in a different order from main's.

- Issue: Refs #850
- Stacked on: main
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `762825d1e0`
- Lean checker: 43 on the base and on this head, 0 new findings.
- Tests run: `zig build test-cuda-host` fails the same 2 steps as main does (main's server tests stop on Zig 0.17.0's "disabled due to miscompilations"); every other step passes; `tf-cuda-test mla-k16w` passes on a GB10.
- CI: runs when the PR opens.

## Receipt

- **Main against branch.** Main's kernels and their calls are unchanged.
- **Speed.** One rank's 32 heads, median of 7 alternating runs, main's tiles against this kernel: 2,048 keys 49.4 / 39.0 us; 32,768 keys 227.2 / 207.9 us; 131,072 keys 1,008 / 680 us; 262,144 keys 2,060 / 1,344 us (three rows: 3,490 / 2,578 us).
- Runs: Device runs used this commit's content on main `bf6ef5563`; the rebase onto main changed only surrounding lines.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

<details><summary>Kernel contract</summary>

- **Kernels.** `tf_mla_chunks_k16w` and `tf_mla_merge_k16w`, against main's float64 MLA reference.
- **Controls.** Queries read from the next head, and a merge with the wrong chunk size; both red.
- **SUMMARY.** `mla k16w 2 kernels: 2 pass gates 1-4, 0 fail; 2 controls: 2 red as planted, 0 missed; 2 of 2 windows equal their one-row launches`.
- **Limits.** No new problem lines against main under nvcc 13.0 or 13.3.

</details>

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 4. MoE: Faster group-limited routing for a few rows on CUDA

```markdown
## What this changes

Decoding a model that routes over up to 512 experts in groups, such as Ling, ranks each token's experts with one warp a row, which takes about 22 us in every MoE layer. This PR gives each of up to 8 rows its own block, one expert a thread, with the same picks and weights: 6.2 us a call. More rows keep main's kernel.

- Issue: Refs #850
- Stacked on: main
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `8e94571b43`
- Lean checker: 43 on the base and on this head, 0 new findings.
- Tests run: `zig build test-cuda-host` fails the same 2 steps as main does (main's server tests stop on Zig 0.17.0's "disabled due to miscompilations"); every other step passes; the moe lines of `tf-cuda-test kernel-contract` pass on a GB10.
- CI: runs when the PR opens.

## Receipt

- **Main against branch.** Picks and weights equal main's at 1, 2, 4 and 8 rows; main's kernel takes 22.6 us a call and this one 6.2 (median of 7 alternating runs of 200).
- **Speed claims.** None on a served model on main, since no family routes this way through `MoeGlue` yet.
- Runs: Device runs used this commit's content on main `bf6ef5563`; the rebase onto main changed only surrounding lines.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

<details><summary>Kernel contract</summary>

- **Kernel.** `tf_moe_topk_sigmoid_score_groups_row`, replacing `tf_moe_topk_sigmoid_score_groups` for up to 8 rows.
- **Control.** `tf_ctl_moe_topk_score_groups_row_high` breaks ties between equal groups the wrong way; red.
- **SUMMARY.** Filtered to the moe suites: `51 kernels: 51 pass gates 1-4, 0 fail; 8 controls: 8 red as planted, 0 missed`. Its 9 limit problems are main's TFQ3 and Inkling records.
- **Limits.** No new problem lines against main under nvcc 13.0 or 13.3.

</details>

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 5. TFQ6: Faster MoE experts for several streams on CUDA

```markdown
## What this changes

When several conversations decode together on a TFQ6 MoE model, an expert that two streams pick is read twice, because #2 groups rows by expert only within one window. This PR groups every stream's rows by expert through a plan of up to 512 slots. Each row keeps its one-row bytes.

- Issue: Refs #850
- Stacked on: #2; only the commit above it is new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `f65fa3c662`
- Lean checker: 43 on the base and on this head, 0 new findings.
- Tests run: `zig build test-cuda-host` fails the same 2 steps as main does (main's server tests stop on Zig 0.17.0's "disabled due to miscompilations"); every other step passes; `tf-cuda-test tfq6-expert-rows` and `tfq6-rows-contract` pass on a GB10.
- CI: runs when the PR opens.

## Receipt

- **Main against branch.** Main's kernels are unchanged; no family on main calls the plan yet.
- **Speed claims.** None on main.
- Runs: Device runs used this commit's content on main `bf6ef5563`; the rebase onto main changed only surrounding lines.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

<details><summary>Kernel contract</summary>

- **Kernels.** `tf_tfq6_moe_plan`, `tf_tfq6_moe_gu_plan` and `tf_tfq6_moe_down_plan`, replacing a window at a time of #2's grouped launch.
- **Controls.** Four, including plans that read the next slot's picks; 520 slots are refused.
- **SUMMARY.** `tfq6 expert rows 80 cases: 80 equal the one-row launches, 0 differ; 4 controls: 4 red as planted, 0 missed`.
- **Limits.** No new problem lines against main under nvcc 13.0 or 13.3.

</details>

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 6. Server: Test Ling-3.2-flash reasoning and tool calls

```markdown
## What this changes

Ling-3.2-flash writes its reasoning before `</think>` and its tool calls as `<tool_call>` blocks with `<arg_key>` and `<arg_value>` pairs. Nothing on main checks that the server turns these into `reasoning_content` and OpenAI `tool_calls`. This PR adds host tests that do; no server code changes.

- Issue: Refs #850
- Stacked on: main
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `334c6c8722`
- Lean checker: 43 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-chat-host` passes (four tests, whole and streamed); `zig build test-cuda-host` fails the same 2 steps as main does (main's server tests stop on Zig 0.17.0's "disabled due to miscompilations"); every other step passes.
- CI: runs when the PR opens.

## Receipt

- n/a: tests only, nothing reaches inference.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
```

## 7. Ling-3.2-flash: Read the model's config and find its MTP layer

```markdown
## What this changes

Serving Ling-3.2-flash with the Ling family on CUDA stops before any weights load. Its config wraps the text model inside a vision config and leaves out the MTP layer the checkpoint ships, so the family finds neither. This PR fixes that.

- Issue: Refs #850
- Stacked on: #2340; only the three commits above it are new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `d3c75fb4c3`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; host tests parse the published config from an exact copy and find the left-out MTP layer.
- CI: runs when the PR opens.

## Receipt

- n/a: nothing serves until the TFQ6 PRs; behaviour for Ling-3.1-flash is unchanged.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 8. Ling-3.2-flash: Load TFQ6 packs on CUDA

```markdown
## What this changes

Ling-3.2-flash at 2.6 bits a weight is published as a TFQ6 pack, which the Ling family on CUDA cannot read. TFQ6 keeps the weights in its own shard files, a layout the family's loader does not know. This PR teaches the loader to read them, whole for one GPU or cut along 128-wide blocks for two, and refuses a matrix that mixes rates.

- Issue: Refs #850
- Stacked on: #7; only the commit above it is new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `be2b74b478`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; host tests cover the pack reader and its cuts.
- CI: runs when the PR opens.

## Receipt

- n/a: the engine refuses TFQ6 weights until #9.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 9. Ling-3.2-flash: Run TFQ6 packs on CUDA

```markdown
## What this changes

Once a TFQ6 pack loads, the Ling family on CUDA still cannot run it: nothing sends its matrices to main's TFQ6 kernels, and on two GPUs the KDA layers stay whole on each. This PR fixes that.

- Issue: Refs #850
- Stacked on: #8; only the four commits above it are new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `6e8e280f9d`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass.
- CI: runs when the PR opens.

## Receipt

- **Exactness.** On two GB10s, `tf-cuda-test ling-tp` runs 64 greedy steps of the pack plain and with four-row verify windows: the saved tokens and bf16 logits (65 rows) are byte-identical, and equal to #10's and #11's.
- Runs: Device runs used earlier heads of this branch; later commits moved code between files and fixed tests and comments, and the host tests pass on this head.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 10. Ling-3.2-flash: Faster drafted decode on CUDA

```markdown
## What this changes

Decoding Ling-3.2-flash with drafts on two GB10s runs at about 23 tokens a second, because every row of a verify window reads each TFQ6 matrix again. This PR makes a window read each matrix once through #1, #2 and #4, which takes decode to 27.8 tokens a second with identical tokens.

- Issue: Refs #850
- Stacked on: #9, with the commits of #1, #2 and #4 below its own; only the last three commits are new (51 Zig lines)
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `21128ec9f6`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; on a GB10 the TFQ6 rows and expert-rows contracts and the moe glue test pass.
- CI: runs when the PR opens.

## Receipt

- **Exactness.** On two GB10s every row of a four-row window has the same token and logits bytes as plain decode over 64 steps.
- **Perf receipt.** `perf_receipt.py`, base #9 and this head: 22.89 to 27.78 tok/s (+21.3%, noise 0.19%), all scored prompts equal, drafted equal to plain. `verify` passes with `--expect-base` #9's head; against the merge base with main it reports a stale base, as for any PR on #2340.
- Receipt file: [perf-receipt.json](https://github.com/ajensenwaud/lingspark-3.2-flash-2dgx/tree/master/results/upstream/receipts/ling-pr10-verify-window). It is not committed here: the receipt check verifies against the merge base with main, which for a PR stacked on #2340 is #2340's base.
- Runs: Device runs used earlier heads of this branch; later commits moved code between files and fixed tests and comments, and the host tests pass on this head.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 11. Ling-3.2-flash: Add the MTP drafter

```markdown
## What this changes

Serving Ling-3.2-flash, a reply gets drafts only when it repeats text from the context. The model ships an MTP layer, a small extra layer that guesses the next tokens, but the server cannot use it. This PR drafts with it, two tokens a round by default, set by `--mtp-drafts`.

- Issue: Refs #850
- Stacked on: #10; only the four commits above it are new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `dcf31b36fc`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; a host test checks that the server passes `--mtp-drafts` to Ling.
- CI: runs when the PR opens.

## Receipt

- **Exactness.** Every reply is identical with drafts on, off and `--mtp-drafts 0`.
- **Perf receipt.** Base #10, this head: 27.76 to 42.50 tok/s (+53.1%, noise 0.06%), tokens equal. `verify` passes with `--expect-base` #10's head.
- **Served.** Six short prompts decode at 43.6 tok/s with `--mtp-drafts 2` against 26.2 without; 64% of the MTP layer's drafts are kept.
- Receipt file: [perf-receipt.json](https://github.com/ajensenwaud/lingspark-3.2-flash-2dgx/tree/master/results/upstream/receipts/ling-pr11-mtp-drafter). It is not committed here: the receipt check verifies against the merge base with main, which for a PR stacked on #2340 is #2340's base.
- Runs: Device runs used earlier heads of this branch; later commits moved code between files and fixed tests and comments, and the host tests pass on this head.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 12. Ling-3.2-flash: Faster long context on CUDA

```markdown
## What this changes

Decoding Ling-3.2-flash at long context spends most of each token in attention over the cache, and reading a long prompt spends most of its time building keys and values. This PR adds `TF_LING_MLA_FAST`, off by default, which runs #3's decode attention and a new tensor-core kernel for prompt keys; their sums run in another order, so replies differ from the default. It also adds `--mtp-window`, which limits the MTP layer to its newest 8,192 keys and cannot change replies.

- Issue: Refs #850
- Stacked on: #11, with #3's commit below its own; only the last three commits are new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `471a1656bb`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; host tests cover the switch's values and `--mtp-window`.
- CI: runs when the PR opens.

## Receipt

- **Default unchanged.** With the switch unset or 0, served replies equal #11's: 16 of 16 short replies and 8 of 8 concurrent rows. `ling-tp` on layers 0-7 gives #11's digest and output bytes.
- **Perf receipt.** Base #11, default head: 42.40 and 42.38 tok/s, tokens equal; no speed claim.
- **Opt-in at short context.** With the switch on, `perf_receipt.py` measures short-prompt decode at 40.65 tok/s against 42.38, 4% slower, so the switch is for long prompts only.
- **Opt-in.** With `TF_LING_MLA_FAST=1`: decode at 128K 20.2 to 22.3 tok/s plain; a 128K prompt reads at 430 tok/s against 175; a cold 32K prompt in 66.7 s against 95.5. Drafted still equals plain, and the 128K needle is found.
- **Quality receipt.** Not run: `tools/quality_receipt` needs logprobs, which the Ling family refuses. The evidence is greedy agreement and recall above.
- Receipt file: [perf-receipt.json](https://github.com/ajensenwaud/lingspark-3.2-flash-2dgx/tree/master/results/upstream/receipts/ling-pr12-default). It is not committed here: the receipt check verifies against the merge base with main, which for a PR stacked on #2340 is #2340's base.
- Runs: Device runs used earlier heads of this branch; later commits moved code between files and fixed tests and comments, and the host tests pass on this head.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

<details><summary>Kernel contract</summary>

- **Kernel.** `tf_ling_kvb`, against float64 and the TFQ6 decode-lane path it replaces.
- **Control.** Keys and values swapped; red.
- **SUMMARY.** `ling: 12 kernels, 12 pass gates 1-4, 0 fail, 1 of 1 controls caught`.
- **Limits.** All Ling launch lines pass under nvcc 13.0 and 13.3.

</details>

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 13. Ling-3.2-flash: Support a 1M context window

```markdown
## What this changes

The model card serves Ling-3.2-flash up to 1M tokens with YaRN, but the Ling family stops at 262,144, and past that a bf16 cache does not fit beside the weights on each GPU of a pair. This PR adds YaRN behind `--rope-yarn`, so a longer `--context` alone never changes a reply, and at TP=2 splits the cache between the two GPUs past 262,144.

- Issue: Refs #850
- Stacked on: #12; only the commit above it is new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `db0f51965b`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; host tests check YaRN's tables, the flag's ceiling and the split's layout.
- CI: runs when the PR opens.

## Receipt

- **Start.** `--rope-yarn 4 --context 1048576` loads on two GB10s with 17 and 11 GiB free.
- **Decode.** Plain and drafted tok/s on the default kernels: 20.7 and 29.6 at 128K, 16.5 and 21.8 at 256K, 13.1 and 17.9 to 26.7 at 512K; drafted equals plain throughout.
- **Recall.** A fact planted at about 393K in a 512K prompt, past the split, is found (earlier head, same split code).
- **Prompt reads.** With the default kernels the 128K-512K prompt reads at 163 down to 36 tok/s, so the recipe doc recommends `TF_LING_MLA_FAST=1` for long prompts.
- Runs: Device runs used earlier heads of this branch; later commits moved code between files and fixed tests and comments, and the host tests pass on this head.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 14. Ling-3.2-flash: Faster decode with several streams

```markdown
## What this changes

When several conversations decode together on Ling-3.2-flash, only a lone stream drafts and each stream reads the expert weights on its own. This PR lets every stream of a shared round draft one depth, the one whose timed rounds give the most tokens a second, and checks every draft it chose. It also groups the streams' experts through #5 and replays shared rounds as CUDA graphs.

- Issue: Refs #850
- Stacked on: #13, with #5's commit below its own; only the last two commits are new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `45c84c88a2`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; host tests check that eight streams pick one depth by their timed rounds and that a stream drafting nothing leaves its rows for later.
- CI: runs when the PR opens.

## Receipt

- **Streams.** Total tok/s at `--parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5`, plain and drafted: 24.3 and 39.9 at 1 stream, 35.7 and 45.9 at 2, 51.7 and 58.5 at 4, 54.9 and 62.0 at 8. Two more runs at 8 streams gave 68.3 and 74.1, and 68.2 and 74.3.
- **Exactness.** Concurrent replies equal solo ones, and drafted equal plain, in all three runs.
- **Perf receipt.** Base #13, this head, one stream: 42.30 to 42.93 tok/s (+1.5%, noise 0.14%), tokens equal; `verify` passes with `--expect-base` #13's head.
- Receipt file: [perf-receipt.json](https://github.com/ajensenwaud/lingspark-3.2-flash-2dgx/tree/master/results/upstream/pr14-fix/receipt). It is not committed here: the receipt check verifies against the merge base with main, which for a PR stacked on #2340 is #2340's base.
- Runs: Served runs used this head's own build.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 15. Ling-3.2-flash: Keep each conversation's cache with many agents

```markdown
## What this changes

Running eight agents on Ling-3.2-flash, each kept conversation copied its cache rows aside, and the copies ran the GPUs out of memory. A copy is needed only when another conversation takes the slot. This PR keeps those rows in the conversation's own slot and retires a kept state once anything writes over it.

- Issue: Refs #850
- Stacked on: #14; only the commit above it is new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `ca4a0596f1`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; `tf-cuda-test ling-lanes` on layers 0-7 passes 108 of 108 on a GB10.
- CI: runs when the PR opens.

## Receipt

- **Agents.** On two GB10s, eight agents with 64K conversations each resume within 8 tokens of their kept prompt, in all 23 requests. Decode totals 39.0 tok/s plain and 38.8 drafted, drafted equal to plain.
- **Prompt reads.** A new 64K prompt reads at 185 tok/s while the other seven decode beside it with `--decode-share 0.5`, and their replies equal the drafted round's.
- Runs: Served runs used this head's code (the final build of #17, which contains it).
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 16. Ling-3.2-flash: Add vision capability on CUDA

```markdown
## What this changes

Ling-3.2-flash ships a vision tower, which the Ling family on CUDA cannot load. The tower is main's Qwen tower with a narrower first merger layer, and pictures and video need positions in time, height and width. This PR loads the tower and gives pictures and video frames their positions, sampled and sized as the checkpoint does.

- Issue: Refs #850
- Stacked on: #15; only the commit above it is new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `3e5f0fc516`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; `tf-ling-vision` passes on a GB10.
- CI: runs when the PR opens.

## Receipt

- **Tower.** Against the checkpoint's fp32 run the tower reaches a cosine of 0.9947 on a picture, 0.9996 on an invoice and 0.9989 on a clip; the checkpoint's own bf16 run reaches 0.9923 and 0.9988 on the first and last.
- Runs: Device runs used earlier heads of this branch; later commits moved code between files and fixed tests and comments, and the host tests pass on this head.
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

<details><summary>Kernel contract</summary>

- **Kernel.** `tf_ling_rope3`, against the plain rope and float64.
- **SUMMARY.** Its checks in `tf-ling-vision` pass.
- **Limits.** All 40 Ling launch lines pass under nvcc 13.0 and 13.3.

</details>

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```

## 17. Ling-3.2-flash: Accept images and video on the server

```markdown
## What this changes

With the vision tower loaded, the server still cannot send pictures or video to Ling-3.2-flash: a request's media never reaches the model, and at TP=2 the second GPU never sees the tower's output. This PR fixes that and counts the tower's memory and a request's pixels.

- Issue: Refs #850
- Stacked on: #16; only the commit above it is new
- `atc overlap --json`: ATC-AT-OPENING

## Checks on this head

- Head commit: `94fd16ee63`
- Lean checker: 44 on the base and on this head, 0 new findings.
- Tests run: `zig build test-ling-host`, `test-cuda-host` and `compile-cuda-tests` pass; `test-ling-video-host` passes.
- CI: runs when the PR opens.

## Receipt

- **Pictures.** On two GB10s a red square and an invoice read 98 and 381 prompt tokens, as the checkpoint's processor does, and are answered correctly.
- **Video.** A short clip is answered correctly but reads 310 prompt tokens against the processor's 318: main's Qwen video path groups frames the checkpoint's way, and #2340's base predates it.
- **Exactness.** Drafted replies equal plain ones in all three.
- Runs: Served runs used this head's code (the final build of #17, which contains it).
- Environment: Zig 0.17.0, CUDA 13.0 kernels (records also from nvcc 13.3), NVIDIA GB10 (DGX Spark), Ubuntu 24.04. Ling runs use `inclusionAI/Ling-3.2-flash` at `e3042e5f` through the TFQ6 pack `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw` at `8a7dcb66`, two GB10s at TP=2 over RoCE.

## Checklist

- [x] The title and description match the head commit, including the receipt and the stack.
- [x] Documented behavior, options and capabilities match this head's call sites.
- [x] New tests fail before the change, pass after it, and skip cleanly without their dependency.
- [x] Comments and docstrings are one line. No measurements or history in the source.
- [x] No personal data, machine names, internal hosts or local paths in the diff or its commits.
- [x] Every token still goes through the lane rounds. No serial path, and nothing that needs drafts off.
- [x] Drafted output equals `"draft": false`, a resumed prompt equals a fresh one, and concurrent equals solo.
- [x] No precision traded for speed. If the bits change, the description says which sums change and why.
- [x] A speedup PR includes a `tools/perf_receipt.py` receipt that passes `verify`.
- [x] Decode and prompt processing are no slower than main at one stream and the widest admitted.
```
