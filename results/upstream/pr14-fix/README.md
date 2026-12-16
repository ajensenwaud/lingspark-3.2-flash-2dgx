# PR 14: drafted decode no slower than plain (work in progress, 16 December)

## Cause, from the old 17 head's round log (`base17-price.log`, TF_SHARED_PRICE_LOG=1, 8 streams, TP=2)

- Plain round of 8 streams: about 113 ms. A drafted-mode round that drafts nothing: 116.7 ms median, so the MTP
  layer's work at depth 0 costs about 3-4 ms a round (each stream runs its own MTP pass: `draft_streams` is not set,
  so the shared draft pass in `draft_shared.zig` never runs when serving).
- Verified drafts at 8 streams: 1 row 138 ms, 2 rows 150, 3 rows 153, 4 rows 161, 8 rows 182. The ninth row of a
  round costs about 21 ms, later rows about 5-6 ms each. A few drafted rows cost far more than they return; drafting
  every stream (8 rows, about 6 tokens) would pay, but the guard's straight-line row price never reaches it.
- Uneven finishing: in the old run (`final-heads/served/multi.json`) both arms ran at 8.08 tok/s a stream; the 15% loss
  came from the tail, where streams that drafted poorly finished last in rounds slowed by other streams' drafts.
- The same old binary gave 67.14 plain and 66.83 drafted at 8 streams in this run (`base17-multi.txt`): the guard's
  outcome at 8 streams differs from run to run.

## Fix so far (PR 14 commit d49af4e492, "ling: skip the MTP layer in rounds that draft nothing")

- A stream that drafts nothing keeps its rows (`draft_lag.zig`), and the MTP layer reads them all, 16 at a time,
  before the stream drafts again. Host tests in `draft_lag.zig` (in `host_test.zig`).
- A first try that also turned on `draft_streams` (one MTP pass for all streams) failed on device with
  `cuMemcpyDtoDAsync: CUDA_ERROR_INVALID_VALUE` in the shared draft pass, which had never run when serving; dropped.
- Not done: pricing change (hypothesis 1), perf receipt, nv01 host checks.

## Measured on the fix (fix3, native 2dfa4829f3258152, gx10 + gx11, --parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5)

See `table.md`. 1 and 2 streams were measured when this was written; 4 and 8 streams were still running on gx10
(`~/up-tp2/p14fix/out/fix3/`, ends `fix3-DONE`; serve logs copied there as r0.log and r1.log).

## One draft depth for every stream of a shared round (16 December, 12:30-13:50): target not met at 8 streams

- **Change.** PR 14 gains `87e0ae0fc3` "ling: draft one depth for every stream of a shared round". A backend hook,
  `shared_depths` (core `backend.zig` +2, `shared_round.zig` +1, forwarded by the CUDA host in `native/cuda_bound.zig`
  +5), lets Ling set a shared round's depths. `ling/shared_depth.zig` times each shared round from one verify to the
  next (rounds with a prompt pass or a lone round between are dropped), keeps decayed ms by stream count and depth
  (0, 1, 2) and decayed kept drafts by depth, runs an unmeasured depth first, runs two rounds at another depth every
  32, and picks the one depth with the most (1 + kept) / ms for every stream. Lone streams keep the core's own timing.
  Host test: 8 streams at 113, 182 and 240 ms pick depth 1 for all when drafts are kept, depth 0 when none are.
- **Draft lag test.** `933768a8f3` "ling: check the draft lag's kept rows only while rows are left". The
  `draft_lag.zig` host test had never run; on nv01 it failed (expected 9, found 0), because it checked the kept rows
  after the final pass had read them. The same commit makes the file's two-line doc comment one line (lean 45 -> 44).
- **Lines.** PR 14 adds 598 Zig lines (565 before). To fit, Ling's caller of the shared draft pass
  (`Lanes.draftShared`, never reached since `draft_streams` is off) and the old per-stream guard test went.
  `engine.draftShared`, `draft_shared.zig` and tp.zig's `draft_shared` step stay, unused when serving.
- **First build missed the hook.** fix4 (`7418050060`): the CUDA host wraps each family backend field by field and
  dropped the new one, so the core's per-stream depths still ran (`round-fix4-multi.txt`, `round-fix4.log`).
- **Cause of the 8-stream loss on fix5.** The core's window allocator (`windows.allocate`) still trims held drafts in
  shared rounds by its own price. At 8 streams 259 of 362 drafted-arm rounds verified no drafts after Ling had chosen
  depth 1 or 2 (`round-fix5-price8.log`), so every stream paid for MTP passes whose drafts were never checked. Those
  rounds never time a depth either (verified depth differs from drafted depth), so the unmeasured-depth probe kept
  firing (depths 1,2,2,1,1,2,2,... in the log).
- **Next step.** Give Ling a row policy for shared rounds (`Engine.trim`, `lanes/trim.zig`) that keeps the held drafts
  whole, so the rows Ling prices are the rows verified; leave lone rounds on `windows.allocate`. Then rebuild, rerun
  1/2/4/8 and 8 again, and redo the receipt.
- **Receipt.** `run-p14round.sh` on gx10 goes on to build 13 and run the perf receipt base 13 `db0f51965b` head 14
  `87e0ae0fc3` (`~/up-tp2/p14fix/out/round/round.log`, ends `ROUND-DONE`; containers `p14fix-*`). It names a head that
  must change again, so it is not one to submit.
- **Heads.** 13 `db0f51965b`, 14 `87e0ae0fc3`, 15 `c83ae0b10e`, 16 `11dfdb2a3d`, 17 `702f113067`
  (`tools/upstream/recut-p14round.py`, clean 3-way replays, no union merges). Old heads under
  `refs/up-ling-old17/up-ling-14..17` (d49af4e492, 9eaed13c0b, 4b7a8971d8, 2474c2dbb4).
- **Host checks on nv01** (`round-check-nv01.txt`, contrib-ship.sh HEADS="14 15 16 17"): fmt, env_names,
  test-ling-host, test-ling-video-host (17), test-cuda-host and compile-cuda-tests pass on all four; lean 44 problems
  on each, the same count as the earlier c8 run. The draft_lag and shared_depth tests run in test-ling-host and
  test-cuda-host.
- **File lengths after a merge with origin/main `4a822db418`.** Files this change touches: `ling/lanes.zig` 427,
  `ling/shared_depth.zig` 76, `core/lanes/backend.zig` 343 and `native/cuda_bound.zig` about 462 (main 341 and 457, plus this change); `shared_round.zig` conflicts
  with main (it did before), 177 lines on main plus one.

## Every chosen draft verified (16 December, 13:50-16:00): target met

- **Cause in the allocator.** `windows.allocate` sends every shared round through `sharedCounts`, which prices each
  stream's held drafts with Ling's plain guard (`verifyPrice`, `allocateDrafts`) and cut them, after Ling's
  `shared_depths` hook had chosen the depth and each stream had already run its MTP pass. Neither a rows cap nor the
  busy cap did it: the busy cap commit (`cd5cdf15f4`) is reverted inside PR 14 by `8864f898f6`, so its net diff is nil.
- **Fix.** `ac7b57d5b5` "lanes: verify every draft of a shared round set by the family": when the backend sets shared
  depths, each head plan of a shared round keeps all its drafts; copies and lone rounds stay with the allocator
  (a first try, fix7, kept copies whole too and put 15-row prompt copies into 8-stream rounds). Price logs: of 209,
  214 and 207 eight-stream rounds after Ling chose depth 1 or 2, none verified zero drafts and 179, 178 and 171
  verified exactly the chosen drafts (the rest are streams ending; `fix8-*-price8.log`, `price8-rounds.py`).
- **Probes.** fix6 (`f860890ac7`, copies whole, 8 streams 62.66 / 59.40) spent 7.5 s of a 65 s arm in depth-2 rounds
  at 8 streams (400 ms each, against 184 ms at depth 1). `a4ea9c8bfe` "ling: probe a much slower shared-round depth
  less often": a depth under 3/4 of the best rate is probed once in 256 rounds, not 32 (host test extended).
- **Room.** `ba4726fd38` "ling: drop the unused shared draft pass": `draft_shared.zig`, `engine.draftShared`, tp.zig's
  `draft_shared` step and `Head.absorbSegs` go. PR 14 adds 457 Zig lines (598 before).
- **Measured** (fix8 = head `a4ea9c8bfe`, native 24e0a5973f95240e, `run-p14fix8.sh`): see `table.md`. Gates on the
  1/2/4/8 run PASS; the two 8-only runs have no solo arm, so their 16 replies each were compared with that run's solo
  plain replies: all equal.
- **Receipt.** running when this was written: `run-p14receipt8.sh` on gx10, base 13 `db0f51965b`, head 14 `a4ea9c8bfe` (`~/up-tp2/p14fix/out/fix8r/receipt/`, ends `RECEIPT8-DONE`); the first try failed because only `perf_receipt.py` was unpacked, without `bench_evidence.py`.
- **Heads.** 13 `db0f51965b`, 14 `a4ea9c8bfe`, 15 `9eb4d7f936`, 16 `097e9269f1`, 17 `9c7477b83f`
  (`tools/upstream/recut-p14fix6.py`; 17's tp.zig takes 17's version without the shared draft step, no union merges).
  Old heads under `refs/up-ling-old18/up-ling-14..17` (87e0ae0fc3, c83ae0b10e, 11dfdb2a3d, 702f113067).
- **Host checks on nv01** (`fix8-check-nv01.txt`): fmt, env_names, test-ling-host, test-ling-video-host (17),
  test-cuda-host and compile-cuda-tests pass on 14-17; lean 44 problems on each, as before.
- **Sizes.** PR Zig lines added: 14 457, 15 184, 16 586, 17 513. After a merge with origin/main `511db10931` no touched
  Zig file passes 600: the longest are `vision/qwen_cuda.zig` and `build/cuda.zig` at 600, `server/images.zig` 598 and
  `core/lanes/windows.zig` 596 (main 592).
- **Slip.** One standalone `zig test` of `shared_depth.zig` ran on the workstation before the commit.
