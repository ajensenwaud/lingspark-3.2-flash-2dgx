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
