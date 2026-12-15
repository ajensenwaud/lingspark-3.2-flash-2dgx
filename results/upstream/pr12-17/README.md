# PRs 13-17 at TP=2 on gx10 and gx11

Served from `up-ling-17` at `24eab2f9d` (12-16 below it), 15 December. The branch has since gained only the `tf_ling_kvb`
gate test (`30e62648f6`), so these results stand for it. Built on gx10 in Docker under gx10's GPU lock (rc 0),
`tensorfold-native` `356756d6e50f88c0`; `zig-out` with `libtfvideo.so` was copied to gx11 and its 23 files matched by
sha256. Pack: `Ling-3.2-flash-TFQ6-xt-mtpft`, two MTP drafts. Scripts: `tools/upstream/pr13-17-tp2-gx10.sh` (run as
`~/up-tp2/t17/run.sh`) and `tools/upstream/serve-t17.sh`, a copy of `serve4.sh` whose guard stops both ranks when a
node falls under 4 GiB available. Logs and JSON are in this directory; `run.log` is the summary.

## PR 13: 1M with `--rope-yarn 4`

- **Start.** `--rope-yarn 4 --context 1048576` loads in 250 s. Rank 0 reports the model at 95.94 GiB and one stream at
  5.95 GiB for the 1,048,576-token window, out of 8.0 GiB left after the 5 GiB reserve.
- **Memory.** Free after load: gx10 16 GiB, gx11 12 GiB. Lowest during the run: gx10 13.8 GiB, gx11 10.2 GiB.
- **Recall.** The needle, planted at about 393K tokens, was NOT FOUND at 512K, and no reply text was kept. The
  release's own split cache gives the same miss, with a reply that refuses the "secret launch code" as an injected
  secret. A neutral needle at the same place is found on 13 with the split on; see `needle13.md`.
- **Same replies.** Drafted equals plain at every depth, 9 of 9 requests.

`lcd.py deep` (as `lc.py`, served name `ling`), one conversation, three 512-token requests a depth:

| Depth | Prompt read, new tok/s | Plain tok/s | Drafted tok/s | Release plain / drafted at 1M |
| --- | --- | --- | --- | --- |
| 128K (131,271) | 407 | 21.48 | 28.78 | 23.68 / 33.31 |
| 256K (262,083) | 285 | 18.00 | 23.82 | 22.13 / 29.04 |
| 512K (525,038) | 196 | 13.65 | 21.66 (16.9-30.1) | not measured |

The release runs an 8-bit cache; the upstream series has none, so it reads twice the cache bytes. That is most of the
gap: 9% plain and 14% drafted at 128K, 19% and 18% at 256K. The release found its needle at 900K on 10 December.

## PR 14: several streams

`multi_probe.py` (served name `ling` matches `mtp_probe.py`, so no copy was needed), `--parallel 8 --context 129024
--decode-share 0.5`, 512 tokens, total tok/s:

| Streams | Plain | Drafted | Release plain / drafted (`speed8.sh`) |
| --- | --- | --- | --- |
| 1 | 26.32 | 42.86 | 25.87 / 42.34 |
| 2 | 39.14 | 48.72 | 39.16 / 47.92 |
| 4 | 54.89 | 55.01 | 54.81 / 57.14 |
| 8 | 62.16 | 57.79 | 68.62 / 62.61 |

Concurrent equals solo and drafted equals plain: both PASS. At eight streams drafting is 7% slower than plain, and
both trail the release by 8-9%; the release has the pair rows kernel that 14 leaves out.

## PR 15: kept caches, 8 x 128K

- **8 x 131072.** Refused at start: eight bf16 streams need 12.03 GiB on each rank and gx11 has 12.00 GiB after the
  5 GiB reserve.
- **8 x 129024.** Started at 1.70 GiB a stream. Reading eight ~128K prompts at once took gx11 down to 4,084 MiB
  available, and the guard stopped both ranks 27 s into the fill (`a8.txt`, `guard.log` line in `run.log`).
- **Result.** No kept-prompt or decode-share numbers. 8 x 128K needs the 8-bit cache, which is not upstream, or a
  smaller setting such as 8 x 64K.

## PR 15: kept caches, 8 x 64K

Served from `up-ling-17` at `01c50098e` (comment fixes only since the runs above), `tensorfold-native`
`fe183a109931eeb9`, gx11 hash check OK on 23 files. `--context 65536 --parallel 8 --mtp-drafts 2 --decode-share 0.5`,
`lc8.py` at 64K, 512 tokens a reply. Logs in `final17/` (`a64.txt`, `a64.json`, `run.log`).

| Round | Total tok/s | Per stream | Kept prompts reused | Same replies |
| --- | --- | --- | --- | --- |
| Fill, 8 x ~64.5K at once | | | | wall 1,185 s |
| Plain | 53.57 | 6.89-7.26 | 8/8 | |
| Drafted | 47.85 | 6.32-9.60 | 8/8 | drafted == plain 8/8 |
| Read beside 7 decoding | 3.06 each (42% of drafted) | | | read == drafted 7/7 |

The new 64,295-token prompt read in 203 s, 317 tok/s. Lowest free memory: gx10 12.2 GiB, gx11 7.8 GiB. `AGENTS8: PASS`.

## PRs 16-17: pictures and video with `--vision`

`vision_served.py` against `gx10:~/ling32-vision/ref`, greedy, drafted and plain:

| Case | Prompt tokens (processor) | Answer | Drafted == plain |
| --- | --- | --- | --- |
| Red picture | 98 (98) | Red | PASS |
| Invoice | 381 (381) | 1,284.50 EUR | PASS |
| Clip | 310 (318) FAIL | to the right | PASS |

The clip is 8 tokens short, two in each of its four frame pairs. The cut of 17 left out one line of `5c01847cd5` in
`zig/src/native/cuda_vision_offer.zig`, the one that sets `time_first`, so the server writes each `<t seconds>` after
its frame pair rather than before it.

I rebuilt 17 with that line restored (`~/up-tp2/t17v`, `tensorfold-native` `6f6837e383296df3`, gx11 hash check OK). The pictures still pass, but the server then refuses the clip with `QwenVideoUnsupported` (`vfix.txt`). Time-first video groups need main's Qwen video path, which #2340's base lacks, so the fix is to carry that path or wait for the rebase onto main.

## One GB10 on nv01 (second run)

Heads `434a345a5` (12) to `6ef68999c` (17). Logs on nv01 in `~/up-ling/s1217/out/`, summary in `docs/UPSTREAM.md`
under "One GB10, second run".

| Check | Result |
| --- | --- |
| `tf-ling-vision`, 16 and 17 | pass: cosine to fp32 0.994706 red, 0.999609 invoice, 0.998860 clip |
| `kernel-contract-limits`, 17 | 40 of 40 Ling lines pass, none stale, nvcc 13.0 and 13.3 |
| `kernel-contract-limits`, 12 and 16 | run4, new runners: 35 and 40 of 35 and 40 Ling lines pass, none stale, nvcc 13.0 and 13.3 |
| `ling-lanes`, 15, layers 0-7 | 103 pass, 4 fail, also with the release's cache settings: the test resumed earliest first, which slot rows make stale. Fixed in 15 (`f7e864c92`); rerun `run5c.log` running |
| Host checks, 12-17 | pass on heads `8f96bde1a` to `01c50098e`, lean 44 each (`final17/check-r6.log`) |
