# Plan: Ling-3.2-flash on two DGX Sparks

Facts behind every number here: `docs/RECON.md`. Estimates are labelled *estimate*. Measured numbers carry their
results path.

## What we are doing

- Done already: Ling-3.1-flash on CUDA at TP=2 (TensorFold PR #2340, marked READY), and the LingSpark 3.1 release
  with YaRN to 1M, the cache split over the ranks and the prompt cache (32-35 tok/s, one stream, 1M window). The
  Ling-3.2 text model has the same shape, so all of that carries over.
- Ours, not done by anyone:
  1. A TFQ6 pack of Ling-3.2-flash sized for 1M on two Sparks.
  2. TFQ6 weights in TensorFold's CUDA Ling family.
  3. The `bailing_moe_v3_vl` wrapper, MRoPE and YaRN in the CUDA Ling family.
  4. The MTP layer as a drafter.
  5. Image and video input: the vision tower, preprocessing and 3D positions.
  6. The recipe: start, stop, Docker, two Sparks.
- Baseline arm A0: LingSpark 3.1's engine on Ling-3.2's text weights through an EXL3 pack, if needed. Otherwise #2340
  plus our patches, text only, copy drafts.

## Status

- 9 Dec: recon done (`docs/RECON.md`). Nothing measured yet.
- 9 Dec: `tfq` 4.2.0 built and installed to `~/.local` on gx10 and gx11 from `ashhart/TFQ` at `b937a2f`
  (`tfq doctor` clean). TFQ has no Ling or bailing family. Conversion goes through its `moe` or `generic` path, and
  the FP8 block-scaled input and per-expert names still need checking (G2).
- 9 Dec: source download running on gx11 to `~/models/Ling-3.2-flash` at the pinned revision (`~/ling32-download.sh`,
  log `~/ling32-download.log`, writes `.revision` when done). About 70 MB/s, so about 2.2 h.
- 9 Dec: Ling support in TFQ, branch `ling` in `~/code/TFQ` (not committed or pushed yet), built and installed on both
  Sparks. Header-only dry run: 442 non-expert linears at 4.09 bpw = 6.95 GiB; 1,094 residuals = 2.36 GiB; no expert
  bytes in the residuals. First real MoE layer (L4, 64 experts): valid TFP6 v6, checksums verified. Encoder choice
  (same 64 experts): exact 365 s, fast 59 s, exact +0.25-0.33 dB SNR at every rate. Fast chosen: about 7.9 min a
  layer, about 9 h for 69 layers on gx11 alone. `~/scratch/L4-{fast,exact}.log` on gx11.
- 9 Dec: expert conversion started on the layers already downloaded (4-11) into `~/models/Ling-3.2-flash-TFQ6` on
  gx11. The full run after the download skips them.
- 9 Dec: qwen4spark stopped on gx10 (Anders' go; log in `~/qwen4spark/logs/` there). The conversion is split: gx11
  converts MoE layers 4-41, gx10 42-72 (`conversion/moe_worker.sh`). Each worker converts a layer as soon as its
  shards are on disk; gx10 pulls them from gx11 over the direct link. Full layer 4: 1,539 tensors, 2.39 GiB at
  2.55 bpw, checksums verified. Projected pack is about 165 GiB of experts plus 9.3 GiB dense and residuals, about
  174.5 GiB.
- 9 Dec: TFQ branch committed as three commits and pushed to `ajensenwaud/TFQ` `ling` (`e07e6bf`), identical to the
  tested tree on gx11. The PR to `ashhart/TFQ` waits for the full pack to check out.
- 10 Dec: all 69 MoE layers converted, each at 2.531 bpw in about 7.6 min: 38 on gx11 (91 GiB), 31 on gx10 (75 GiB),
  166 GiB of experts. The heat ranking came from the router weights on every layer. Running now: copy gx10's layers
  to gx11, then the non-expert pass and validation there (`~/scratch/pack-dense.log` on gx11).
- 10 Dec: stage 2 started. Engine branch `ling32` in `~/code/tf-ling32`: #2340's head `536eb68b1` with current main
  (`ac51fc065`) merged in. The PR sat 2,523 commits behind main; 13 files conflicted, all registry lists, resolved
  as unions. Built clean on gx10 (`~/ling32/build.log`). Unpatched, it refused Ling-3.2 as predicted, one step
  earlier than RECON said: no family registers `bailing_moe_v3_vl`.
- 10 Dec: config admission committed (`a15a978b1`, local only): the VL wrapper is read through `text_config`, the alias is
  registered, one shared expert by default (the reference config class's default; 3.2 leaves the count out), and
  `mrope_section` is accepted, which for text is the plain rope. Ling-3.2 also clamps the routed experts in layer
  64, where 3.1 starts at 65. That is data only; the engine reads the list per layer. `test-ling-host` 69 of 71 pass
  (2 skipped, as before). `tensorfold-native info` now admits the checkpoint: 535.24 GiB of FP8 source weights.
- 10 Dec, for the TFQ loader: TensorFold's TFQ6 MoE path splits experts by count between ranks (ERNIE). Ling's
  #2340 splits every expert's width. TFP6 is designed to cut along any 128-wide boundary without repacking, so the
  Ling loader keeps the width split. A split by count would leave one rank with 5 or more of the 8 experts on most
  tokens: about 27% slower experts, about 6% slower decode (*estimate*). The pack's config.json still declares FP8,
  so the loader must detect TFQ6 by its shards.
- 10 Dec: #2340 as the maintainer reviewed it has no MTP drafter, no YaRN, no cache split over the ranks and no
  kept states in place. LingSpark 3.1 carried those as recipe patches on v1.2.1 (`patches-zig/0001`, `0008`,
  `0013-0026`). They have to be ported onto the restructured family; that is most of stage 2, beside the TFQ loader.
- 10 Dec: TFQ6 loader done (`c04ed5ebb`, worker report; `results/s0-tfq6-first.md`). TP=2 on gx10+gx11, each rank
  half of every head set, expert width and head vocabulary, on main's TFQ6 kernels with no new kernel. Real pack:
  88.54 GiB weights a rank, 24 GiB free at 32K; coherent replies; copy drafts byte-identical to plain. Plain decode
  22.8 tok/s (some runs 19.2-19.6, cause unknown), copy drafts 30-32 tok/s where they hit. Prompt read about 88
  tok/s: main has no A16 prompt kernel for TFQ6, so prompt rows run the decode kernel. Expert gate+up at the
  640-wide half fills 40 blocks on 48 SMs: about 103 GB/s, 8.8 ms of a 44 ms token. KDA projections reach 211 GB/s.
- 10 Dec: 1M port done (`99d6efd87`, `fa6c733c6`, `915c7e6f5`): YaRN from `rope_parameters` or `rope_scaling`, cap
  lifted to 1,048,576, split latent cache on main's existing kernels. Gates passed on a 4-layer slice of the 3.1
  EXL3 pack (split == whole on prompt rows, resumed == fresh, YaRN rope at 900K against float64). Not yet run on
  Ling-3.2 or at 1M. Kept states in place (0021) not ported. Both merged into `ling32` (`527fce80a`), no conflicts.
- 10 Dec: path 1 chosen (Anders): A8 pack. No re-encode was needed. TFQ writes the same weight bytes with or
  without `--a8`; the flag sits only in each header and tensor entry, outside every checksum. Proof: layer 4
  encoded fresh with `--a8` is byte-identical to our layer 4 with the flag set (sha256 `365fef59...`). All 72 shards
  flipped on both Sparks (`conversion/tfq6_a8_flag.py`, reversible), `tfq3-inspect` clean. TFQ fork: Ling packs
  write A8 by default (`acece7b`, pushed to `ajensenwaud/TFQ` `ling`). Worker running on branch `ling32-a8`: A8
  admission, prompt rows on main's int8 kernels, decode kernel by measurement, expert launch fill
  (`results/s10-a8-prompts.md` when done).
- 10 Dec: S10 done on branch `ling32-a8` (`508060267`, local; `results/s10-a8-prompts.md`). Prompt rows on main's
  int8 kernels: 4.8K prompt 91 -> 461 tok/s, 16K 89 -> 417, 56K 81 -> 286 (TTFT 692 -> 196 s). Chunked == whole,
  resumed == fresh, drafted == plain all byte-equal. Closeness: A8 prompt vs A16 KL 0.038, the same as A16 against
  itself with only summation order changed (0.038). Decode stays A16: A8 decode served 18.5-19 against 24.2 tok/s.
  One-row expert gate/up as two blocks (bit-equal): plain decode 22.8 -> 24.2 tok/s.
- 10 Dec: the 1M switches (`TF_LING_YARN`, `TF_LING_KV_SPLIT`) read the raw environment without registered rules;
  registered as word settings with docs (`89d22b50d`). `env_names.py` 0 problems; test-environment-host 59/59,
  test-ling 81/82 (1 skipped), test-ling-host green. `ling32` fast-forwarded to `89d22b50d`: config, TFQ6 loader,
  1M and split cache, A8 prompts, expert launch fix.
- 10 Dec: MTP drafter done (`1f539da27`..`eb5d44bb4`, `results/s1-mtp.md`). Layer 72 found from its weights,
  drafted == plain byte-identical (8 greedy, 5 sampled, 2 streams, resumed). Gain +8-16% (24.0 -> 26.3-27.8 tok/s),
  not 1.5x: a verify row costs ~18 ms on TFQ6 (42/60/78/97 ms at 1-4 rows) against ~7 ms on 3.1's EXL3. Depth 1-2
  best; default 2 from pricing, sweep queued behind the 1M chain (`gx10:~/ling32-mtp/after1m.sh`).
- 10 Dec: 1M serves (`35c5ed528`: server let past 262,144; `results/g4-1m.md`). Free memory at 1M idle 14.6/17.7
  GiB, low 6.99 GiB on gx10 with another job running. Prompt at depth: 173 tok/s at 128K, 107 at 256K, 60 at 512K;
  cold 900K about 6.6 h (fit). Decode 20.0/16.4/13.2 tok/s after 128K/256K/512K. 8 x 128K fits: 32.1 tok/s total.
  YaRN replies coherent, differ from 256K. 900K needle (512K cached + 376K new) running.
  Merged into `ling32` (`dc1739fa1`).
- 10 Dec: Anders: 40-50 tok/s is the bar for publishing. EXL3 is not the route: 3.1 on EXL3 served 33.5-37.4
  drafted and 21.7 plain on the same model shape, with a 44 ms one-row window against 42 ms here. The gap is the
  extra verify row (18 ms against 6-9): main's A16 TFQ6 decode launches one grid plane a row (`.z = rows`), so each
  row re-reads the weights, and window rows run the experts one at a time. Worker on branch `ling32-verify`
  (`results/s2-verify-rows.md` when done). Priced on today's measured rounds with a 7 ms row: 33-39 tok/s
  (estimate). The block drafter (S2) stays on hold until that curve is measured.
- 11 Dec: S2 verify rows done (`e1407a4df`..`4b7ec4241`, `results/s2-verify-rows.md`). Extra verify row 18.1 ->
  8.2 ms (experts now 7.3 of it, bytes-bound); every row byte-equal to its one-row step. MTP greedy 25-30 -> 31.5-37.2
  tok/s, sampled 31.4-36.4; 2 streams 36-39 total; plain 24 unchanged; cap 2 best (+8% over cap 1). Merged into
  `ling32`. Running: quality gate against the FP8 source (`results/q1-quality.md`) and exact levers (rows kernel
  fixed cost ~5 ms a window, router 3.4 + slice-sum 1.9 ms a forward; `results/s3-exact.md`).

## Decisions

1. **One TFQ6 pack, about 185 GB (172 GiB), experts at 2.5 bpw on average.** At 1M, 2.5 leaves 13.7 GiB free a rank,
   2.75 leaves 5.7 GiB and 3.0 doesn't fit (*estimate*, RECON memory fit).
2. **Dense bits are the speed dial.** Dense is 74% of a token's reads. Start with KDA at 4 bits (LingSpark 3.1's
   setting) and MLA, shared experts and the head at 5. Try KDA at 3.5 as a speed lever only if the quality gate
   holds. Speed wins ties.
3. **Expert bits by heat, not uniform.** Mix 2.0 and 3.0 bpw per layer and projection (down projections and the
   first and last layers higher), as LingSpark 3.1 did, averaging 2.5. Calibrate with Hessians, not data-free: on
   Inkling-2-Small (618B, 2.54 bpw), TFQ's calibrated mode cut KL 5.7x against data-free.
4. **Engine: TensorFold main with #2340.** Stack on #2340 until it merges. Each later step is its own PR under 600
   lines of Zig, following CONTRIBUTING.md.
5. **Context: 1M by default (YaRN on), 8 x 128K as the agent setting.** The KV cache splits over the ranks. Both
   shapes need the same 5.6 GiB a rank.
6. **Drafter: the checkpoint's own MTP layer first, copy drafts kept, as LingSpark 3.1 ran.** It ships with the
   model, needs no training and costs about 1.7 ms a drafted token. No DFlash2 exists for Ling-3.2. Training one
   is lever S2: about 10-12 days of both Sparks, with a 48 h pilot before committing.
7. **Vision tower stays BF16, on rank 0.** 0.83 GB, run once per image or clip, never on the decode path.
8. **Recipe follows `lingspark-2dgx` and `inkspark-2dgx`.** Same scripts, settings file and pinned pack.

## Physics (*estimate*)

Bytes a token a rank at batch 1 = 273.8B x 8/512 x expert bits / 8 + 7.78B x dense bits / 8. Effective bandwidth
112 GB/s a rank, 150 stretch. The ranks talk twice a layer, which costs a few more milliseconds a token.

| Experts / dense bits | GB a token a rank | Plain tok/s at 112 / 150 GB/s |
| --- | --- | --- |
| 2.5 / 4 | 5.23 | 21 / 29 |
| 2.5 / 3 | 4.25 | 26 / 35 |
| 2.5 / 5 | 6.20 | 18 / 24 |

- Memory at 1M: weights 86.5 + KV 5.6 + state 0.1 + overhead 8 = about 100 GiB of 114 a rank.
- LingSpark 3.1's 32-35 tok/s already includes MTP drafting (about 2.1 tokens a round). MTP is carried over, not a
  new gain. The speed work is in "Levers and order" below.

## Hypotheses

| ID | Area | Hypothesis | Tested in | Outcome |
| --- | --- | --- | --- | --- |
| H1 | Model | Ling-3.2's text model runs through #2340's code once the wrapper is read; text-only MRoPE equals the plain rope | G1 | |
| H2 | Representation | A calibrated 2.5 bpw TFQ6 pack stays close to FP8: mean KL <= 0.03, top-1 >= 95% | G2 | |
| H3 | Kernels | Main's `tfq6_moe` kernels run Ling's 512 x 1280 experts at TP=2 with no new kernel | G3 | |
| H4 | Memory | 1M fits with >= 6 GiB free a rank at that pack | G4 | |
| H5 | Generation | The MTP layer drafts at 3.1's rate on the new pack: >= 1.5x plain decode on code and agent prompts, same greedy output | G5 | |
| H6 | Vision | The tower can reuse `qwen3_5`'s CUDA ViT with a small adapter | G6 | |
| H7 | Platform | The two Sparks hold the serve for an agent session without running out of memory | G7 | |

## Levers and order

Analysis of 9 December, before any Ling-3.2 serve exists. The basis is the Ling-3.2 headers for bytes and LingSpark
3.1's measured profile for times (`~/projects/lingspark-2dgx/results/g5/`): the text model is the same shape. Every
effect is an *estimate* and an upper bound until served.

One decode row reads 5.67 GB a rank on the planned pack: KDA projections 3.17 (56%), routed experts 1.35 (24%),
shared expert 0.33, router 0.29, head 0.20, MLA projections 0.20, dense MLP 0.13. At 200 GB/s that is 28 ms, 35
tok/s plain. Scaled from 3.1's measured step, expect about 38 ms, 26 tok/s plain and about 37 tok/s with MTP at
short context. The 10 ms over the floor is the link (145 exchanges a row, 3-4 ms), under-filled one-row expert
reads (about 3 ms), the recurrence and small kernels (about 3 ms).

Two facts shape the order. The KDA projections are read once a round whatever the number of rows, so an extra
verified row costs about 7 ms on 38 (measured on 3.1: 44 / 53 / 59 / 66 ms at 1 to 4 rows). Wide verifies are cheaper
here than on any MoE we have measured, so drafter quality pays more. And the cache read at depth costs as much as the
weights by 1M.

| Lever | What changes | Expected | Gate | Status |
| --- | --- | --- | --- | --- |
| S0 | Measure TFQ6's decode kernels on Ling's shapes at TP=2 (KDA 8192x4096 at 4 bits, experts at 2-4) | sets the baseline: EXL3 reached 190 GB/s on projections, TFQ6 here is unmeasured | none | first serve |
| S1 | MTP chain depth 1-6 and confidence cut, swept at 4K, 128K and 900K; deeper chains at depth | 0 to +8% short; more at depth | drafted == plain | never swept on 3.1 |
| S2 | A block drafter trained on the served pack (DFlash2 shape, taps from Ling) | code and reasoning +30-45% short (40-50 tok/s at 3.9-4.9 tokens a round); prose none | drafted == plain | on hold (Anders, 9 Dec); about 10-12 days of both Sparks |
| S3 | KDA gate projections (f, g) at 3 bits, q/k/v/o at 4 | -0.26 GB, up to +4% | per-projection KL, paired GSM8K | needs a sensitivity run |
| S4 | KDA 4 -> 3.5 bits throughout | -0.40 GB, up to +6% (4 -> 3: +12%, rejected on Muse for quality) | KL, paired GSM8K 500 | after S3 |
| S5 | The five KDA projections that share an input read as one launch with one input rotation | up to +4% if it lifts 190 to 210 GB/s | byte-equal | |
| S6 | Router: half on each rank, or 8-bit | -0.14 GB, +2% | routing picks equal (split) or KL (8-bit) | |
| S3b | KDA bits per head: q/k/v/f/g rows are 64 heads of 128, TFQ's 128-row block. Knapsack by sensitivity (diag of the input covariance, tapped in the engine), balanced per rank | same speed at the same average; lets the KDA average reach about 3.25-3.5 with less loss than uniform | KL, paired GSM8K | TensorFold's dense TFQ6 store reads per-block rates; its MoE loader refuses them inside experts |
| S7b | Skip routed experts whose normalised routing weight is negligible | unknown until routing weights are traced; 2 of 8 skipped = -0.34 GB a row and a quarter off each extra verified row | KL, paired GSM8K | lossy; trace first |
| S7 | Expert bits by measured routing, so the most-used experts are not the widest | unknown: hot experts at 4 bits may put the bits actually read well above 2.53 | KL | needs a routing trace |
| S8 | Latent cache at 8 bits | at 900K about 12 ms of a round by bytes (+10%); halves cache memory to 2.8 GiB a rank | needle, paired GSM8K | approved as an opt-in (Anders, 9 Dec) |
| S9 | Decode attention kernel at depth | 3.1's depth cost was about twice what the bytes predict (18.5 tok/s at 900K) | byte-equal or KL | profile first |
| S10 | Prompt read on tensor cores for projections and experts (TFQ6's int8 form) | chunk base 2.2 s -> about 1 s: 600 -> about 1,100 tok/s short, cold 900K 85 -> about 45 min | chunk invariance, resumed == fresh, KL | |
| S11 | Shared rounds as graphs for 2-8 streams | +12-15% (the one-stream gain on 3.1); 8 streams about 85-90 tok/s plain in all | concurrent == solo | 3.1 left them eager |
| S12 | 3.1's kept levers carried over (graphs, RoCE exchanges, expanded prompt attention, kept states on disk) | keeps 3.1's numbers | as on 3.1 | |

Not levers: fusing small kernels (free under graphs), weights on NVMe (about 4 tok/s), splitting layers between the
Sparks instead of widths (halves one-stream speed), tuning the link beyond the fast path.

Order: S0 and S12 with the first serve, then S1, S11, S3-S6 (one pack rebuild covers S3, S4, S6), S10, S9, S8. S2 is
on hold. Anders approved testing KDA below 4 bits (9 Dec); it ships only through the quality gate. Each arm is measured against the one before it on the same prompts.

## Gates

### G0 Scaffold (one session, little GPU)

1. Download the source at the pinned revision to gx11 (3.0 TB free, about 2.7 h at 60 MB/s), then copy it to the NAS.
2. Build TensorFold main + #2340 in its CUDA image. Install the `tfq` converter (needs your approval).
3. Pass: `tensorfold-native info` refuses the checkpoint at `ling/config.zig:382` (the wrapper), as predicted.

### G1 Text admission (one to two sessions)

1. Read `text_config` under `bailing_moe_v3_vl`. Detect the MTP layer from its weights. Treat MRoPE as plain rope
   for text-only positions.
2. Pass: Ling-3.1-flash output is unchanged bit for bit. Ling-3.2 is admitted and a synthetic checkpoint with its
   names runs `ling-forward-synth`.
3. Fallback: none needed. This is a small change.

### G1b Ling in the TFQ converter (one to two sessions)

TFQ (`ashhart/TFQ`) has no Ling family, and its `tfq` command doesn't drive the TFP6 converters TensorFold's CUDA
engine reads. Branch `ling` in `~/code/TFQ`:

1. `tfq` recognises `bailing_moe_v3_vl` and `bailing_hybrid` as family `ling` and runs TFP6 end to end. Experts,
   shared experts and the MTP layer's experts go to `moe_L*.tffp6` (heat43525, about 2.53 bpw; shared 5). The
   other linears go to `tfq6-*.tffp6` (KDA and dense MLP at `--dense-bits` 4, MLA layers at `--mla-bits` 5, head 5).
   Routers, norms, convs, embeddings, the vision tower and its projector stay residuals at source precision.
2. `tfq6-convert --skip-experts` leaves experts to the MoE converter (neither quantised nor copied as residuals)
   and keeps MoE routers as residuals. Without it, the dense pass would take all 212K expert tensors.
3. Pass: a header-only dry run plans 442 linears (6.95 GiB) and 2.36 GiB of residuals with no expert bytes,
   matching an independent count. One real MoE layer converts. The full pack lands at about 172 GiB.
4. Later: Hessian calibration for Ling (TFQ's collector runs the model in PyTorch, which a 560B FP8 model can't do on
   one Spark without layer streaming).

### G2 First pack and closeness (one to two days, mostly conversion time)

1. TFQ6: experts at 2.0 and 3.0 by heat, averaging 2.5. KDA 4, MLA, shared and head 5. MTP experts 2.5. Embeddings
   and vision BF16. Hessian-calibrated. Target about 172 GiB.
2. Pass: against the FP8 checkpoint on held-out text, code and agent traces, mean KL <= 0.03 and top-1 >= 95%. No
   layer diverges.
3. Fallback: raise the hot experts to 3.0 within the 13.7 GiB headroom, keeping >= 6 GiB free at 1M.

### G3 TFQ6 in CUDA Ling at TP=2 (two to four sessions)

1. Routed experts through `tfq6_moe.launchMoe`, each rank on its half, as ERNIE #6789 does. Then the dense weights.
2. Pass: TensorFold's logits match the converter's reference on the same pack (KL <= 0.01). Drafted == plain at
   temperature 0. Chunked == whole, resumed == fresh.
3. Fallback: serve the experts as TFQ6 and the dense weights in a format the family already reads. Say so in the
   README.

### G4 1M context (one session)

1. Bring in LingSpark's YaRN patch with MRoPE, and the cache split over the ranks.
2. Pass: serves at 1M with >= 6 GiB free a rank. Finds a needle at 900K. Short-context scores don't drop with YaRN on.
3. Fallback: 256K by default, 1M one setting away, as LingSpark 3.1 planned.

### G5 MTP drafter (two sessions)

1. Load layer 72 as a draft head and verify through the existing draft path.
2. Pass: same greedy output as no drafts, and >= 1.5x plain decode on code and agent prompts (3.1 measured 1.55x).
3. Fallback: ship with copy drafts. A trained block drafter is lever S2 either way.

### G6 Image and video (three to five sessions)

1. ViT tower, merge and `linear_proj`. Image and video preprocessing. Placeholder expansion. 3D positions.
2. Pass: tower outputs match the reference on pinned inputs (cosine >= 0.999). Image and video answers agree with
   the FP8 model on a fixed set (OmniDocBench sample and a video QA sample) within 2 points.
3. Fallback: none. Multimodal is a requirement. If tower reuse fails, write Ling's own.

### G7 Recipe and serve gate (one to two sessions)

1. `start.sh` and `stop.sh`, Docker on both Sparks, pinned pack and engine. Default 1M with one stream; 8 x 128K
   as a setting.
2. Pass: the agent-serving gate (tool calls, long sessions, no running out of memory). One stream decodes >= 35
   tok/s at the 1M window with drafts. Quality on 500 GSM8K items within 2 points of the FP8 card numbers or
   LingSpark 3.1's 97.6%.
3. The run: `tools/gate/release_gate.sh` on gx10 (`~/ling32-gate`). It serves the final image at 1M for the agent
   probes, the speed check and GSM8K, then at 8 x 128K for four agent probes at once, and writes one pass line per
   criterion to `~/ling32-gate/out/summary.txt`. The Ling-3.2-flash card gives no GSM8K figure, so the bar is
   95.6%, LingSpark 3.1's 97.6% less 2 points, on the same 500 items and settings.

### G8 Upstream (alongside G1-G6)

1. One PR per piece after #2340: wrapper and MTP detection, TFQ6 loader, YaRN with MRoPE, MTP drafter, vision. Each
   under 600 lines of Zig.

## Corrections

- 10 Dec: S10 expected about 1,100 tok/s short prompts; the int8 path reads 417-461 tok/s at 4.8-16K, still below
  LingSpark 3.1's 600-640 on EXL3. TFQ's claim of A8 decode 1.56-1.85x faster than A16 did not hold on Ling's shapes
  (1.04-1.15x dense, slower on the head, 2.3x slower on experts at one row). The gate/up fill fix gave about 2.5 ms
  a token, not 4.
- 10 Dec: prompt reading on the TFQ6 pack is about 88 tok/s, against 600-640 on LingSpark 3.1's EXL3 path. The
  plan had the prompt path (S10) late; it is now the first lever, ahead of decode work. At 88 tok/s a cold 128K
  prompt takes about 25 min and 1M about 3.3 h.
- 10 Dec: MTP gain is +10%, not the 1.5x G5 assumed: multi-row verify on TFQ6 costs ~18 ms a row. The verify
  window, not the drafter, is the decode lever now.
- 10 Dec: deep prompts are the 1M limit, not memory. A cold 900K takes ~6.6 h against 1.4 h on 3.1 (quadratic
  term 2.70e-8 N^2 s dominates past ~80K: attention at depth).
- 10 Dec: 8 x 128K holds the whole cache on each rank (split only past 262,144): 1.58 GiB a stream.
- 10 Dec: gx11's direct-link port is `enp1s0f1np1` (HCA `rocep1s0f1`), not `enp1s0f0np0`.
- 9 Dec: the plan said LingSpark 3.1's 32-35 tok/s came from copy drafts and that MTP would add 30-60%. Wrong: 3.1
  drafted with the MTP layer already. MTP is carried over.
- 9 Dec: RECON said 1M depth adds 0.6 GB a token. Wrong by 9x (one MLA layer counted, not nine): it is 5.4 GB a rank
  at 1M. 3.1 measured 18.5 tok/s at about 900K.

## 13 Dec: release candidate and next order

Release candidate: build `ling32-final` (TensorFold fa358f10d) on pack Ling-3.2-flash-TFQ6-xt with TF_LING_MTP_WINDOW=8192,
TF_LING_TFQ6_WINDOW=group, TF_LING_KV8=on, TF_LING_KV_SPLIT=off (results/s7-overall.md: short drafted 41.0 greedy,
128K 34.4, 256K 27.2; wiki KL 0.161). Per-lever runs stop here; only overall figures from now on.
Order set by Anders: MTP fine-tune on the pack's own outputs, then prompt read, then image and video.
Spread: gx10+gx11 generate MTP training data and run served tests; nv01 benches prompt kernels, then trains the MTP layer.
Workers 13 Dec: ling32-mtpft (dump, data, trainer), ling32-prefill (decomposition, MLA prompt attention).

## 13 Dec: levers from Tech2Wild's recipe (analysis only, nothing built)

Source: github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark (c61526e). Its README states vLLM nightly eff4de9,
TP4 over four Sparks, NVFP4 routed experts (4 bit, A16, Marlin) with everything else the release FP8, MTP 3,
FP8 KV at 1M. Its numbers (T 0.7, thinking off, 8-prompt sweep): 1 stream 32.3 (33.5 BF16 KV at 262K, 20.0 MTP off),
4 streams 64.4 total, 8 streams 82.3-97.7 total; prefill ~470 tok/s at 32K, 300K not finished in 8 min.
Ours (TP=2, T 1.0 sampled or greedy): 1 stream 39.0-41.0 drafted, 26.0 plain; 2 streams 36.0 total; prefill
~400 tok/s at 16-32K, 165 cold to 128K.

Levers, as actions for our TP=2 serve (queued after the MTP fine-tune and the prompt-read fix, in this order):
1. Add `ling3` tool-call parsing and a separate `reasoning_content` field to our serve, so coding agents get tools
   and thinking mode out of the box.
2. Batch decode across streams: run several streams' rows through the grouped-expert kernel in one pass, so a shared
   expert is read once. Target: 4-8 stream totals towards their 64-98 tok/s, from our 36 at 2 streams.
3. Draft for every active stream each round, not only a lone one: per-stream speed in the 8 x 128K agent setting.
4. Interleave prompt reading with other streams' decode: cut long prompts into chunks scheduled between decode
   steps, so one agent's 128K prompt stops freezing the other seven.
5. Raise drafts from 2 to 3 after the fine-tune: one overall measurement with --mtp-drafts 3, kept only if it wins.
6. Port the vision encoder with vLLM's Ling implementation as the reference, and take their solid-red-image check as
   our first image smoke test (part of the image and video work).
Credit: Tech2Wild (tonyd2wild) in the release notes (docs/RELEASE-NOTES.md, Credits) and in any commit that ports one
of these ideas.
Not transferable: NVFP4/Marlin expert format (ours 2.53 bpw TFQ6 is smaller), the Triton FP8 KV shared-memory patch
(we have our own 8-bit cache), DeepGEMM/CUTLASS flags, the torch allocator cap, NFS weights, expert parallel
(untested there). Prefill: no faster path there (they list the same weakness).

## 13 Dec: release candidate moves to ling32-prefill

ling32-prefill (ling32-final + tensor-core MLA prompt keys, default on) passed the quality gate (wiki KL 0.1638 ->
0.1642 on 50 held-out rows) and the served test: 128K cold 800 -> 320 s, +126K to 256K 1,767 -> 427 s, decode
unchanged (results/s9-prefill.md). It is the new base for the MTP layer and the actions list.

