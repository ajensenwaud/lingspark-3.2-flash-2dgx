# S10: prompt rows on TFQ6's int8 kernels (10 Dec)

Engine: `~/code/tf-ling32-a8` branch `ling32-a8` (on `527fce80a`). Pack: `~/models/Ling-3.2-flash-TFQ6`, every
tensor flagged A8 (same weight bytes as A16). gx10 rank 0 + gx11 rank 1, TP=2, image `qwen4spark-zig:0.17.0`.
Builds: b1 = `eaf776299` (A8 admission + int8 prompt rows), b2 = `508060267` (b1 + the projections/experts switch +
the one-row gate/up launch). Logs and outputs in `gx10:~/ling32-a8/` (names below). Scripts: `r1.sh`, `r2.sh`,
`r3.sh`, `tp2.sh` (ling-tp at TP=2 with a memory guard), `serve2.sh`, `prompt_probe.py`, `decode_probe.py`,
`close.py` (rel L2, top-1, KL of two ling-tp outputs), `kern.py` (nsys kernel table).

## Commits

| Commit | What |
| --- | --- |
| `dcc0f3bb0` | ling: read A8 TFQ6 packs (cut as before; a layer's experts all A8 or all A16) |
| `b41e99848` | ling: prompt rows on TFQ6's int8 kernels (`TF_LING_TFQ6_PROMPT` / `_DECODE`, registered) |
| `eaf776299` | ling: ling-tp reads several id files on one load (test tool) |
| `8222877af` | ling: TFQ6 int8 for the projections or the experts alone (`dense`, `experts` values) |
| `508060267` | tfq6: one-row gate and up in their own blocks (shared kernel, own commit) |

Defaults: prompt `a8`, decode `a16`. Zig: +211/-59 lines over the five commits (ling_tp.zig is 99 of them).

## Gates

Host: `test-ling` 81 pass, 1 skip (new: A8 cut equals its A16 twin, mixed A8/A16 experts refused, mixed row-block
rates still refused); `test-ling-host` 76 pass, 2 skip; `test-environment-host` 56/56; `test-cuda-tfq6-host` 42/42;
`tools/zig/env_names.py` clean for the new names.

Kernel contract (b2, gx10): `tf-cuda-test ling-contract` PASS (`ct-ling.log`); `ernie5_5-tfq6` PASS at A16 and A8,
steps of 4 and of 1 byte-identical (`ct-ernie.log`). ERNIE's widths do not reach the new one-row launch (it takes
over below 96 blocks); Ling's real pack does, below.

Exactness, real pack, TP=2, 4 public texts (`ling_texts.json`, 512 ids each: 256 prompt, 255 forced rows):

| Check | Result | Files |
| --- | --- | --- |
| chunked == whole (A8 prompt cut at 128 vs one chunk) | 1024/1024 rows byte-equal | `cl-a8-res.*` vs `cl-a8.*` |
| resumed == fresh (A8 prompt, resumed at 128) | 256/256 rows byte-equal on each text | `cl-a8-res.log` |
| b2 (new gate/up launch) windows of 4 vs b1 windows of 1 | 1024/1024 byte-equal | `cl-b2-w4.*` vs `cl-a8.*` |
| decode `a8`: windows of 4 vs 1 | 1024/1024 byte-equal | `cl-a8d-w4.*` vs `cl-a8d.*` |
| served drafted == `"draft": false` (copy drafts) | 26/26 pairs identical: 4 short prompts on all 4 serves, 3 long ones (4.8K, 16K, 56K) on 3, the 4.8K on b1 | `s-*-dec.txt`, `s-*-pp.txt` |
| served b1 vs b2 replies | same sha on all 4 short prompts | `s-b1-pa8-da16-dec.txt`, `s-b2-pa8-da16-dec.txt` |

Closeness, teacher-forced (prompt 256 rows, 255 forced decode rows on A16 in every arm, so later rows differ only by
the state the prompt left). Pooled over 4 texts, 1024 rows:

| Arms | rel L2 mean (max) | top-1 | KL mean (max) |
| --- | --- | --- | --- |
| full model: A8 prompt vs A16 prompt | 8.07e-2 (0.78) | 94.53% | 3.83e-2 (2.48) |
| full: same, per text agent / code / en / zh (KL mean) | | 88.3 / 98.8 / 94.9 / 96.1% | 0.136 / 0.0012 / 0.0094 / 0.0066 |
| full: int8 projections alone vs A16 | 8.28e-2 | 94.92% | 5.15e-2 |
| full: int8 routed experts alone vs A16 | 8.29e-2 | 94.43% | 5.14e-2 |
| full: decode `a8` vs `a16` (both A8 prompt) | 7.21e-2 | 95.70% | 2.50e-2 |
| full, A16 floor: rows 192-255 read as decode rows instead of prompt rows (split-K order only), rows 256-382 compared, 508 rows | 7.99e-2 (0.67) | 94.69% | 3.79e-2 (2.37); agent 0.138 |
| 8 layers: A8 prompt vs A16 prompt, TP=2 | 1.38e-2 (0.13) | 97.17% | 2.49e-4 (1.4e-2) |
| 8 layers, A16 floor: TP=1 vs TP=2 | 1.43e-2 (0.10) | 96.29% | 2.63e-4 (9.3e-3) |

Reading: int8 prompt rows sit at the A16 noise floor on both scales. On the 8-layer slice they match TP=1 vs TP=2.
On the full model, A16 against itself with only the float summation order of 64 prompt rows changed lands where A8
does (KL 3.79e-2 vs 3.83e-2, top-1 94.7% vs 94.5%), and so do int8 projections alone and int8 experts alone. The
full-model number is the model's sensitivity to any rounding in the prompt state, mostly on the agent text (41 chat
special tokens; A16-vs-A16 KL 0.138 there). The floor compares rows 256-382, the A8 rows 1-255. Anders judges; no
pass margin is set here. Floor files: `fl-a16-384.*` vs `cl-a16.*` (`r3.sh`).

## Speed (TP=2, one stream, greedy, thinking off, context 262144, YaRN off, both GPUs free)

`serve2.sh` + `prompt_probe.py` (TensorFold docs as prompt text, fresh nonce each, so no cache hit) +
`decode_probe.py` (256 tokens, ignore_eos). Same build (b2) for prompt before/after; b1 vs b2 for the launch change.

| Prompt | Before: A16 prompt (b2) | After: A8 prompt (b2) | Speed-up |
| --- | --- | --- | --- |
| 4,796 tokens | 52.8 s to first token, 90.9 tok/s | 10.4 s, 461 tok/s | 5.1x |
| 16,172 tokens | 182.5 s, 88.6 tok/s | 38.8 s, 417 tok/s | 4.7x |
| 56,052 tokens | 691.9 s, 81.0 tok/s | 195.7 s, 286 tok/s | 3.5x |

(The probe's 64K target came out at 56K tokens; numbers are for the real counts.)

Decode tok/s, 256 tokens:

| Arm | Short prompts plain | Short copy-drafted | After 56K plain | After 56K drafted |
| --- | --- | --- | --- | --- |
| b1, A8 prompt, A16 decode (before the launch fix) | 22.7-22.9 | 22.8-24.1 | | |
| b2, A16 prompt, A16 decode | 24.0-24.1 | 23.4-25.3 | 22.3 | 19.9 |
| b2, A8 prompt, A16 decode (shipped defaults) | 24.2 | 24.1-26.2 | 22.5 | 20.9 |
| b2, A8 prompt, A8 decode | 18.5-19.0 | 17.9-19.2 | 18.0 | 17.3 |

Copy drafts rarely find anything to copy on these prompts (the drafted column is the plain speed plus overhead).

## Decode kernels: A16 vs A8 (nsys, 8 layers, rank 0, `p-*.sqlite`, `kern.txt`)

| Kernel, shape a rank | A16 us | A8 us (+ int8 rotation ~2-4 us an input) |
| --- | --- | --- |
| KDA projection 4096x4096, 4 bpw, 1 row | 40.5 | 38.8 |
| same, 4 rows | 95.9 | 72.7 |
| dense MLP 5120x4096, 1 row | 59.5 | 51.9 |
| head 78592x4096 (half), 5 bpw, 1 row | 1126 | 1160 |
| experts gate+up + down, 8 picks, 1 row | 89.7 + 40.1 (b2 launch) | 236 + 59 (A8 batched, 16-row tiles) |

TFQ's claimed 1.56-1.85x for A8 dp4a decode did not show on Ling's shapes: 1.04-1.15x on dense at one row, 1.3x at
four rows, slower on the head, and 2.3x slower on experts (main has no one-row A8 expert kernel). Served: 18.5-19
against 24.2 tok/s. Decode stays A16 by default; `TF_LING_TFQ6_DECODE=a8` keeps windows == one row.

## The one-row gate/up launch (item 4)

Gate and up now run as separate blocks (grid 5 x 8 x 2 at the 640-wide half, 80 blocks instead of 40) and a 32-thread
kernel applies the output rotation, S_v and SwiGLU. Same per-lane `fmaf` order: bit-equal (above). Kernel: 129.4 us
(s0) -> 89.7 us a layer. Served plain decode 22.8 -> 24.2 tok/s (about 2.5 ms of 44 ms a token). The expected 4 ms
needs split K or a fused down; both change bits.

## Unverified / open

- No full-model A16-vs-A8 comparison against the FP8 source (the pack's own error is unmeasured).
- Decode `a8` drafted == plain checked through ling-tp windows and 4 served prompts only.
- `TF_LING_YARN` and `TF_LING_KV_SPLIT` (from the 1M port) are read but not registered in the environment rules;
  `tools/zig/env_names.py` flags both.
- Prompt speed at 56K falls to 286 tok/s: attention and KDA at depth, not the projections; not profiled.
