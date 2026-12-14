# Claims review of README.md and docs/RELEASE-NOTES.md (15 Dec)

Paper-only review, run by a session that built none of it: every number in both files traced to a results line,
measured or estimated, and checked against its scope. Nothing was rerun. A script found every number in both files
verbatim in a source file except 29702 (`TP_PORT` + 1, `scripts/config.sh`) and 50.0 (49.98 rounded).

Ten-check reviews of the two drafter claims: `results/claims/drafter-one-stream.md` (NOT PROVEN) and
`results/claims/drafter-8x128k.md` (REFUTED), with their JSON beside them.

## Verdicts

- **Holds.** 42 claims trace to a measured line, with the build, date and settings named in the README.
- **Fixed.** Five claims were wrong in the first draft and are corrected in the committed files (below).
- **Flagged.** Two claims rest on a name or a setting, not a measurement; Anders decides (below).
- **Drafter.** At one stream it is NOT PROVEN only because this review ran nothing; the builder's evidence shows
  +64-67% in every run. At eight streams it is REFUTED: drafting is 6-7% slower, which the README states as a limit.

## Claims

M = measured, C = configuration or code fact, D = derived from a measured number.

| # | Claim | Source | Kind | Verdict |
|---|---|---|---|---|
| 1 | 560B parameters, 25B active, text, pictures and video | checkpoint README.md, Introduction (gx11 ~/models/Ling-3.2-flash) | C | holds |
| 2 | 63 Ling patches | `ls patches-zig` gives 63 files | C | holds |
| 3 | 2.61 bits a weight | scripts/config.sh:38, the pack repo's name only | C | flagged: no results file computes it |
| 4 | Pack about 174 GB | scripts/config.sh:40-41 | C | holds |
| 5 | Base image `qwen4spark-zig:0.17.0` | scripts/config.sh:28 | C | holds |
| 6 | Lowest free memory at 1M 5.4 GiB | results/gate/summary.txt:2 (5,570 MiB) | M | fixed: was 5.6 GiB, copied from g7-release-gate.md:9 |
| 7 | Ports 8888, 29701-29702 | scripts/config.sh `PORT`, `TP_PORT` and its comment | C | holds |
| 8 | Load about 4 minutes | results/recipe/smoke.md:6-7 (245 s, image 93f203a8ceb5) | M | holds, earlier image |
| 9 | `fetch_pack.sh` refuses without `PACK_REV` | scripts/fetch_pack.sh:11 | C | holds |
| 10 | YaRN past 262,144 at `SHAPE=1m` | scripts/config.sh `SHAPE`; g4-1m.md:37 | C | holds |
| 11 | Guard under 4 GiB | scripts/config.sh `GUARD_MIB` | C | holds |
| 12 | Reasoning in `reasoning_content`, `enable_thinking` off switch | agent-serving.md:10-12 | M | holds |
| 13 | Tool calls whole and streamed, thinking on and off | agent-serving.md:30-31,49; gate/summary.txt:1 (72/73) | M | holds |
| 14 | Pictures and video, frames sized as the checkpoint's reader | s12-vision.md:61-62,76-84; fix commit 4c4145107b = config.sh `TF_BRANCH` | M | holds |
| 15 | Short, 1M window, shipped image: 25.7 plain, 42.8 drafted (40.1-46.1), 6 prompts | gate/summary.txt:3; g7-release-gate.md:10 | M | holds |
| 16 | Short greedy 26.1 / 41.3, `ling32-prefill` | s8-mtpft.md:97,101,107 | M | holds |
| 17 | Short sampled 39.2 drafted at temperature 1.0, top-k 20, top-p 0.95 | s8-mtpft.md:102; sampling from d2-third-draft.md:7-11 | M | holds; plain not recorded, cell left empty |
| 18 | 128K: 23.7 / 35.9, read 317 s (414 tok/s) | s8-mtpft.md:104,107; g4/deep-mtpft.txt:2,6 | M | holds |
| 19 | 256K: 22.1 / 28.3, next 126K in 422 s (299 tok/s) | s8-mtpft.md:105,107; g4/deep-mtpft.txt:8,12 | M | holds |
| 20 | Depth rows from a 262,144-token serve | s7-overall.md:4; tools/g4/ldeep.sh default | C | holds, inferred: deep-mtpft.txt does not print it |
| 21 | 524K cold read 2,028 s (258 tok/s), decode 18.9 | g4-1m.md:265; g4/onem-final.txt:3 | M | holds; drafted or plain is not recorded, so unlabelled |
| 22 | 900K: next 376K in 2,721 s (138 tok/s), decode 15.9 | g4-1m.md:266; g4/onem-final.txt:5 | M | holds |
| 23 | Follow-up at 900K: 8.8 s, 15.5 tok/s | g4-1m.md:267; g4/onem-final.txt:7 | M | holds |
| 24 | Needle in the middle found, second fact found | g4/onem-final.txt:1,6-7; g4-1m.md:75-76 | M | holds |
| 25 | 4.6K: 9.3 s (498); 34K: 72.0 s (478), pack before the MTP fine-tune | s9-prefill.md:117-122 | M | fixed: first draft said "the first TFQ6 pack"; it is xt |
| 26 | Several streams 1-8, plain and drafted totals | m5-graphs.md:95-106 (all arm); m5/served-summary.txt:19-30 | M | holds, build `ling32-graphs` |
| 27 | 8 x 130K: eight prompts read in 2,458 s | m2/keep-summary.txt:5 | M | holds |
| 28 | 8 x 130K: 50.0 plain, 46.7 drafted in total | m2/keep-summary.txt:7,10 (49.98, 46.7) | M | holds |
| 29 | 8 of 8 kept prompts reused | m2/keep-summary.txt:9,12; m2-agents8.md:161 | M | holds |
| 30 | New 130K prompt beside seven: 394 s (330 tok/s), the seven at 3.0 tok/s | m2/keep-summary.txt:13,21 | M | holds |
| 31 | `ling32-keep` settings line | m2-agents8.md:160 | C | fixed: first draft said "without CUDA graphs", which no file states |
| 32 | GSM8K 485/500, 97.0%, +-1.5, shipped image, 1M window | gate/summary.txt:4; g7-release-gate.md:11,13 | M | holds |
| 33 | LingSpark 3.1 GSM8K 488 (97.6%) at 64K, same items | ~/projects/lingspark-2dgx/README.md quality table; g7-release-gate.md:11,13 | M | holds |
| 34 | KL 0.161 / 0.065, top-1 88.6% / 92.8%, perplexity +6.8% / +1.4%, 100 / 24 rows, 13 Dec | q1-quality.md:13-14,80-88 | M | fixed: date was 11-13 Dec; the xt numbers are 13 Dec |
| 35 | The KL scores do not read the fine-tuned MTP layer | s8-mtpft.md:87-95 (all other files hard-linked from xt) | C | holds |
| 36 | Limits: only the first speed table and GSM8K ran on the shipped image | this review, rows 15-34 | D | fixed: first draft also named the KL table |
| 37 | Drafting slower at eight streams: 6% short, 7% at 128K | m5-graphs.md:104,108; m2/keep-summary.txt:7,10 (-6.6%) | D | holds |
| 38 | Cold 524K takes 34 minutes | 2,028 s, row 21 | D | holds |
| 39 | Seven conversations drop to 42% beside a 128K read | m2/keep-summary.txt:21; m2-agents8.md:161-162 | M | holds |
| 40 | Video resize uses torch's antialiased bicubic, checkpoint uses OpenCV's | s12-vision.md:72-74 | C | holds |
| 41 | OmniDocBench and video QA agreement not measured | s12-vision.md:84-85 | C | holds |
| 42 | Third draft a round not served | d2-third-draft.md:12-13,53-67 | C | holds |
| 43 | Identical requests get identical tool-call ids | gate/summary.txt:1; agent-serving.md:49-51 | M | holds |
| 44 | Model MIT | checkpoint README.md front matter `license: mit`; no LICENSE file in the checkpoint folder | C | holds |
| 45 | Pack under MIT | inherits the model's licence | C | flagged: the Hub card should say so |
| 46 | `patches-zig/` Apache-2.0 | TensorFold LICENSE (Apache 2.0) in the ling32-release tree | C | holds |
| 47 | FFmpeg 9.0.2, no GPL parts, LGPL 2.1 or later | NOTICE:3-4; docker/Dockerfile.build:4 | C | holds |
| 48 | Release notes pins: TensorFold commit, tree, branch, image | scripts/config.sh:21-23,29 | C | holds |
| 49 | Release notes: pictures and video match the processor's token counts, drafted == plain | s12-vision.md:78-82 | M | holds |

## Left out on purpose

- s9-prefill.md:76-83 and m5-graphs.md:51-60 are estimates; the README uses the served tables that replaced them.
- s7-overall.md and the 10-12 Dec rows of g4-1m.md ran on older builds or packs, and the 10 Dec 1M ladder had other
  jobs on the head.
- d2-third-draft.md:9-11 says its third-draft prediction "matches" 42.8 against 41.3 tok/s. Both are two-draft
  runs on different builds, so they say nothing about a third draft.

## Found in the results files

- g7-release-gate.md:9 gives memory in GB labelled GiB: 5,570 MiB is 5.4 GiB, not 5.6. Its other three figures read
  9.0, 11.3 and 7.2 GiB, not 9.3, 11.6 and 7.4.
- No several-stream speed run exists on the shipped image or with its full several-stream settings (graphs and kept
  rows together). G7 only checked that eight agents at once pass.
