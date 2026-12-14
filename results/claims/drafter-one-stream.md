# Speed claim review: NOT PROVEN

**Claim as stated:** README and release notes: with the drafter, one stream decodes at 42.8 tok/s against 25.7 plain on the shipped recipe at the 1M window.

**Claim restated so it can fail:** SHAPE=1m, one stream, greedy, 6 fixed short prompts, 512-token replies, shipped image and pack: MTP_DRAFTS=2 decodes at least 60% faster than plain, and every drafted reply equals its plain twin.

**Verdict:** NOT PROVEN, for the restated claim only.

**Reviewer built the change:** no. **Paper-only review:** yes.

## Arms

| Field | Base | Candidate |
|---|---|---|
| engine | image lingspark32:401e05f0379f-video (tree 401e05f0379f) | image lingspark32:401e05f0379f-video (tree 401e05f0379f) |
| pack | Ling-3.2-flash-TFQ6-xt-mtpft (local copy; Hub revision not pinned) | Ling-3.2-flash-TFQ6-xt-mtpft (local copy; Hub revision not pinned) |
| flags | plain requests (no drafts) | MTP_DRAFTS=2, release defaults |
| prompts | G7 short battery, 6 fixed prompts, 512 tokens | G7 short battery, 6 fixed prompts, 512 tokens |
| sampling | temperature 0 | temperature 0 |

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Restate the claim so it can fail | pass | Restated from results/gate/summary.txt:3 (streams, sampling, prompts, reply length, window, drafted == plain). |
| 2 | The two arms are what they say | pass | Both arms are the same G7 serve (results/g7-release-gate.md:3-4): one image, one pack, one prompt set; only drafting differs per request. |
| 3 | The change ran in a real request at the claimed sizes | not run | results/gate/summary.txt holds no draft counters. The same probe on build ling32-graphs shows drafted/accepted counters moving (results/m5/served-summary.txt:22), not on the shipped image. |
| 4 | Output unchanged, with a control that can fail | not run | drafted == plain 6/6 (results/gate/summary.txt:3), but no control that shows the comparison can fail. |
| 5 | Noise: base against base | not run | Builder evidence only, not a reviewer run: Plain one-stream reads 25.69-26.22 tok/s over six fresh serves of the same patch series and probe (gate/summary.txt:3, m5/served-summary.txt x1 plain rows, m2/keep-summary.txt x1 plain): about 2%. s7-overall.md:17 gives 3-5% between runs. |
| 6 | The gap: mirrored order, every round | not run | Builder evidence only, not a reviewer run: Drafted beats plain by 64-67% in every one-stream run: 42.82/25.69 (G7), 42.32-43.05 vs 26.00-26.22 (m5, four arms), 42.77/26.02 (m2 keep). Far above the noise band. Mirrored order was not used. |
| 7 | Cells the builder skipped | pass | Every other one-stream cell is faster drafted: sampled 39.2 (s8-mtpft.md:102), 128K 35.9 vs 23.7 and 256K 28.3 vs 22.1 (s8-mtpft.md:104-107). Cold start: G7 ran right after start.sh. The several-stream cells belong to SHAPE=8x128k and are reviewed separately below. |
| 8 | Mechanism: tokens kept per pass x passes per second | pass | Plain rounds keep 1 token; drafted rounds keep about 2.3 tokens a round (d2-third-draft.md:19, served 2.27) at about 55 ms a round (d2-third-draft.md:20): 2.27/0.055 = 41 tok/s, in line with 42.8. |
| 9 | Record and provenance | pass | Earlier records: s7-overall.md:10 (41.04 drafted, 25.99 plain, before the fine-tuned layer), s8-mtpft.md:101 (41.3). No borrowed code in the drafter path beyond the TensorFold patch series (Apache-2.0). |
| 10 | Scope: strike wider claims | pass | Struck: any reading that the drafter is faster at eight streams; the README states the opposite. 524K and 900K decode figures carry no plain twin, so they are not drafter claims. |

## Missing evidence

Smallest run that supplies each piece:

- The change ran in a real request at the claimed sizes: One drafted G7 request on the shipped image with its done line or /health draft counters saved.
- Output unchanged, with a control that can fail: Two sampled requests with different seeds on the shipped serve, showing different reply hashes.
- Noise: base against base: Two plain G7 batteries on the shipped image in fresh serves.
- The gap: mirrored order, every round: Mirrored base, candidate, candidate, base rounds of the G7 battery on the shipped image, fresh serve per round.

## Struck claims

- The drafter is faster with eight streams decoding at once.
