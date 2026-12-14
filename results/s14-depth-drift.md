# S14: why drafted decode at 128K fell from 35.9 to about 33.5 tok/s

One stream with a 128K prompt decoded at 35.9 tok/s drafted on the old build (ling32-prefill 9d11691da, 14 Dec). The
shipped image (ling32-release 4c4145107b) gives 33.3 at the 1M window and 33.7 at the 262K window. Plain decode is
23.7 in all three. This note reads the three runs' rank-0 serve logs and splits the drop.

## Short answer

- Each round got cheaper on the shipped image, not dearer. The loss is all in tokens a round, which fell from 2.88 to 2.34.
- About three quarters of that loss is copy windows. These are rounds that verify 15 tokens copied from the context.
  The old run had more of them and they kept more tokens.
- The rest is the MTP layer's own acceptance, which fell about 6% in both shipped runs.
- The test cannot yet say whether a setting or the reply text caused it. `lcd.py` puts a fresh random nonce at the
  head of each run's prompt, so each run gets a different reply with the same token count. The old figure is one draw.
- `tools/final/ab128.sh` repeats the test with one fixed nonce across the shipped settings, the old build, and each
  suspect turned off.

## The runs

| | Old build, 262K | Shipped, 1M | Shipped, 262K |
|---|---:|---:|---:|
| Rank-0 log | `~/ling32-prefill/mtpft-r0.log` | `~/ling32-d3/out/d2/r0.log` | `~/ling32-recipe/logs/lingspark32-20261215-023022.log` |
| Prompts, tokens | 131,271 / 131,813 / 131,814 | 131,271 / 131,813 / 131,814 | 124,178 / 124,720 / 124,721 |
| Drafted tok/s, 3 requests together | 35.91 | 33.36 | 33.78 |
| Rounds for 3 x 512 tokens | 533 | 656 | 618 |
| Tokens a round | 2.88 | 2.34 | 2.49 |
| ms a round | 80.2 | 70.2 | 73.6 |
| Verify, 3 rows | 59.2 ms | 58.6 ms | 59.1 ms |
| Verify, 16 rows | 188.4 ms | 164.2 ms | 166.6 ms |
| Draft, depth 2 | 5.13 ms | 5.07 ms | 5.04 ms |
| Copy windows: rounds, tokens | 70, 475 | 44, 214 | 58, 334 |
| MTP windows: tokens a round | 2.29 | 2.16 | 2.15 |
| MTP windows keeping both drafts | 49% | 42% | 41% |

All numbers come from `tools/final/dec.py` on the logs above. The timed verifies and drafts add up to the measured
decode time within 0.2%, so no time hides outside them. The old and 1M runs sent prompts of the same length, but the
plain replies differ (old `d6cf220016f7`, new `35be88d59f10` on the first request), because the nonces differ. The
262K run's prompt is shorter because `--sizes 131072` alone cuts the document at 131,072 x 3.6 characters. The old
and 1M runs used `--sizes 131072,258048`.

## Where the 2.55 tok/s went

From 35.91 to 33.36, for the 1M run:

| Part | tok/s |
|---|---:|
| Fewer tokens a round, priced at the old run's per-call times | -3.60 |
| Cheaper verifies, mostly the 16-row window at 164 against 188 ms | +1.03 |
| Draft cost | -0.02 |
| Time outside verifies and drafts | 0.00 |
| **Total** | **-2.55** |

Fewer tokens a round splits further. Had the 1M run's copy windows yielded what the old run's did, it would have
needed about 561 rounds rather than 656. The other 28 rounds above the old run's 533 come from the lower MTP
acceptance. Copy windows therefore account for roughly three quarters of the loss.

## Suspects

- **Reply text.** Copy windows pay off only when the reply quotes the notes, so their yield follows the text. Their
  share already differs between the two shipped runs: 214 tokens in one and 334 in the other. The old run may simply
  have drawn a reply that quoted more.
- **The one-stream draft path.** MTP acceptance fell by the same amount in both shipped runs, with and without YaRN.
  The release merges that touch drafting are `TF_LING_MULTI=draft` with `TF_LING_MTP_DRAFTS_BUSY=4`, and
  `TF_LING_KEEP_ROWS=slot`, which keeps a cached prompt's MTP rows in its slot. Either could feed the MTP layer
  slightly different rows on a cached 128K prompt.
- **Verify kernels.** `TF_LING_PAIR_ROWS=on` and the shared-round graphs change how windows run. The 16-row window is
  13% faster on the shipped image, likely from the pair kernel. They can only move acceptance through the hidden rows
  the MTP layer reads, so they are unlikely causes.
- **Vision, decode share and YaRN.** Plain decode and the per-call verify times match across all three runs, so
  `--vision` has not changed the attention plan. `--decode-share 0.5` only matters beside a prompt read. YaRN moved
  the mean by 0.4 tok/s between two different prompts.

## The A/B

`gx10:~/ling32-final/ab128.sh` (copy in `tools/final/ab128.sh`) runs the 128K deep test, 3 requests of 512 tokens,
once per arm. It uses the shipped recipe at `CONTEXT=262144 SHAPE=1m` and one fixed nonce, so every arm reads the
same prompt. It waits for VMEM-DONE if `~/ling32-vmem/out` exists, then for both GPU locks before each arm. It writes
`~/ling32-final/ab128/summary.txt` and ends with AB128-DONE. It takes about two hours.

| Arm | What changes |
|---|---|
| ship | The shipped settings |
| oldbuild | The old binary and settings through `~/ling32-prefill/ldeep2.sh`: the 35.9 build |
| oldset | The old build's four settings on the shipped image, without `--vision` or `--decode-share` |
| novision, noshare | `--vision` off, `--decode-share 0.5` off |
| nokeep, nopair, nographs | `TF_LING_KEEP_ROWS`, `TF_LING_PAIR_ROWS`, `TF_LING_MULTI_GRAPHS` off |
| nomulti | `TF_LING_MULTI` and `TF_LING_MTP_DRAFTS_BUSY` off |
| ship2 | The shipped settings again, for the spread between runs |

The overrides go through a copy of the recipe whose `scripts/config.sh` reads `AB_LING_ENV` and `AB_SERVE_FLAGS`
last. The recipe's own config appends the release settings unconditionally.

How to read it:

- If the old build lands near ship on the same prompt, the drop was the reply text, not the build.
- If the old build holds 35.9 and oldset falls to ship, the build is the cause. The single-suspect arms then point
  at the setting that restores tokens a round.
- Arms with equal plain shas produced the same text, so their tokens a round compare directly.

Start: `ssh gx10 'setsid nohup ~/ling32-final/ab128.sh > ~/ling32-final/ab128.out 2>&1 < /dev/null &'`

## A/B served (15 Dec 06:11-08:04; results/s14/ab128-summary.txt)

One fixed prompt (124,172 tokens, same plain sha in every arm), 262K window, 128K deep test, mean of 3 requests,
drafted == plain 3/3 in every arm.

| Arm | Drafted tok/s | ms a round | verify16 ms |
|---|---|---|---|
| ship | 34.62 | 74.2 | 166.4 |
| ship2 (repeat) | 34.58 | 74.3 | 166.0 |
| oldbuild (ling32-prefill binary) | 33.56 | 76.5 | 190.6 |
| oldset (old settings, shipped image) | 33.56 | 76.5 | 191.0 |
| novision / noshare / nokeep / nopair | 34.65-34.69 | 74.0-74.1 | 165-168 |
| nographs | 34.49 | 74.5 | 166.3 |
| nomulti | 32.80 | 78.4 | 191.5 |

No regression: on the same prompt the shipped image is 3% faster than the old build (34.6 against 33.6). The gain is
TF_LING_MULTI=draft making the 16-row copy windows cheaper (166 against 191 ms). The 35.9 on 14 Dec was one draw of
reply text with more copy rounds. Plain is 23.7 in every arm.
