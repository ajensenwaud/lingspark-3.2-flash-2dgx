# Speed claim review: REFUTED

**Claim as stated:** SHAPE=8x128k ships with the drafter on, as the faster setting for several streams.

**Claim restated so it can fail:** Build ling32-graphs with the release several-stream settings, 8-slot serve at 131,072, short prompts, 512 tokens greedy: drafted total tok/s >= plain at 1, 2, 4, 6 and 8 streams, with drafted == plain.

**Verdict:** REFUTED, for the restated claim only.

**Reviewer built the change:** no. **Paper-only review:** yes.

## Arms

| Field | Base | Candidate |
|---|---|---|
| engine | ling32-graphs binary 4333255901a0 | ling32-graphs binary 4333255901a0 |
| pack | Ling-3.2-flash-TFQ6-xt-mtpft | Ling-3.2-flash-TFQ6-xt-mtpft |
| flags | all arm, plain requests | all arm, MTP 2 drafts, TF_LING_MTP_DRAFTS_BUSY=4 |
| prompts | multi_probe.py, 8 prompts | multi_probe.py, 8 prompts |
| sampling | temperature 0 | temperature 0 |

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Restate the claim so it can fail | pass | Restated from m5-graphs.md:95-108. |
| 2 | The two arms are what they say | pass | Same serve and probe for both arms (results/m5/served-summary.txt:19-30). |
| 3 | The change ran in a real request at the claimed sizes | pass | Drafted rows show drafted/accepted counters, plain rows show 0 (results/m5/served-summary.txt:29-30). |
| 4 | Output unchanged, with a control that can fail | pass | GATE drafted == plain solo: PASS and concurrent == solo: PASS for the all arm (results/m5/served-summary.txt). |
| 5 | Noise: base against base | not run | Each stream count ran once per arm. |
| 6 | The gap: mirrored order, every round | fail | 8 streams: drafted 64.3 against plain 68.7 tok/s, 6% slower (m5-graphs.md:104,108). 8 x 128K on build ling32-keep: drafted 46.7 against plain 49.98 (results/m2/keep-summary.txt:7,10). |
| 7 | Cells the builder skipped | fail | Neither the shipped image nor the shipped 8x128k settings (graphs plus kept rows) has a several-stream speed run; the two runs that exist both show drafting behind plain at 8 streams. |
| 8 | Mechanism: tokens kept per pass x passes per second | pass | m5-graphs.md:62-63 and :87-89: an extra drafted row costs about 8 ms of kernels a rank at 8 streams, more than the kept drafts pay back. |
| 9 | Record and provenance | pass | m5-graphs.md estimated table (:57-60) is labelled an estimate; the served table (:98-104) supersedes it. |
| 10 | Scope: strike wider claims | pass | README keeps drafting on in 8x128k but states the 6-7% loss as a limit; nothing claims a several-stream drafter gain. |

## Failed checks

- The gap: mirrored order, every round: 8 streams: drafted 64.3 against plain 68.7 tok/s, 6% slower (m5-graphs.md:104,108). 8 x 128K on build ling32-keep: drafted 46.7 against plain 49.98 (results/m2/keep-summary.txt:7,10).
- Cells the builder skipped: Neither the shipped image nor the shipped 8x128k settings (graphs plus kept rows) has a several-stream speed run; the two runs that exist both show drafting behind plain at 8 streams.

## Missing evidence

Smallest run that supplies each piece:

- Noise: base against base: A second all-arm serve at 8 streams, plain only.

## Struck claims

- Drafting on is the faster default at eight streams.
