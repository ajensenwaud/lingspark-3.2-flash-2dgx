# PRs 9-11 on two GB10s, 15 December

Heads: 9 `ac5ac12d0`, 10 `eee63fef6`, 11 `552ef6737`, built in Docker on gx10 (`qwen4spark-zig:0.17.0`, sm_121) and
copied to gx11 with matching file hashes. Pack: `Ling-3.2-flash-TFQ6-xt-mtpft`. Rank 0 gx10, rank 1 gx11.
Script: `tools/upstream/pr7-11-tp2-gx10.sh` (run as `~/up-tp2/run.sh`). Logs `tp2_<head>_w<window>*.log`, where
`tf` is 11.

## ling-tp at TP=2

`ling-tp /model OUT --steps 64 --seed 7 --window 1|4`: a 40-id prompt, then 64 greedy rows. All six runs pass, rank 1
follows to the end. The six saved files (65 rows of tokens and bf16 logits, vocab 157,184) are byte-identical:
sha256 `b2ddbc8737962162` (`tp2_bins.sha256`). So on every head a window of four rows keeps the same token and the
same logits bytes as plain decode on all 65 rows, and 9, 10 and 11 agree with each other.

| Head | Window 1 digest | Window 4 digest | Tokens sha (65 rows) |
| --- | --- | --- | --- |
| 9 | `67101b8d241e7e78` | `66664e4e698d7a31` | `a8f99975cee00f54` |
| 10 | `67101b8d241e7e78` | `66664e4e698d7a31` | `a8f99975cee00f54` |
| 11 | `67101b8d241e7e78` | `66664e4e698d7a31` | `a8f99975cee00f54` |

The window digest also hashes the made-up draft rows, so it differs between windows of 1 and 4 by design. The
random 40-id prompt makes greedy decode repeat one token (18556); the logits comparison is the stronger check.
Each run took about 240 s, nearly all of it loading.

## PR 10's contracts on gx10

- `tfq6-rows-contract`: 2 kernels pass gates 1-4, 0 fail; the planted control is red.
- `tfq6-expert-rows`: 56 of 56 cases equal the one-row launches; 2 controls red as planted.
- `moe-glue`: pass; picks exact, every row count's bits equal.

## 11 served at TP=2

`serve4.sh` with `W=~/up-tp2`, context 32,768, one stream; `mtp_probe.py`, six short prompts, greedy, thinking off,
512 tokens, `ignore_eos`. Arm "mtp" drafts as the server is set; arm "plain" sends `"draft": false`.

| Server | Arm | Decode tok/s, mean (range) | Drafted | Accepted | Tokens a round |
| --- | --- | --- | --- | --- | --- |
| `--mtp-drafts 2` | mtp | 43.64 (40.39-47.24) | 2,806 | 1,799 (64.1%) | 2.42 |
| `--mtp-drafts 2` | plain | 26.18 (25.99-26.35) | 0 | 0 | 1.00 |
| `--mtp-drafts 0` | mtp | 26.93 (25.82-31.37) | 360 | 153 (42.5%) | 1.05 |
| `--mtp-drafts 0` | plain | 26.14 (25.86-26.27) | 0 | 0 | 1.00 |

Every reply's sha256 is the same in all four rows of the table for each prompt (six of six "arms equal: PASS" on
both servers, and the same six shas across the two servers). With `--mtp-drafts 0` the server still drafts from
copies of the context, which is the 360 drafted tokens there. Load took 236 s; 24 GiB (gx10) and 19 GiB (gx11) of
memory stayed free after load.
