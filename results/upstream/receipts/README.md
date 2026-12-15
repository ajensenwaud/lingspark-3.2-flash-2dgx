# CONTRIBUTING receipts for Ling PRs 10-12, two GB10s

Run 15 December on gx10 (rank 0) and gx11 (rank 1), both idle. Pack `Ling-3.2-flash-TFQ6-xt-mtpft` =
`ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0`. Script:
`tools/upstream/receipts-gx10.sh` (run as `gx10:~/up-tp2/rc/receipts.sh`), launcher `tools/upstream/tp2-wrap.sh`,
collector `tools/upstream/receipts_collect.py`. Raw logs and JSON in `run/`; `summary.txt` is the collector's digest.

## Builds

One build per head in Docker (`qwen4spark-zig:0.17.0`, sm_121) under gx10's GPU lock, `zig-out` copied to gx11 and
its 22 files matched by sha256 (`run/zig-out-<pr>.sha256`).

| PR | Head | Build | `tensorfold-native` sha256 |
| --- | --- | --- | --- |
| 9 | `6593fe8feb` | 599 s | `3177d179b8db049c` |
| 10 | `66f3747a93` | 611 s | `82009c75473027e5` |
| 11 | `2d6f60bd86` | 582 s | `0d6e800663fe2301` |
| 12 | `37b8b4146f` | 641 s | `13c975b63bcfad3e` |

## How `perf_receipt.py` ran at TP=2

The tool launches `BIN serve MODEL --host 127.0.0.1 --port P --prompt-cache-gib 0 ARGS` itself, one process, so it
cannot start a two-node pair. `--base-bin` and `--head-bin` were small launchers (`run/../bin/w<pr>.sh` on gx10) that
exec `tp2-wrap.sh`: rank 0 here and rank 1 on gx11 over ssh, as `serve4.sh` does, each holding its node's GPU lock,
and both removed on SIGTERM. The tool itself is origin/main's (`feb7605767`), unchanged: warm-up, planted control,
ABBA rounds and hashing as written. A TP=2 load took about 4 minutes, inside its 300 s health wait, so the fallback
copy with a longer wait was never used.

- Serve args for both arms: `--name ling --context 32768 --max-tokens 16384`; requests `--draft --check-draft`.
- PR 12's head arm sets `TF_LING_MLA_K16W=1` in its launcher (the tool has no per-arm env).
- The receipt's `base_binary_sha256`/`head_binary_sha256` hash the launchers; each launcher names its binary's
  sha256 in its second line (`run/binaries.sha256` has both).
- Ling refuses `logprobs` on these heads ("logprobs are not supported by this model or backend"), so
  `logprobs_long` is skipped on both arms, the skip the tool allows.
- `--chip gb10`; the claim says two GB10s at TP=2.

`verify --expect-base "$(git merge-base origin/main HEAD)"` fails on every stacked PR: the merge base is #2340's
base `f1c412de24ed`, while the receipt's base is the parent PR's head. Verify against the parent's head is the check
that means something here; `verify.txt` in each folder has all three runs.

## PR 10: a verify window reads each TFQ6 matrix once (base #9)

Receipt `43e129c7127ddb88`, `ling-pr10-verify-window/perf-receipt.json`.

- **Decode.** 22.89 -> 27.78 tok/s, **+21.3%**; rounds b 22.87, h 27.78, h 27.77, b 22.91; base noise 0.19%.
- **Tokens.** All 4 scored prompts equal base and head; drafted equals plain on the head; the control diverged.
- **Verify.** Against the parent head: PASS. As CONTRIBUTING writes it: FAIL, stale base only.

## PR 11: the MTP drafter (base #10)

Receipt `db3b76fd3549cb23`, `ling-pr11-mtp-drafter/perf-receipt.json`.

- **Decode.** 27.76 -> 42.50 tok/s, **+53.1%**; rounds b 27.77, h 42.47, h 42.53, b 27.75; base noise 0.06%.
- **Tokens.** All 4 scored prompts equal base and head, with the same exactness hash as PR 10's receipt
  (`078715e30b88`); drafted equals plain on the head; the control diverged.
- **Verify.** Against the parent head: PASS. As CONTRIBUTING writes it: FAIL, stale base only.

## PR 12 and the opt-in

Pending when this was written; `receipts_collect.py` fills `summary.txt`, the receipt folders and `verify.txt` when
`receipts.log` reaches `RC-DONE`.

- **PR 11** (base #10, MTP drafter) and **PR 12 with `TF_LING_MLA_K16W=1`** (base #11): same method as PR 10.
- **Opt-in, alternating arms** at `--context 262144`: PR 11, PR 12 unset, PR 12 `K16W=1`, PR 12 unset. Each arm:
  `bench_concurrent.py --alone --serial` (token hashes, drafted against `"draft": false`) and `lc.py short` (8
  prompts, 256 tokens, plain and drafted). PR 12 arms add `lc.py deep` at 128K (plain and drafted, three requests).
- **Default path.** PR 12 unset against PR 11 on the same prompts: `bench_concurrent` token_sha256 and `lc.py short`
  shas.
- **Cold prompt read.** `bench_cache.py --require-cold` on 32,768 ids of TensorFold's own docs (`run/p32k.json`), first
  request's `ttft_s`, PR 11 against PR 12 (its `tf_ling_kvb` prompt kernel).
- **Quality.** `docs/quality-receipts.md` needs a server that advertises `logprobs` and `prompt_logprobs`; Ling on
  these heads refuses both, so `tools/quality_receipt` stops at its capability check (`run/q/*.log`). What stands in:
  greedy token agreement between the arms on the same prompts and the 128K needle.
