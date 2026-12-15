# PR 14 with each stream's own pricing, TP=2 on gx10 and gx11

PR 14 (`up-ling-14` at `a1a3c4c4a9`) no longer caps a round of four or more streams at one draft a stream. Ling now
turns on the round loop's `plain_guard`: every stream's draft depth comes from its own timed rounds, and a shared
round of N streams weighs drafting against its measured plain round, so it runs no drafts when the extra verify rows
cost more than they earn. The change is one commit on top of the old 14 that also removes the core `busy_streams` cap. Host test: `ling/lanes.zig`, "a shared round drafts
where the streams' own timed rows pay, and none where a busy round's rows cost more".

Built on gx10 in Docker under gx10's GPU lock (13 and 14 side by side), `zig-out` copied to gx11 with sha256 checks.
Pack `Ling-3.2-flash-TFQ6-xt-mtpft`, two MTP drafts. Script `tools/upstream/p14-tp2-gx10.sh` (gx10:~/up-tp2/p14),
serve script `tools/upstream/serve-p14.sh`.

- 23:56:45 builds in 733 s
- 23:56:49 gx11 hash check 14 OK, 22 files; native 174147634152eaf5
- 23:56:52 gx11 hash check 13 OK, 22 files; native 18e63b855429f47f

## Several streams

`multi_probe.py`, `--parallel 8 --context 129024 --decode-share 0.5 --mtp-drafts 2`, 512 tokens, total tok/s:

| Streams | Plain | Drafted | Drafted vs plain | Old 14 plain / drafted |
| --- | --- | --- | --- | --- |




Drafted is at least plain at every count: NO.

## Perf receipt, base 13, head 14

`tools/perf_receipt.py run` through `tp2-wrap.sh` launchers (as `receipts-gx10.sh`), `--draft --check-draft`, 32K
context. Receipt hash ``.

Ran on 13 `68fd300e5bc944de0c9bbd05dda4bd1829ce8222` (base) and 14 `c5ed43b7288c82cd65fbb0f49b5ba7744fb2d0ae` (head); the branch now carries the change as one commit, `a1a3c4c4a9` on the old 14 `89c370f6e3`, with the same tree. 12-17 will move under it: PR 12's default path is not bit-exact with PR 11 (0/16 token shas), so its tensor-core prompt kernel goes behind a default-off switch and 13-17 are re-cut. Drafted vs plain and concurrent vs solo stay valid, since both arms share PR 12's code; the receipt holds only for the heads it names.

```
### Performance Receipt (`04cb51c1c3003ab8`)
- Claim: On two GB10s at TP=2, drafting in every stream of a shared round decodes at least as fast as #13 with identical tokens.
- Base `68fd300e5bc9` vs Head `c5ed43b7288c` | Chip: `gb10` (`linux/aarch64`) | Checkpoint: `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0`
- Speedup: **+2.01%** (`39.663 -> 40.46 tok/s`, base-vs-base noise `2.61%`, order `base,head,head,base`)
- Exactness hash: `d99ae9e6171cf8f2956ea720fb6f5b477dc568d02f904a873daa2a5edfacfc5f` | Receipt hash: `04cb51c1c3003ab8d32a8764d44ba71064848a82fd9599c3eef76b6a7b8bc4bb`
```

`verify --expect-base` 13's head (`verify.txt`):

```
== verify --expect-base 68fd300e5bc944de0c9bbd05dda4bd1829ce8222
FAIL perf-receipt (1 error(s))
rc=1
== verify --expect-base 68fd300e5bc944de0c9bbd05dda4bd1829ce8222 --allow-no-speedup
PASS perf-receipt 04cb51c1c3003ab8 (golden=no, signed=no)
rc=0
```

## Host checks on nv01 (14-17)

```
pending: nv01:~/up-ling/c9/c9.sh waits for C8-DONE, then writes check-c9.log
```
