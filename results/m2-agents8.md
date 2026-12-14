# M2: eight agents at 128K (14 Dec)

The 8 x 128K run on 14 Dec (`results/agent/a8.txt`) read all eight prompts, but it was not usable for agents. Five of
eight conversations re-read their whole prompt on the next turn, the other seven streams decoded at 1-3 tok/s while
one prompt was read. This round finds the cause of both and fixes each behind a setting. Drafting stays on for every
stream: a separate worker is making drafting cheaper at eight streams. Nothing here has been served yet; the two-node
run that measures it is ready on gx10.

Build: `/home/aj/code/tf-ling32-multi`, branch `ling32-multi`, one commit on `b262012fe`: `46fe09776` ling: keep a
stream's cache rows in its slot under TF_LING_KEEP_ROWS. The second fix is an existing serve flag.

Built on nv01 in Docker; `zig build test-ling test-ling-host test-environment-host` passes. The binary is at
`gx10:~/ling32-m2/tf/zig-out/native/bin/tensorfold-native`; the run script copies it to gx11.

## Kept prompts that did not survive

**Cause.** The prompt cache was too small for eight copies of a 128K state, and each copy duplicated rows the stream's
own slot already held. From the rank 0 log of that run (`gx10:~/ling32-prefill/a8-r0.log`):

- The serve gave the prompt cache 5.4 GiB (5,530 MiB), what was left after eight 1.04 GiB slots.
- A kept state at ~130K took 859 MiB: about 130 MiB of KDA state (the linear-attention layers' fixed-size state) and
  the held row, and about 730 MiB of MLA rows below its position. Those rows are a copy of the slot's own cache.
- Eight such states need 6.7 GiB. After the fill round the cache held seven long states and was full (5,524 MiB).
- At the next round, admitting a request reserves room for the state it will keep at its end, and that evicted four
  other conversations' states at once (evicted 1 -> 5, 8 states -> 4). Those streams then read 130K afresh.
- Slot choice was not the cause. A new stream takes the lowest free slot, but in this mode a restore copies the whole
  state into whichever slot it gets, so any slot works.

**Fix, `TF_LING_KEEP_ROWS=slot` (default `copy`).**

- A kept state copies only its KDA part and held row, about 130 MiB at any depth. Its MLA and MTP cache rows stay in
  the slot it was kept from.
- A returning stream gets back the slot that holds its rows when that slot is free. A new conversation takes a free
  slot whose rows no kept state needs, else the one taken longest ago, so it displaces the oldest conversation.
- A state is marked stale as soon as its slot is written below its position: a prompt pass starting lower, or a restore
  from another slot. The server then reads that prompt afresh, as on a cache miss. A restore into another slot copies
  the rows across first, a device copy of about 0.7 GiB at 128K.
- The rows a slot keeps are the same bytes the copy held, so a resumed prompt gives the same reply as before. The run
  checks this against the base arm, where five of the eight prompts are read afresh.
- Memory does not grow, since the slots already hold the rows. Eight 128K conversations with a few kept states each
  need 1-2 GiB of the 5.4 GiB cache instead of 6.7 GiB.

## Decode while a long prompt is read

**Measured.** The serve reads a prompt in chunks of 1,024 rows (`prompts in passes of up to 1024 rows` at start-up).
In the fill round, with nothing decoding, eight ~130K prompts took 2,445 s, which is 426 tok/s or 2.4 s a chunk
averaged over depths 0-130K. From the prompt cost fit in `results/s9-prefill.md`, a chunk near 128K costs about
3.4 s (estimate). The lane host already runs other streams' rounds between chunks, under a decode share: the engine
default gives decode 25% of the time, and only while a prompt has more than 32,768 rows left. Streams decoding beside
the reads ran at 0.9-1.1 tok/s.

**Choice.** Serve with `--decode-share 0.5`, the lane host's existing flag. After each chunk the decoding streams get as
much time as the chunk took, for every long prompt, so they keep about half their rate. Chunks stay at 1,024 rows, so
prompt bits do not change and concurrent == solo still holds. The cost is the new prompt's read: about twice as long
while other streams decode (estimate: ~300 s -> ~600 s at 128K), and decoders pause for one chunk (2-3.5 s) at a time.

Smaller chunks were not built. Ling's prompt pass is not chunk-invariant, so a smaller chunk changes a prompt's bits,
and each chunk repeats work over all earlier keys (the MLA key rebuild), so smaller chunks read prompts more slowly.

## The two-node run, ready on gx10

`gx10:~/ling32-m2/a8run.sh` (copy in `tools/agent/a8run.sh`) serves this build twice through `ldeep2.sh` (both GPU
locks, the memory guard) at `--context 131072 --parallel 8` with the release settings and the mtpft pack:

- **Base.** `TF_LING_KEEP_ROWS=copy` and the default decode share: the 14 Dec setting.
- **New.** `TF_LING_KEEP_ROWS=slot` and `--decode-share 0.5`. Drafting is on for every stream in both arms.

`lc8.py` runs on each with one fixed nonce, so replies compare across arms. Rounds: fill, plain, drafted, then a read
round, where streams 1-7 repeat their drafted requests and stream 0 sends a new 128K document. It reports per-stream
ttft, how many kept prompts were reused, decode rates beside the read against the drafted round, total tok/s,
drafted == plain, read == drafted and the memory low point. Then `multi_probe.py` runs at 1, 2, 4, 6 and 8 streams on
the new settings, with the concurrent == solo and drafted == plain gates. About 3.5 h once both GPU locks are free.

```
ssh gx10 'cd ~/ling32-m2 && nohup bash a8run.sh > a8run.log 2>&1 < /dev/null &'
```

Results go to `~/ling32-m2/out/summary.txt`, with `M2-DONE` last.

Pass marks for the new arm: all eight kept prompts reused in the plain and drafted rounds; plain replies equal the
base arm's; streams beside the read at half or more of their drafted-round rate; no guard trip.

## Left

- The served run above.
- Turn both settings on by default if the run passes.
- A state in the cache that went stale stays until the cache evicts it; a lookup that lands on it reads the prompt
  afresh rather than falling back to a shallower state.
- Decoders still pause for a whole chunk at a time. Finer interleaving needs chunk-invariant prompt kernels.

## Served, and why resumed replies changed (14 Dec)

The run above served on 14 Dec, 12:30-15:27 (`results/m2/served-summary.txt`). Speed was fixed: the new arm reused
8 of 8 kept prompts, and streams beside the 128K read decoded at 47% of their drafted rate. But replies resumed from
a kept state differed from the base arm's, where the same prompts were read afresh: 1 of 8 plain replies equal.
`multi_probe.py` failed concurrent == solo at 2, 6 and 8 streams and drafted == plain at 6 and 8. With
`TF_LING_KEEP_ROWS=copy` the same probes passed earlier that day (`results/m1/served/summary.txt`).

**Cause.** When a stream leaves, the engine frees its slot's sequence: the KDA state and every MLA and MTP cache
row. Only slot 0 stays. Under `copy` that is safe, since a kept state holds its own rows. Under `slot` the kept
state needs the rows in that slot, and nothing stopped the free.

- A returning stream got its slot back, but as a new allocation. The rows it read were whatever that memory held:
  often the old bytes, when the allocator handed back the same block, partly overwritten by later allocations.
  So replies stayed close but not equal.
- Slot 0 is never freed, which fits the one plain reply in eight that matched.
- A restore into another slot found no sequence there and failed with `NoKeptState`.
- `multi_probe.py` sends the same prompts at each stream count, so the later counts resume states kept on freed
  slots. That fits the failed gates; the run below checks it.

**Fix.** `ling32-keep`, one commit on `46fe09776`: `d0d6e7cd6` ling: keep a slot made while a kept state needs
its rows.

- A leaving stream's slot stays made while a kept state still needs its rows.
- A slot that is freed marks the states that needed it stale, so they are read afresh, as on a cache miss.
- The stale check runs on every rank's prompt chunk. Rank 1 skipped it before, which did not matter until both
  ranks had to agree on which slots stay.
- Memory does not grow: a slot that stays is one of the `--parallel` slots the serve already budgets.

**Test.** `ling-lanes` gains a kept-rows check. Two states are kept at rows 101 and 263 on slot 2, and that stream
leaves. Two other streams then read another prompt on new slots and decode four rows. Each state resumes on another
slot and on its own. Its first token, last-row logits and sequence must equal a fresh pass's byte for byte. The
test's slot comparison now reads rows at the cache's row size: an 8-bit row is 592 bytes, and it read 1,152 a row.

On nv01, one GPU, layers 0-7 of the TFQ6-xt pack, with the release settings:

| Build | Kept-rows checks | ling-lanes |
|---|---|---|
| `46fe09776` plus the test | 1 of 6 pass: `NoKeptState` on slot 6; on slot 2 the token matched, logits and MLA rows did not | fails |
| `d0d6e7cd6` | 6 of 6 pass | 107 checks pass |

`zig build test-ling test-ling-host test-environment-host` passes.

Ruled out on the way. `--decode-share` changes scheduling, not chunk sizes. MTP rows feed drafts only. KV8 scales
are stored per row. The KV split is off. The held row is copied with the state.

## The two-node run, ready on gx10

`gx10:~/ling32-keep/run.sh` (copy in `tools/m2/keep_run.sh`) serves the `ling32-keep` build (sha256 prefix
`7c7ff9983c785167`, checked on both nodes) with the new arm's settings: `TF_LING_KEEP_ROWS=slot`,
`--decode-share 0.5` and the release settings. It runs `lc8.py` with the m2 nonce and compares every plain,
drafted and read reply with the `copy` base arm in `~/ling32-m2/out/base`. Then it runs `multi_probe.py` at 1, 2,
4, 6 and 8 streams with both gates. Both serves take both GPU locks. About 1.5 h once the locks are free.

```
ssh gx10 'cd ~/ling32-keep && nohup bash run.sh > run.log 2>&1 < /dev/null &'
```

Results go to `~/ling32-keep/out/summary.txt`, with `KEEP-DONE` last. Pass marks: `REPLIES == BASE: PASS`, 8 of 8
kept prompts reused, and both `multi_probe` gates passing.

## Left

- The served run above.
- A slot whose kept states later go stale stays made until a stream takes it and leaves. That costs no memory
  beyond the slots budgeted, but it holds memory the engine could return.

## The fix served on two Sparks (14 Dec 18:05-19:20; results/m2/keep-summary.txt)

Branch ling32-keep (d0d6e7cd66), TF_LING_KEEP_ROWS=slot and --decode-share 0.5 on the release settings:
- 8 x 128K: 8 of 8 kept prompts reused in the plain and drafted rounds; streams beside a new 128K read decode at
  42% of their drafted-round rate; drafted == plain 8/8; AGENTS8 PASS.
- Every plain, drafted and read reply equals the copy arm's (REPLIES == BASE: PASS).
- 1-8 streams: concurrent == solo and drafted == plain PASS.
Kept for the release.
