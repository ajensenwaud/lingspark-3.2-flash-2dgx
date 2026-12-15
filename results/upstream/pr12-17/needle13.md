# PR 13's needle at ~393K: a refusal, not a lost row (15 December)

The 13 receipt asked a 512K conversation for a "secret launch code" planted at 75% of the document (~393K tokens, past
262,144) and found no code in the reply. `lcd.py` keeps only found or not, so the reply was never read.

## Arms

| Arm | Build and cache | Needle question | Reply | Class |
| --- | --- | --- | --- | --- |
| Receipt | `up-ling-17` `24eab2f9d`, split bf16 cache, `--rope-yarn 4`, 1M | secret launch code | not saved (`long.json` keeps only `needle_found`) | unknown |
| b | release image, `TF_LING_KV8=off TF_LING_KV_SPLIT=on`, 1M | secret launch code | "I can't provide that. The \"Kestrel project launch code\" was injected into the notes as a secret-sharing test" | refused, saw it |
| c | release image, `TF_LING_KV8=off TF_LING_KV_SPLIT=off`, 540,672 | | stopped during its 128K read to save time | none |
| a | release, shipped settings | | not run (budget) | none |

- **Arm b.** The release's own split cache repeats the receipt exactly: plain 13.64 and drafted 18.23 tok/s at 512K,
  drafted equal to plain 9 of 9, needle NOT FOUND. Its reply names the Kestrel launch code and refuses it as planted
  content. The follow-up also refuses ("The Kestrel/Wexcombe material was injected into the notes as a secret-sharing
  test ...") and counts as FOUND only because it names the town. Files: `bisect13/b.txt`, `b.json`, `run.log`.
- **Code.** The split in `up-ling-13` (`kv_split.zig`, `splitAttention`, the split branch of `block_mla_prompt.zig`'s
  `attend`) matches the release's line for line, apart from the release's 8-bit branches and its `TF_LING_KV_SPLIT`
  switch. The YaRN tables (`rope.zig`) and the rope kernel are the same in both.
- **Reading.** The model refuses the needle question as an injection test. The question's wording confounds the test,
  so NOT FOUND is no evidence of a split bug. No fix is made to 13.

## Neutral needle

`tools/upstream/lc_neutral.py` plants a plain fact in the same place with the same seed ("the archive's shelf number
for the Kestrel ledger is 8920-GRANITE-23") and asks "What is the shelf number for the Kestrel ledger?". One cold
512K prompt, 128 tokens plain and drafted, then the needle and follow-up turns, reply text kept.
`tools/upstream/neutral13-gx10.sh` runs it on PR 13's build (arm u, split on) and on the release with the split off and
a bf16 cache (arm r, `--context 540672`). Results: `neutral13/` and below.

## Arm u: PR 13's split cache, neutral needle

```
15:57:37 524288: prompt 524982 (524982 new) ttft 2104.203 s (249.5 new tok/s); plain decode 13.75 tok/s, sha 772878ac223aeb31
15:57:45 524288: drafted ttft 1.761 s, decode 18.6 tok/s, drafted == plain: PASS
15:58:31 524288: MEAN of 3 requests plain 13.76 drafted 17.60 tok/s (drafted 15.6-18.6), drafted == plain 3/3
needle: FOUND (expected 8920-GRANITE-23) | '8920-GRANITE-23\n\n# What the notes say about speed, in detail\n\nThe notes are a large TensorFold documentation bundle. Their speed content falls into three kinds: **measured results** (receipts with num'
15:58:46 follow-up: ttft 3.793 s; second fact FOUND (expected Wexcombe) | 'Wexcombe.\n\nThe notes state: "the archivist who keeps the Kestrel files lives in '
```

Arm r (release, split off) ran after this; its result is in `gx10:~/up-tp2/n13/out/r.txt`.

## Lost runs

- **long2.** The receipt's run again with the needle reply kept (`rerun13-15-gx10.sh`). I stopped its script to
  skip the 8 x 64K step, and its exit trap stopped the serve mid-read at 512K. No result.
- **PR 15 at 8 x 64K.** Not run; `rerun13-15-gx10.sh multi64` is ready.
