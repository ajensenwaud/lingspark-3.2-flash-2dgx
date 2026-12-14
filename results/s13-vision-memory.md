# S13: memory for pictures on rank 0 (15 Dec)

The first G6 run (results/g6-vision-quality.md) was stopped by the memory guard: at the 1M window with pictures,
gx10's free memory sat near 4.4 GiB and fell to 4,063 MiB on page 27, under the guard's 4,096 MiB. This note says what
the engine fails to count for pictures on rank 0, how large it is, the fix, and the recipe setting until the fix is in
the image.

## What the engine counts

Rank 0 runs the vision tower; rank 1 only receives the rows. Before a serve starts, the engine counts these:

- **Tower.** The weights (861 MiB) and one call's working memory at the largest call, 16,384 patches (700 MiB), on
  rank 0 (`pictures.visionBytes`).
- **Rows.** The rows of the largest request at the text width (20,480 rows, 160 MiB) and its positions, per stream on
  both ranks (`pictures.seqBytes`).

The server's limits decide the largest request. The recipe sets none, so the defaults hold: up to 4 pictures sharing
4,096 rows (16,384 patches, about 4.2 megapixels), and up to 2 clips sharing 16,384 rows. Ling samples a clip at 2
frames a second, 4 to 32 frames of 43,008 to 174,080 pixels each. One tower call is one picture or one pair of frames,
never more than 16,384 patches.

## What it does not count

GB10's GPU and host share one memory, so two more things come out of the same pool:

- **Driver memory.** The tower's kernels, cuBLASLt's handle, and the kernels cuBLASLt loads on the first picture.
- **Pixels.** The request's pictures and frames wait on the host in fp32 while the tower encodes them. At the default
  limits that is 480 MiB, plus 49 MiB for one call's bf16 copy and position tables.

## Measured on nv01

`tf-ling-vmem` (new, on the branch) loads the tower on nv01's GB10, runs pictures of growing size up to the largest
call, then 16 frame pairs, then the rows of the largest request. It reads MemAvailable after each step. Run in Docker
under the GPU lock; output in `results/s13/vmem-nv01.txt`.

| Step | MemAvailable gone | Counted by the engine |
|---|---|---|
| CUDA context | 267 MiB | the same as for text |
| Tower loaded | 1,948 MiB | 267 + 1,561 MiB |
| Largest picture, 128 x 128 patches | 2,339 MiB | no change |
| 16 frame pairs of 32 x 28 patches | 2,338 MiB | no change |
| Rows of the largest request | 2,500 MiB | 160 MiB more |

- Loading takes 120 MiB more than the engine counts.
- The pictures add 391 MiB. 214 MiB of that is the tool's own output buffer and test pixels, which leaves about
  180 MiB loaded by cuBLASLt on first use. The tower's working memory itself never grows past what it reserves.
- In total the tower takes about 300 MiB more than counted, and the largest request's pixels add 529 MiB on the host.
  Together that is about 0.8 GiB on rank 0, and nothing on rank 1.

## Why the guard tripped

That 0.8 GiB does not explain a drop to 4.4 GiB. At 1M the plan leaves a 6 GiB reserve on each node, and with short
prompts most of the 1M cache and the prompt cache are not yet written, so rank 0 should have had more than 10 GiB free,
as gx11 did (11 GiB).

The rest came from outside the serve. An `hf download` of DeepSeek-V4.1-Flash started on gx10 at 01:59:44, two minutes
before the G6 run, and was still running at 03:24. After the guard removed both ranks at 02:19, gx10 had 109 GiB
available, against 117 GiB before every serve the day before, and the next serve at 02:30 read 105.9 GiB free when it
started. gx11 ran no such job. The guard counts the whole node, so any large job on gx10 during a 1M serve can trip it.

## The fix

TensorFold branch `ling32-vmem` (from `ling32-release` 4c4145107b), worktree `/home/aj/code/tf-ling32-vmem`:

- `e8f24e3aab ling: tf-ling-vmem measures what the tower takes on a GB10` adds the measuring tool.
- `6b4d7b7d2b ling: count the tower's driver memory and a request's pixels` makes rank 0 count 384 MiB of driver
  memory beside the tower, and the largest request's pixels from the server's own limits (529 MiB at the defaults).
  A family's vision offer may now name the bytes its largest request holds; only Ling does.
- With `--vision` at the defaults, rank 0 counts 0.9 GiB more, so its prompt cache at 1M shrinks from about 5.5 to
  about 4.6 GiB. Text-only serves, rank 1 and every other family are unchanged.
- Tests on nv01 in Docker passed: `test-ling` (with the new test), `test-ling-host`, `test-omni-video-host` (the offer
  tests), the native server build, and `zig fmt --check`.
- Pixels are counted once, not per stream. Several picture requests at the largest size at once could each hold
  about 0.5 GiB. At 8 x 128K that is covered by the 7 GiB that rank 0 had above the guard in G7.

## The recipe until the fix is in the image

`scripts/config.sh` and `start.sh`: with `--vision`, rank 0 leaves `VISION_RESERVE_GIB` more free, 1 GiB at `SHAPE=1m`
and 0 at `8x128k`. Rank 1 keeps 6 GiB.

- **Cost.** At 1M, rank 0's prompt cache is 1 GiB smaller, about 4.5 GiB instead of 5.5. Fewer kept prompts can be
  resumed without reading them again. The 1M window, the speed and the picture limits are unchanged.
- **Picture caps.** Lower `--vision-image-tokens` or `--vision-video-tokens` would save only the pixels' share
  and would cut page detail: OmniDocBench pages use about 3,000 of the 4,096 rows.
- **Operations.** Keep downloads and builds off gx10 while a 1M serve runs; neither setting covers 8 to 11 GiB taken
  by another job.

Set `VISION_RESERVE_GIB=0` once the image carries `ling32-vmem`.

## The rerun

`gx10:~/ling32-vmem/run.sh` (copy in `tools/vmem/run.sh`, not started). It waits for both GPU locks, builds
`~/ling32-vmem/tf` on gx10 holding gx10's lock, copies it to gx11, and serves through `serve4.sh` at 1,048,576 tokens
with `--vision --decode-share 0.5` and the recipe's settings. It then sends the 100 G6 pages and 100 clips, records both
nodes' lowest MemAvailable every 5 s, and scores. Results go to `~/ling32-vmem/out/summary.txt`, ending with
VMEM-DONE.

    setsid nohup ~/ling32-vmem/run.sh > ~/ling32-vmem/run.out 2>&1 < /dev/null &

Check first that the DeepSeek download on gx10 has finished.
