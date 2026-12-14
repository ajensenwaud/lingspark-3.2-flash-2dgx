# G6: picture and video answer quality on the shipped recipe (15 Dec)

The FP8 original cannot be served on two Sparks, so this compares the shipped recipe with the model card's own
published figures on fixed samples. Recipe: image lingspark32:401e05f0379f-video, `SHAPE=1m ./start.sh`, recipe
defaults (MTP drafts on). Every request is greedy, with thinking off. Script `tools/g6/run.sh`, client
`tools/g6/g6.py`, samples `tools/g6/prep.py`; run copy on gx10 under `~/ling32-g6`, results in
`~/ling32-g6/out/summary.txt`.

## What the model card publishes

The card's vision table (an image in README.md, read on 15 Dec) has these document rows for Ling-3.2-flash:

| Benchmark | Card score |
|---|---|
| OmniDocBench 1.5 | 92.1 |
| Chartography with tools | 71.0 |
| CharXiv RQ | 86.6 |
| GDP.pdf | 24.8 |

- The card does not say which metric, split, prompt or thinking setting it used. OmniDocBench 1.5's own headline is
  the "Overall" score over all 1,355 pages: the mean of text accuracy, (1 - edit distance) x 100, table TEDS and
  formula CDM. I take 92.1 to be that number.
- The card publishes no video benchmark. Its vision rows are MMMU-Pro, Babyvision, ZEROBench, MathVision,
  MedXpertQA-MM, the four document rows above, and five agent rows. So the video sample has no card figure to
  compare with. It is measured as an absolute accuracy, to catch a broken video path, not to check a 2-point gap.
- The card's quick start says thinking is on by default. Sampling there is temperature 1.0, top-p 0.95, top-k 20.

## Samples

Both sets are on gx10 under `~/ling32-g6/data` (5.1 GB). `results/g6/manifest.json` has every item with its
sha256, the dataset revisions and the seed (20261215).

- **OmniDocBench.** Version 1.5 from `opendatalab/OmniDocBench` at revision `aa1ee96d106d`, public. I drew 100 of the
  1,355 pages at random. They are 51 simplified Chinese, 41 English, 6 mixed and 2 traditional Chinese pages, from
  books, exam papers, papers, textbooks, notes, newspapers, magazines, reports and slides. One page has no reference
  text and is left out of the score.
- **MVBench.** From `OpenGVLab/MVBench` at revision `230a2d4fac89`, public. I drew 100 items from the 14 of its 20
  tasks whose clips come in a zip under 2 GB: 8 from each of the first two tasks in name order, 7 from each of the
  rest. The six tasks left out need an 11 GB zip, clips that are not on the Hub, or still frames instead of clips.
- **Clips.** Each clip was re-encoded to H.264 MP4 inside the qwen4spark-zig image with PyAV, cut to the start and end
  times MVBench gives for four of the tasks, at most 720 pixels on the long side. They run 3 to 116 s, median 5.8 s.
  The server then samples them as the checkpoint's own reader does: 2 frames a second, 4 to 32 frames.

## Prompts and scoring

- **Pages.** The page goes as a picture data: URL with OmniDocBench's own Markdown prompt (from its
  `tools/model_infer/internvl2_test_img2md.py`, indentation removed). Replies may use 8,192 tokens.
- **Page score.** This is the text part of the benchmark, scored per page. The reference is the text of the page's
  text-like blocks in reading order, leaving out headers, footers, page numbers, page footnotes and blocks marked
  ignore. Tables, display formulas and pictures are cut from the reply. Both sides keep only letters, digits and
  Chinese characters. The score is the edit distance divided by the longer length, averaged over pages. Tables and
  formulas are not scored, because TEDS and CDM need tooling the hosts do not have.
- **Clips.** The clip goes as a video data: URL with MVBench's own system prompt, then "Question: ...", the options as
  (A) to (D) and "Only give the best option." The first option letter in the reply is the answer. The score is
  accuracy, overall and per task.

## Comparing with the card

The page score is not the card's number. A text accuracy of (1 - edit) x 100 can be set beside 92.1 only as a
rough guide, since block matching in the full benchmark forgives reading-order differences that a page-level
distance counts as errors. The published OmniDocBench 1.5 leaderboard gives text edit distances for other models,
which are a fairer guide. For video there is no card figure at all.

## Results

Started 15 Dec 02:01 AEDT; the recipe was up at 02:05 and the first page took 30 s. The run should take two to
two and a half hours.

| Sample | Score |
|---|---|
| OmniDocBench, page text edit distance (lower is better) | to fill |
| OmniDocBench, (1 - edit) x 100 | to fill |
| MVBench accuracy, 100 clips | to fill |

## Run 1 (15 Dec 02:05-02:19): stopped by the memory guard

At SHAPE=1m with --vision, gx10's free memory sat near 4.4 GiB from the first page and fell to 4,063 MiB on page 27,
so the guard removed both ranks. 26 pages were answered (text edit distance 0.240 over 26, English 0.109, simplified
Chinese 0.360); the other 73 pages and the clips met a stopped serve. Not a quality result. Most of the drop came from
a large download running on gx10 at the same time; the engine also leaves about 0.8 GiB of picture memory on rank 0
uncounted (results/s13-vision-memory.md).

## Run 2 (15 Dec 04:55-06:11, build ling32-vmem 6b4d7b7d2b; results/g6/run2-summary.txt)

1M window, one stream, --vision, recipe settings; the DeepSeek archive download on gx10 had ended.

| Sample | Result | Card |
|---|---|---|
| OmniDocBench 1.5, 100 pages, page text only | edit distance 0.170 over 97 pages, (1 - edit) x 100 = 83.0; English 0.090 (40), simplified Chinese 0.226 (49); 2 pages without a reply, 1 hit max_tokens | 92.1 overall on the full set with tables and formulas; not comparable |
| MVBench, 100 items over 14 tasks | 72.0% (72 of 100) | none |

Memory: lowest free 15.0 GiB on gx10 and 10.7 GiB on gx11 while serving; no guard trip.
