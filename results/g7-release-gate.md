# G7 release gate (14-15 Dec, 22:03-00:07; results/gate/summary.txt)

The recipe as it ships: image lingspark32:401e05f0379f-video, pack Ling-3.2-flash-TFQ6-xt-mtpft, recipe defaults,
started with start.sh on gx10 and gx11. Script tools/gate/release_gate.sh.

| Criterion | Result | Bar |
|---|---|---|
| Agent serving | PASS: template lint clean; tool calls 72/73 thinking on and off (the one miss is TensorFold's request-hash call ids, accepted); prompt cache healthy; 8 agents at once on 8x128k all pass | gate skill |
| Memory | PASS: lowest free 9.0 GiB gx10, 5.4 GiB gx11 at 1M; 11.3 / 7.2 GiB at 8x128k; no guard trip | no trip under 4 GiB |
| Speed | PASS: 42.8 tok/s drafted (40.1-46.1), 25.7 plain, one stream, short prompts, 1M window; drafted == plain 6/6 | >= 35 |
| GSM8K 500 | PASS: 485/500, 97.0% (+-1.5); 1 truncated, 1 unparsed; mean 533 tokens | >= 95.6% (LingSpark 3.1 97.6%, same items and settings) |

G7: PASS. This run served the 1M window with YaRN and one stream; LingSpark 3.1's 97.6% used a 64K window.
