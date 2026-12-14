# S12: pictures and video on the serve (14 Dec)

TensorFold branch ling32-vision (907590b343, 020e250917, c3ef326620, f8b20e31ac on top of 5aa9260ec):
- MRoPE in the 9 MLA layers: a Ling-only kernel (ling_rope3.cu) turns prompt rows at their own time, height and
  width positions (24 height/width pairs, 8 time pairs); later tokens move by the prompt's rope delta. Text prompts
  never reach it.
- Server: Ling's vision offer (ling/pictures.zig). A picture becomes vision_start + pads + vision_end + newline; a
  clip becomes video_start, per frame pair '<t seconds>' + vision_start + pads + vision_end, then video_end. Rank 0
  runs the tower and sends the rows to rank 1; rows are spliced in the prompt forward only; memory counted.
- Video frames sampled at 2 fps, 4 to 32 frames, 43,008 to 174,080 pixels a frame.

One-GPU checks on nv01 (results/s11/gate2.log): build and host tests pass; preprocessing and grids equal the
checkpoint's processor (red picture exact, invoice within one 8-bit level); plan positions equal the reference on
all three inputs; the clip's frames equal the processor's pixels; the new rope kernel is byte-equal to tf_mla_rope at
equal positions. Tower against the checkpoint's bf16 run: invoice cosine 0.99965, clip 0.99923, red 0.99667; the
0.999 bar against fp32 fails on red and the clip only as the checkpoint's own bf16 run does (0.99233, 0.99882).

Not yet run: the two-node served test (tools/vision_served.sh: red answered as red, the invoice total, drafted ==
plain on picture prompts, the clip answered as moving right, the text battery unchanged against the release build).

Video input (14 Dec, nv01, all inside Docker): FFmpeg 9.0.2, static and decode-only, built with TensorFold's
build_ffmpeg.sh, and TensorFold's video library (libtfvideo.so) over it. The test clip, ref/clip.mp4, holds the eight
reference frames as lossless RGB H.264 at 2 fps (tools/vision_clip.py). The library decodes all eight frames byte-equal
to the PNGs, and equal to PyAV's, both as built and as shipped in the recipe image lingspark32:c9c456b52ac6-video
(tools/vision_clip_check.py). The clip and the library are on gx10 and gx11 for the served test.

## Served on two Sparks (14 Dec 15:41-15:54; results/s11/served.txt)

- Red picture: 98 prompt tokens (processor 98), answer 'Red', drafted == plain. PASS.
- Invoice: 381 prompt tokens (processor 381), answer 'The invoice total is **1,284.50 EUR**.', drafted == plain. PASS.
- Text battery on the vision build: 8 of 8 replies equal the release build's. PASS.
- Video: refused with 400, 'Unexpected item type in content list': Ling's chat template rejects the video_url item
  type the server passes through. Being fixed.

## Video request fix (14 Dec)

- Cause: the server passed OpenAI's `video_url` part type through to Ling's chat template, which accepts only image,
  video and text parts. Pictures already worked because Ling's vision offer renames `image_url` to `image`.
- Fix (TensorFold, branch ling32-vision): a vision offer can name the part type its template reads for a video.
  Ling's names `video`, so `video_url` parts and plain `video` parts reach the template as `video` and each becomes
  one video placeholder for the offer's frame groups. Other families keep `video_url` and still refuse a plain
  `video` part.
- Test: `zig build test-ling-video-host` renders a chat with both kinds through Ling's own content macro and checks
  the two video placeholders and their count in the picture path. On nv01 it compiled and the rendering passed;
  the last run of it with test-ling, test-ling-host and test-environment-host was queued behind another build.
- The fixed source is on gx10 (`~/ling32-vision/tf`); `tools/vision_served.sh` rebuilds there before the rerun.
