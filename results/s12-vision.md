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
plain on picture prompts, the text battery unchanged against the release build). Served video is refused for now:
no video decoder (ffmpeg or similar) in the image or on the Sparks.
