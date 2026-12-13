# S11: image and video input, first pieces (14 Dec)

Branch `ling32-vision` in TensorFold (from `ling32-prefill` 9d11691da). Checked on nv01's GPU against the checkpoint's
own Python code. Nothing is served with images yet.

## What runs

- **Reference.** `tools/vision_ref.py` runs the checkpoint's own processor, tower, `linear_proj` and `get_rope_index`
  on three pinned inputs: a solid red 256 x 256 picture, a 700 x 500 invoice picture, and an eight-frame clip of a
  blue square moving right (2 fps, 256 x 256). It saved pixels, grids, token ids, 3D positions and outputs in bf16
  and fp32 (gx11 and nv01: `~/ling32-vision/ref`, 49 MB).
- **Weights.** The pack already holds the tower and `linear_proj` in bf16 in `residual.safetensors` (333 tensors).
  `tools/vision_sidecar.py` copies them to `<pack>/vision/model.safetensors` (0.90 GB) under the names the shared
  Qwen tower reads. Done on gx10 (`Ling-3.2-flash-TFQ6-xt-mtpft`) and nv01 (`Ling-3.2-flash-TFQ6-xt`).
- **Tower.** Ling's tower is TensorFold's shared Qwen tower with one difference: Ling's merger has no projection, and
  its `linear_proj` (4,608 to 4,096, GELU, 4,096 to 4,096) runs in its place. The shared tower now takes a narrower
  first merger Linear; other towers are unchanged.
- **Positions.** `ling/vision_rope.zig` gives each token its time, height and width positions as `get_rope_index`
  does, and says which of the 32 rope pairs reads which axis (first 24 alternate height and width, last 8 time).

## Results on nv01 (`tf-ling-vision`)

| Input | Preprocessing max diff | Positions | Tower cosine vs fp32 | Torch bf16 vs fp32 |
|---|---|---|---|---|
| Red picture | 1.2e-7 | equal, delta -56 | 0.99471 | 0.99233 |
| Invoice picture | 1.5e-2 (one 8-bit level) | equal, delta -330 | 0.99961 | 0.99956 |
| Clip, 4 frame pairs | not checked | equal, delta -224 | 0.99886 | 0.99882 |

- The invoice passes the 0.999 bar. The red picture and the clip miss it, but the engine sits at least as close to
  fp32 as the checkpoint's own bf16 run does, so the bar is below bf16 noise for those inputs. A flat red picture
  gives near-identical rows, which makes its cosine sensitive to rounding.
- The tower runs 352 tokens in 126 ms and the clip's 256 tokens in 50 ms (after the first call's GEMM plans).
- Prompt layout from the processor: a picture becomes `<|vision_start|>` + pads + `<|vision_end|>` + newline. A
  clip becomes `<|video_start|>`, then per frame pair `<0.2 seconds><|vision_start|>` + 64 pads + `<|vision_end|>`
  (the first pair of frames at 0 and 0.5 s reads 0.2), then `<|video_end|>`.

Command: `ssh nv01 ~/ling32-vision/run.sh` (builds, takes the GPU lock, writes `build.log`, `gate.log`, `done.marker`).

## What is left

1. MRoPE in the 9 MLA layers: a Ling-only rope kernel that reads per-row time, height and width positions, plus a
   rope delta for every later token, prompt and decode. KDA layers have no rope. Text stays as today when all three
   positions are equal.
2. Server: the `cuda_vision_offer` struct for Ling (prepare, marks, limits, template wraps), placeholder expansion
   with the newline and video timestamps above, encoding on rank 0, NCCL broadcast of rows to rank 1, the splice in
   the prompt-chunk forward, and memory accounting for the tower.
3. Video preprocessing: frame sampling (2 fps, 4 to 32 frames, 43,008 to 174,080 pixels a frame) checked against
   the reference clip.
4. The two-node served script (red answered as red, invoice total, clip direction, text battery unchanged, drafted
   equal to plain on picture prompts). Not written, since no served path takes pictures yet.
