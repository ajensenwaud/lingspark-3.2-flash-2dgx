# Pack size and bits a weight (15 Dec)

- Pack Ling-3.2-flash-TFQ6-xt-mtpft with vision/model.safetensors: 186,700,470,038 bytes on gx10 (`du -sb`, 14 Dec).
- Parameters: 572.6B in all, from the checkpoint headers (docs/RECON.md: routed experts 555.7B with the MTP layer,
  attention 13.4B, shared experts 1.09B, other 1.22B, head 0.64B, vision tower 0.42B, router 0.15B).
- 186,700,470,038 x 8 / 572.6e9 = 2.61 bits a weight, over everything the pack holds (bf16 vision tower, norms and
  scales included). Routed experts alone are 2.531 bpw (results/q1-quality.md).
