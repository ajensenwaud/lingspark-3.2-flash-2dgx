#!/usr/bin/env python3
"""Override files for Q1's group ablation: one group of the TFQ6 pack's linears, decoded to bf16, for exllamav3.

  python3 make_variant.py DQ_DIR NAMES_TXT SRC_INDEX OUT_DIR

Writes OUT_DIR/g-NNN.safetensors (about 1B parameters each): <name>.weight from DQ_DIR (tfq6_dense_dq.py) for every
name in NAMES_TXT, plus an all-ones fp32 <name>.weight_scale_inv wherever the FP8 source (SRC_INDEX, its
model.safetensors.index.json) has one, so exllamav3's block dequant multiplies the decoded weight by 1. teacher.py
adds OUT_DIR to the source's collection with SafetensorsCollection.add_tensor_files, which replaces those keys.
Run in inkspark-exl3:latest (torch, safetensors).
"""
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

dq, names, src_index, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
keys = [x.strip() for x in names.read_text().split() if x.strip()]
src = json.loads(src_index.read_text())["weight_map"]
dqi = json.loads((dq / "model.safetensors.index.json").read_text())["weight_map"]
buf, n, part, scales = {}, 0, 0, 0
for k in keys:
    w = k + ".weight"
    with safe_open(str(dq / dqi[w]), "pt") as h:
        t = h.get_tensor(w)
    buf[w] = t
    n += t.numel()
    if w + "_scale_inv" in src:
        buf[w + "_scale_inv"] = torch.ones(math.ceil(t.shape[0] / 128), math.ceil(t.shape[1] / 128), dtype=torch.float32)
        scales += 1
    if n > 1_000_000_000:
        save_file(buf, str(out / f"g-{part:03d}.safetensors"))
        buf, n, part = {}, 0, part + 1
if buf:
    save_file(buf, str(out / f"g-{part:03d}.safetensors"))
    part += 1
(out / "names.txt").write_text("\n".join(keys) + "\n")
print(f"{out}: {len(keys)} tensors in {part} files, {scales} unit scale grids")
