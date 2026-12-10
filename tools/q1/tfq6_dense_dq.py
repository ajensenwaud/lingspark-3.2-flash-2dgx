#!/usr/bin/env python3
"""The TFQ6 pack's non-expert linears (tfq6-*.tffp6) decoded by TFQ's C99 reference into bf16 safetensors.

  python3 tfq6_dense_dq.py REF_BINARY PACK_DIR OUT_DIR

REF_BINARY is the normative decoder compiled from TFQ's FORMAT_TFP6.md (spec-c block, `cc -std=c99 -O2 ref.c -lm`).
Writes OUT_DIR/part-NNN.safetensors (about 2 GB each, so memory stays low) with HF names (<name>.weight, bf16, the source's [out, in] shape) and
OUT_DIR/names.json. Used as exllamav3 tensor overrides for Q1's group ablation (numpy + safetensors + torch: run in
inkspark-exl3:latest).
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ref, pack, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
tensors, names, weight_map, part = {}, [], {}, 0


def flush():
    global tensors, part
    if tensors:
        f = f"part-{part:03d}.safetensors"
        save_file(tensors, str(out / f))
        weight_map.update({k: f for k in tensors})
        tensors, part = {}, part + 1


for shard in sorted(pack.glob("tfq6-*.tffp6")):
    tmp = Path(tempfile.mkdtemp(dir=out))
    run = subprocess.run([ref, "--decode-shard", str(shard), "--dump-dir", str(tmp)], capture_output=True, check=True)
    for i, t in enumerate(json.loads(run.stdout)["tensors"]):
        w = np.fromfile(tmp / f"tensor_{i}.f32", dtype="<f4")
        R, C, r, c = t["R"], t["C"], t["orig_R"], t["orig_C"]
        w = w.reshape(R, C)[:r, :c] if w.size == R * C else w.reshape(r, c)
        tensors[t["name"] + ".weight"] = torch.from_numpy(w.copy()).to(torch.bfloat16)
        names.append({"name": t["name"], "shape": [r, c], "rate_x2": t.get("rate_x2")})
        (tmp / f"tensor_{i}.f32").unlink()
        if sum(v.numel() for v in tensors.values()) > 1_000_000_000:
            flush()
    shutil.rmtree(tmp)
    print(f"{shard.name}: {len(names)} tensors so far", flush=True)
flush()
idx = {"metadata": {}, "weight_map": weight_map}
(out / "model.safetensors.index.json").write_text(json.dumps(idx))
(out / "names.json").write_text(json.dumps(names, indent=0))
print(f"wrote {len(weight_map)} tensors in {part} parts to {out}")
