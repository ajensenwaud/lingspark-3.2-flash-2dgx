"""Ling-3.2's vision tower beside a pack, under the names TensorFold's shared Qwen tower reads. Rank 0 only.

  python3 vision_sidecar.py <pack dir>    writes <pack dir>/vision/model.safetensors (bf16, about 0.9 GB)

The pack's residual.safetensors already holds the tower and `linear_proj` in bf16. `linear_proj.0` and `.2` become
the merger's two Linears; the rest keeps its `model.visual.` name. No dependencies beyond the standard library.
"""
import json
import os
import struct
import sys

pack = sys.argv[1]
src = os.path.join(pack, "residual.safetensors")
with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
base = 8 + n
rename = {"linear_proj.0.": "model.visual.merger.linear_fc1.", "linear_proj.2.": "model.visual.merger.linear_fc2."}


def name(k):
    for old, new in rename.items():
        if k.startswith(old):
            return new + k[len(old):]
    return k if k.startswith("model.visual.") else None


items = sorted((name(k), k, v) for k, v in head.items() if k != "__metadata__" and name(k))
bad = [k for _, k, v in items if v["dtype"] != "BF16"]
if bad or len(items) != 333:
    sys.exit(f"expected 333 bf16 tower tensors, got {len(items)} ({len(bad)} not bf16)")
out, off = {}, 0
for new, _, v in items:
    a, b = v["data_offsets"]
    out[new] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + b - a]}
    off += b - a
hb = json.dumps(out, separators=(",", ":")).encode()
hb += b" " * (-len(hb) % 8)
os.makedirs(os.path.join(pack, "vision"), exist_ok=True)
dst = os.path.join(pack, "vision", "model.safetensors")
with open(src, "rb") as f, open(dst + ".tmp", "wb") as o:
    o.write(struct.pack("<Q", len(hb)))
    o.write(hb)
    for _, k, v in items:
        a, b = v["data_offsets"]
        f.seek(base + a)
        o.write(f.read(b - a))
os.replace(dst + ".tmp", dst)
print(f"{len(items)} tensors, {off / 1e9:.3f} GB -> {dst}")
