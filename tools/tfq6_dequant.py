"""A TFQ6 pack's linears decoded by TFQ's C99 reference into one bf16 safetensors file beside its residuals.

Usage: tfq6_dequant.py REF_BINARY PACK_DIR OUT_DIR
"""
import array
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ref, pack, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
tensors = {}
for shard in sorted(f for f in os.listdir(pack) if f.endswith(".tffp6")):
    tmp = tempfile.mkdtemp(dir=out)
    run = subprocess.run([ref, "--decode-shard", os.path.join(pack, shard), "--dump-dir", tmp],
                         capture_output=True, check=True)
    for i, t in enumerate(json.loads(run.stdout)["tensors"]):
        name, rows, cols = t["name"], t["orig_R"], t["orig_C"]
        a = array.array("I")
        with open(f"{tmp}/tensor_{i}.f32", "rb") as fh:
            a.frombytes(fh.read())
        bf = array.array("H", ((x + 0x7FFF + ((x >> 16) & 1)) >> 16 for x in a))
        if shard.startswith("moe_L"):
            layer = int(shard[5:-6])
            e, role = name.split(".")
            who = "shared_experts" if e == "shared" else f"experts.{int(e[1:])}"
            hf = f"model.layers.{layer}.mlp.{who}.{role}_proj.weight"
        else:
            hf = name + ".weight"
        tensors[hf] = ([rows, cols], bf.tobytes())
    shutil.rmtree(tmp)

fname = "tfq6-dequant.safetensors"
header, off = {}, 0
for k in sorted(tensors):
    shape, b = tensors[k]
    header[k] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(b)]}
    off += len(b)
h = json.dumps(header).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(os.path.join(out, fname), "wb") as fh:
    fh.write(struct.pack("<Q", len(h)))
    fh.write(h)
    for k in sorted(tensors):
        fh.write(tensors[k][1])

idx = {"metadata": {}, "weight_map": {}}
for f in sorted(os.listdir(pack)):
    if f.endswith(".safetensors"):
        with open(os.path.join(pack, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            idx["weight_map"].update({k: f for k in json.loads(fh.read(n)) if k != "__metadata__"})
for k in tensors:
    idx["weight_map"][k] = fname
for f in os.listdir(pack):
    if f.endswith(".tffp6") or f == "model.safetensors.index.json" or f == ".complete":
        continue
    src = os.path.join(pack, f)
    if os.path.isfile(src):
        shutil.copy(src, os.path.join(out, f))
json.dump(idx, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
print(f"{len(tensors)} tensors decoded into {out}/{fname}")
