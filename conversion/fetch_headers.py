#!/usr/bin/env python3
"""Fetch a header-only copy of Ling-3.2-flash at the pinned revision: configs, the index, and every shard as a
sparse file holding only its safetensors header. The converters plan from these before the real shards land.
Copy the result with `rsync -S` or not at all: each sparse shard reads as its full size."""
import json, os, struct, sys, time, urllib.request

REPO, REV = "inclusionAI/Ling-3.2-flash", "e3042e5f03c61d012b1574a0956bb03b16f464fc"
URL = f"https://huggingface.co/{REPO}/resolve/{REV}/"
out = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/scratch/ling32-headers")
os.makedirs(out, exist_ok=True)

def get(name, a=None, b=None):
    for _ in range(8):
        try:
            req = urllib.request.Request(URL + name, headers={"Range": f"bytes={a}-{b}"} if a is not None else {})
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            time.sleep(3)
    sys.exit(f"could not fetch {name}")

api = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"))
sizes = {s["rfilename"]: s["size"] for s in api["siblings"]}
for f, n in sizes.items():
    if not f.endswith(".safetensors") and n < 64 << 20 and not os.path.exists(os.path.join(out, f)):
        open(os.path.join(out, f), "wb").write(get(f))
for f in sorted(x for x in sizes if x.endswith(".safetensors")):
    p = os.path.join(out, f)
    if os.path.exists(p) and os.path.getsize(p) == sizes[f]:
        continue
    n = struct.unpack("<Q", get(f, 0, 7))[0]
    with open(p, "wb") as o:
        o.write(get(f, 0, 7 + n))
        o.truncate(sizes[f])
print(f"{out}: {len(sizes)} files")
