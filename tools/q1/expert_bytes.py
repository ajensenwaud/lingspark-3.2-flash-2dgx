#!/usr/bin/env python3
"""Expert bytes a token actually reads, from the pack's per-expert rates and the FP8 source's routing counts.

  expert_bytes.py PACK_DIR TRACE.txt

Per MoE layer: each routed expert's stored bytes (gate + up + down, from the TFP6 tensor metas), weighted by how
often the source routed to it (TFQ --trace counts, 'LAYER l E<e> n'). Prints bytes a token over all layers for the
pack as built and for the same total bytes spread flat, and the rate mix of the experts actually read.
"""
import collections, re, struct, sys
from pathlib import Path

pack, trace = Path(sys.argv[1]), sys.argv[2]
counts = collections.defaultdict(dict)
for line in open(trace):
    m = re.match(r"LAYER (\d+) E(\d+) (\d+)", line)
    if m:
        counts[int(m[1])][int(m[2])] = int(m[3])

built = flat = 0.0
read_rate = collections.Counter()
shown = False
for f in sorted(pack.glob("moe_L*.tffp6")):
    layer = int(f.stem.split("L")[1])
    if layer not in counts:
        continue
    with open(f, "rb") as fh:
        h = fh.read(64)
        n, off = struct.unpack_from("<I", h, 8)[0], struct.unpack_from("<Q", h, 16)[0]
        fh.seek(off)
        metas = fh.read(n * 128)
    size, rate = collections.Counter(), {}
    for i in range(n):
        m = metas[i * 128:(i + 1) * 128]
        name = m[:56].split(b"\0")[0].decode()
        R, C = struct.unpack_from("<II", m, 56)
        r2 = struct.unpack_from("<I", m, 72)[0]
        e = re.match(r"e(\d+)\.", name)
        if not e:
            continue
        if not shown:
            print("example tensor:", name, R, C, r2)
            shown = True
        size[int(e[1])] += (R // 128) * (C // 128) * 256 * r2 * 4
        rate[int(e[1])] = r2 / 2
    c = counts[layer]
    tokens = sum(c.values()) / 8
    built += sum(c.get(e, 0) * b for e, b in size.items()) / tokens
    flat += 8 * sum(size.values()) / len(size)
    for e, k in c.items():
        read_rate[rate.get(e)] += k
tot = sum(read_rate.values())
print(f"routed expert bytes a token, all MoE layers, whole model: built {built / 1e9:.3f} GB, "
      f"flat at the same size {flat / 1e9:.3f} GB ({100 * (built / flat - 1):+.1f}% for the built pack)")
print("share of picks by expert rate (bpw):", {k: round(v / tot, 3) for k, v in sorted(read_rate.items())})
print("bpw of the experts actually read:", round(sum(k * v for k, v in read_rate.items()) / tot, 3))
