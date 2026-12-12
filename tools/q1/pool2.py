#!/usr/bin/env python3
"""Pool score_pack.py outputs side by side on the rows every run has: KL, top-1 and perplexity by domain.
Run in gx11:~/ling32qg.   python3 pool2.py score score-xt score-xt8 ...   (dirs holding pos/<row>.npz)"""
import json, math, sys
from pathlib import Path

import numpy as np

dirs = [Path(d) for d in sys.argv[1:]]
dom = {r["row"]: r["domain"] for r in map(json.loads, open("rows/rows.jsonl"))}
common = sorted(set.intersection(*({int(p.stem) for p in (d / "pos").glob("*.npz")} for d in dirs)))
print(f"{len(common)} rows in every run")
for d in ("wiki", "code", "agent"):
    rows = [r for r in common if dom[r] == d]
    if not rows:
        continue
    cells = []
    for s in dirs:
        z = [np.load(s / "pos" / f"{r:03d}.npz") for r in rows]
        kl = np.mean([x["kl_tq"].mean() for x in z])
        t1 = np.mean([x["top1"].mean() for x in z])
        pp = math.exp(np.concatenate([x["nll_pack"] for x in z]).mean())
        pt = math.exp(np.concatenate([x["nll_teacher"] for x in z]).mean())
        cells.append(f"{s.name}: KL {kl:.4f} top-1 {t1:.4f} PPL {100 * (pp / pt - 1):+.1f}%")
    print(f"{d:5s} {len(rows):3d} rows | " + " | ".join(cells))
