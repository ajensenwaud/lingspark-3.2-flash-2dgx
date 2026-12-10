#!/usr/bin/env python3
"""Q1 fidelity table from score_pack.py's per-position files and the teacher's meta.json (numpy only).

  python3 summarise.py TEACHER_DIR SCORE_DIR ROWS_JSONL OUT_JSON

Per domain over the pack's positions (ids[1024:2048] of every row): exact KL(teacher || pack) and KL(pack || teacher)
(mean, median, p90), top-1 agreement, teacher and pack perplexity and the change, KL where the teacher's top
probability is >= 0.95, rows where the pack's NLL is below the teacher's; plus the teacher's own perplexity over all
positions (comparable with 3.1's model_diff) and the exact prefix floor. Writes per-row NLLs for pair_compare.py nll.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

tdir, sdir, rows_path, out = map(Path, sys.argv[1:5])
meta = json.loads((tdir / "meta.json").read_text())
dom = {r["row"]: r["domain"] for r in map(json.loads, rows_path.read_text().splitlines())}
acc, per_row = {}, []
for f in sorted((sdir / "pos").glob("*.npz")):
    row = int(f.stem)
    z = np.load(f)
    a = acc.setdefault(dom[row], {k: [] for k in ("kl_tq", "kl_qt", "top1", "nll_pack", "nll_teacher", "t_top")})
    for k in a:
        a[k].append(z[k])
    per_row.append({"row": row, "domain": dom[row], "positions": int(len(z["kl_tq"])),
                    "nll": float(z["nll_pack"].mean()), "teacher_nll": float(z["nll_teacher"].mean()),
                    "kl": float(z["kl_tq"].mean()), "top1": float(z["top1"].mean())})
res = {"positions": "ids[1024:2048] of each row (prompt pass's last row + 1,023 forced decode rows)", "domains": {}}
order = [d for d in ("wiki", "code", "agent") if d in acc] + ["all"]
acc["all"] = {k: sum((acc[d][k] for d in acc), []) for k in acc[order[0]]}
for d in order:
    a = {k: np.concatenate(v) for k, v in acc[d].items()}
    pt, pq = math.exp(a["nll_teacher"].mean()), math.exp(a["nll_pack"].mean())
    conf = a["t_top"] >= 0.95
    rows_d = [r for r in per_row if d == "all" or r["domain"] == d]
    e = {"rows": len(rows_d), "positions": int(len(a["kl_tq"])),
         "kl_teacher_pack_mean": float(a["kl_tq"].mean()), "kl_teacher_pack_median": float(np.median(a["kl_tq"])),
         "kl_teacher_pack_p90": float(np.percentile(a["kl_tq"], 90)), "kl_pack_teacher_mean": float(a["kl_qt"].mean()),
         "kl_pack_teacher_median": float(np.median(a["kl_qt"])), "kl_pack_teacher_p90": float(np.percentile(a["kl_qt"], 90)),
         "top1": float(a["top1"].mean()), "ppl_teacher": pt, "ppl_pack": pq, "ppl_change_pct": 100 * (pq / pt - 1),
         "kl_where_teacher_top_ge_0.95": float(a["kl_tq"][conf].mean()) if conf.any() else None,
         "share_teacher_top_ge_0.95": float(conf.mean()),
         "rows_pack_nll_below_teacher": sum(r["nll"] < r["teacher_nll"] for r in rows_d)}
    if d in meta.get("domains", {}):
        e["teacher_ppl_all_positions"] = meta["domains"][d]["ppl_all"]
    if d in meta.get("floor_exact", {}):
        e["floor"] = meta["floor_exact"][d]
    res["domains"][d] = e
res["teacher_meta"] = {k: meta.get(k) for k in ("model", "rows_sha256", "exllamav3", "torch", "tf32", "peak_gib",
                                                "wall_s", "liveness", "skip_module_key")}
out.write_text(json.dumps(res, indent=1))
(out.parent / "pack-rows.json").write_text(json.dumps({"rows": per_row}, indent=1))
for d in order:
    e = res["domains"][d]
    fl = e.get("floor", {})
    print(f"{d:6s} rows {e['rows']:3d}  KL(T||P) {e['kl_teacher_pack_mean']:.4f} med {e['kl_teacher_pack_median']:.4f} "
          f"p90 {e['kl_teacher_pack_p90']:.4f}  KL(P||T) {e['kl_pack_teacher_mean']:.4f}  top-1 {e['top1']:.4f}  "
          f"PPL {e['ppl_teacher']:.4f} -> {e['ppl_pack']:.4f} ({e['ppl_change_pct']:+.2f}%)  "
          f"floor KL {fl.get('kl_mean', float('nan')):.4f} top-1 {fl.get('top1', float('nan')):.4f}")
