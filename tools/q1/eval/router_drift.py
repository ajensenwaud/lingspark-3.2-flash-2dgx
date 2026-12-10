#!/usr/bin/env python3
"""MoE router drift between a reference (BF16) routing trace and a pack's, per layer (stdlib only).

  router_drift.py --ref ref-routes.jsonl --arm pack-routes.jsonl [--jsd-threshold 0.02] [--hot 0.9]
                  [--experts N] [--min-routes-per-expert 10] [--out drift.json]

Both traces must come from the same frozen prompts, teacher-forced, so that position p of prompt q is the same
token in both. Trace format (JSONL, one line per token per MoE layer):

  {"prompt": "wiki-03", "pos": 17, "layer": 5, "experts": [41, 7, 199, 3], "weights": [0.31, 0.22, 0.2, 0.1]}

"experts" lists the selected expert ids highest weight first; "weights" is optional and, when present, decides
the top-1 expert. "prompt" may be a string or an integer. A TensorFold `--fsr-route-trace` file
(format tensorfold-fsr-v1) is also read: it records every expert demand per execution window and layer, with
no positions or weights, so only the frequency metrics (JSD, hot set, dead experts) are computed from it.

Per layer:
  jsd          Jensen-Shannon divergence (base 2, 0 = identical, 1 = disjoint) of the expert-frequency
               distributions.
  floor_jsd    the same JSD between two halves of the reference trace (alternate prompts or windows). It is
               the sampling noise of the trace itself. A layer whose floor is above the threshold cannot be
               judged at that threshold: the trace is too small.
  hot_jaccard  Jaccard overlap of the hot sets: the fewest experts that cover --hot (90%) of the routes.
  dead_ref / dead_arm   experts with no route (needs --experts N, the routed experts per layer).
  topk_overlap mean |ref picks & arm picks| / k over tokens present in both traces; exact_set is the share of
               tokens with the same set; top1 the share with the same top expert.

A layer is flagged when jsd > --jsd-threshold. Calibrate the threshold on a pack that already passed its task
gate (its largest layer JSD) rather than trusting the default.

Exit codes and final line (`ROUTER_DRIFT: <VERDICT> ...`):
  0 PASS          no layer above the threshold
  1 FLAGGED       at least one well-sampled layer above the threshold; the line lists all flagged layers
  2 usage or input error (unreadable trace, no common layers)
  3 INCONCLUSIVE  trace too thin: fewer than two prompts or windows, a floor JSD above the threshold, or fewer
                  than --min-routes-per-expert routes per expert in a layer
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


class TraceError(ValueError):
    pass


def read_trace(path: str) -> list:
    """Return a list of records {group, key, layer, experts, weights}. key is None when positions are unknown."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    if not lines:
        raise TraceError(f"{path}: empty trace")
    first = json.loads(lines[0])
    out = []
    if isinstance(first, dict) and first.get("format") == "tensorfold-fsr-v1":
        for ln in lines[1:]:
            r = json.loads(ln)
            if r.get("event") == "route":
                out.append({"group": r["window"], "key": None, "layer": int(r["layer"]),
                            "experts": [int(x) for x in r["ids"]], "weights": None})
        if not out:
            raise TraceError(f"{path}: FSR trace without route events")
        return out
    for n, ln in enumerate(lines, 1):
        r = json.loads(ln)
        if "layer" not in r or "experts" not in r:
            raise TraceError(f"{path}:{n}: record needs 'layer' and 'experts'")
        ex = [int(x) for x in r["experts"]]
        w = r.get("weights")
        if w is not None and len(w) != len(ex):
            raise TraceError(f"{path}:{n}: 'weights' and 'experts' differ in length")
        prompt = r.get("prompt")
        key = (str(prompt), int(r["pos"])) if prompt is not None and "pos" in r else None
        out.append({"group": str(prompt), "key": key, "layer": int(r["layer"]), "experts": ex, "weights": w})
    return out


def jsd(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence, base 2, of two count vectors."""
    sp, sq = sum(p.values()), sum(q.values())
    if not sp or not sq:
        return float("nan")
    total = 0.0
    for e in set(p) | set(q):
        a, b = p.get(e, 0) / sp, q.get(e, 0) / sq
        m = (a + b) / 2
        if a:
            total += 0.5 * a * math.log2(a / m)
        if b:
            total += 0.5 * b * math.log2(b / m)
    return max(0.0, min(1.0, total))


def hot_set(c: Counter, cover: float) -> set:
    """Fewest experts whose routes reach `cover` of the total (ties broken by expert id)."""
    total = sum(c.values())
    hot, acc = set(), 0
    for e, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])):
        if acc >= cover * total:
            break
        hot.add(e)
        acc += n
    return hot


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def top1(rec: dict) -> int:
    w = rec["weights"]
    if w:
        return rec["experts"][max(range(len(w)), key=lambda i: w[i])]
    return rec["experts"][0]


def layer_report(ref: list, arm: list, cover: float, experts: int | None) -> dict:
    cr, ca = Counter(), Counter()
    for r in ref:
        cr.update(r["experts"])
    for r in arm:
        ca.update(r["experts"])
    groups = sorted({r["group"] for r in ref}, key=str)
    half = {g: i % 2 for i, g in enumerate(groups)}
    h0, h1 = Counter(), Counter()
    for r in ref:
        (h0 if half[r["group"]] == 0 else h1).update(r["experts"])
    hr, ha = hot_set(cr, cover), hot_set(ca, cover)
    out = {"routes_ref": sum(cr.values()), "routes_arm": sum(ca.values()), "groups_ref": len(groups),
           "jsd": round(jsd(cr, ca), 6),
           "floor_jsd": round(jsd(h0, h1), 6) if len(groups) >= 2 else None,
           "hot_ref": len(hr), "hot_arm": len(ha), "hot_jaccard": round(jaccard(hr, ha), 4)}
    if experts:
        out["dead_ref"] = sum(1 for e in range(experts) if not cr.get(e))
        out["dead_arm"] = sum(1 for e in range(experts) if not ca.get(e))
        out["routes_per_expert"] = round(out["routes_ref"] / experts, 2)
    ka = {r["key"]: r for r in arm if r["key"] is not None}
    pairs = [(r, ka[r["key"]]) for r in ref if r["key"] is not None and r["key"] in ka]
    if pairs:
        k = len(pairs[0][0]["experts"])
        out["tokens_matched"] = len(pairs)
        out["topk_overlap"] = round(sum(len(set(a["experts"]) & set(b["experts"])) / max(k, 1)
                                        for a, b in pairs) / len(pairs), 4)
        out["exact_set"] = round(sum(set(a["experts"]) == set(b["experts"]) for a, b in pairs) / len(pairs), 4)
        out["top1"] = round(sum(top1(a) == top1(b) for a, b in pairs) / len(pairs), 4)
    return out


def compare(ref: list, arm: list, threshold: float, cover: float = 0.9, experts: int | None = None,
            min_rpe: float = 10.0) -> dict:
    by_r, by_a = defaultdict(list), defaultdict(list)
    for r in ref:
        by_r[r["layer"]].append(r)
    for r in arm:
        by_a[r["layer"]].append(r)
    common = sorted(set(by_r) & set(by_a))
    if not common:
        raise TraceError("no MoE layer appears in both traces")
    layers, flagged, thin = [], [], []
    for li in common:
        rep = layer_report(by_r[li], by_a[li], cover, experts)
        rep["layer"] = li
        rep["flagged"] = rep["jsd"] > threshold
        why = []
        if rep["groups_ref"] < 2:
            why.append("one prompt or window")
        elif rep["floor_jsd"] is not None and rep["floor_jsd"] > threshold:
            why.append(f"floor {rep['floor_jsd']} above threshold")
        if experts and rep["routes_per_expert"] < min_rpe:
            why.append(f"{rep['routes_per_expert']} routes per expert")
        if why:
            rep["thin"] = "; ".join(why)
            thin.append(li)
        if rep["flagged"]:
            flagged.append(li)
        layers.append(rep)
    if [li for li in flagged if li not in thin]:
        verdict = "FLAGGED"  # a flag on a thin layer alone may be sampling noise, so it does not count
    elif thin:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS"
    worst = max(layers, key=lambda x: x["jsd"])
    summary = {"verdict": verdict, "layers": len(layers), "flagged": flagged, "thin": thin,
               "max_jsd": worst["jsd"], "max_jsd_layer": worst["layer"], "jsd_threshold": threshold,
               "min_hot_jaccard": min(x["hot_jaccard"] for x in layers),
               "missing_in_arm": sorted(set(by_r) - set(by_a)), "missing_in_ref": sorted(set(by_a) - set(by_r))}
    tk = [x["topk_overlap"] for x in layers if "topk_overlap" in x]
    if tk:
        summary["mean_topk_overlap"] = round(sum(tk) / len(tk), 4)
    return {"summary": summary, "layers": layers}


EXIT = {"PASS": 0, "FLAGGED": 1, "INCONCLUSIVE": 3}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference (BF16) routing trace")
    ap.add_argument("--arm", required=True, help="pack routing trace, same prompts")
    ap.add_argument("--jsd-threshold", type=float, default=0.02)
    ap.add_argument("--hot", type=float, default=0.9, help="share of routes the hot set covers")
    ap.add_argument("--experts", type=int, help="routed experts per layer, for dead-expert counts")
    ap.add_argument("--min-routes-per-expert", type=float, default=10.0)
    ap.add_argument("--out", help="write the full per-layer JSON here")
    a = ap.parse_args(argv)
    try:
        res = compare(read_trace(a.ref), read_trace(a.arm), a.jsd_threshold, a.hot, a.experts,
                      a.min_routes_per_expert)
    except (TraceError, OSError, json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"ROUTER_DRIFT: ERROR {e}")
        return 2
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    for x in res["layers"]:
        print(json.dumps(x))
    s = res["summary"]
    tail = f" mean_topk_overlap={s['mean_topk_overlap']}" if "mean_topk_overlap" in s else ""
    print(f"ROUTER_DRIFT: {s['verdict']} layers={s['layers']} flagged={s['flagged']} thin={s['thin']} "
          f"max_jsd={s['max_jsd']}@{s['max_jsd_layer']} min_hot_jaccard={s['min_hot_jaccard']}{tail}")
    return EXIT[s["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
