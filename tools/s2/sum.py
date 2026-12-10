#!/usr/bin/env python3
"""sum.py RUNS PHASE [PHASE...]: tables from bat.sh's phases (mtp_probe.py's JSON and the rank-0 serve log).

Per phase: decode tok/s by prompt and arm (greedy, sampled), 2-stream aggregates, rounds / drafted / accepted, the
engine's verify ms by rows and draft ms by depth (call-weighted), and windows by drafts kept. Then, across the phases,
whether every (prompt, sampling) reply has one sha in all arms and phases (drafted == plain, graphed == eager, ...).
"""
import collections, json, os, re, sys


def load(d, name):
    p = os.path.join(d, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else []


def timing(log):
    ver, dr, kept = collections.defaultdict(lambda: [0, 0.0]), collections.defaultdict(lambda: [0, 0.0]), {}
    if not os.path.exists(log):
        return ver, dr, kept
    for line in open(log, errors="replace"):
        m = re.search(r"ling mtp timing: (verify rows|draft depth) (\d+): (\d+) calls, ([\d.]+) ms", line)
        if m:
            t = ver if m.group(1) == "verify rows" else dr
            n = int(m.group(3))
            t[int(m.group(2))][0] += n
            t[int(m.group(2))][1] += n * float(m.group(4))
        m = re.search(r"ling mtp: (\d+) drafts: windows by drafts kept 0\.\.\d+: \{ ([\d, ]+) \}", line)
        if m:
            h = [int(x) for x in m.group(2).split(",")]
            cur = kept.setdefault(int(m.group(1)), [0] * len(h))
            for i, v in enumerate(h):
                cur[i] += v
    return ver, dr, kept


def main():
    runs, phases = sys.argv[1], sys.argv[2:]
    shas = collections.defaultdict(lambda: collections.defaultdict(set))
    for ph in phases:
        d = os.path.join(runs, ph)
        print(f"== {ph}")
        for name in ("greedy", "sampled"):
            rows = load(d, name)
            by = collections.defaultdict(dict)
            for r in rows:
                by[r["prompt"]][r["arm"]] = r
                shas[(r["prompt"], name)][r["sha"]].add(f"{ph}/{r['arm']}")
            for p, arms in by.items():
                cells = []
                for arm, r in arms.items():
                    s = r.get("spec") or {}
                    cells.append(f"{arm} {r['decode_tps']:6.2f}" + (f" ({s.get('rounds')} rounds, {s.get('drafted')} drafted, {s.get('accepted')} kept)" if s.get("rounds") else ""))
                gain = ""
                if "mtp" in arms and "plain" in arms and arms["plain"]["decode_tps"]:
                    gain = f"  {100 * (arms['mtp']['decode_tps'] / arms['plain']['decode_tps'] - 1):+.0f}%"
                print(f"  {name:7s} {p:8s} " + " | ".join(cells) + gain)
        for name in ("two", "two-sampled"):
            rows = load(d, name)
            seen = set()
            for r in rows:
                shas[(r["prompt"], "greedy" if name == "two" else "sampled")][r["sha"]].add(f"{ph}/{name}/{r['arm']}")
                key = (r["arm"], r.get("aggregate_tps"))
                if key in seen:
                    continue
                seen.add(key)
                print(f"  {name:11s} {r['arm']:5s} aggregate {r.get('aggregate_tps')} tok/s ({r['prompt']} + next)")
        ver, dr, kept = timing(os.path.join(d, "serve-r0.log"))
        if ver:
            print("  verify ms by rows: " + ", ".join(f"{k}: {v[1] / v[0]:.2f} (n {v[0]})" for k, v in sorted(ver.items())))
        if dr:
            print("  draft ms by depth: " + ", ".join(f"{k}: {v[1] / v[0]:.2f} (n {v[0]})" for k, v in sorted(dr.items()) if k))
        for n, h in sorted(kept.items()):
            tot = sum(h)
            if tot:
                tail = [sum(h[i:]) / tot for i in range(1, len(h))]
                print(f"  {n} drafts: {tot} windows, kept 0..{n} {h}; share keeping >= i drafts: " + ", ".join(f"{x:.3f}" for x in tail))
    print("== one reply per (prompt, sampling) across arms and phases")
    bad = 0
    for (p, name), by in sorted(shas.items()):
        ok = len(by) == 1
        bad += not ok
        print(f"  {p:8s} {name:7s} {'same' if ok else 'DIFFER'}: " + "; ".join(f"{s} <- {len(w)} runs" + ("" if ok else f" {sorted(w)}") for s, w in by.items()))
    print(f"{'ALL SAME' if not bad else str(bad) + ' DIFFER'}")


if __name__ == "__main__":
    main()
