#!/usr/bin/env python3
"""Pool the pack's per-row scores against the FP8 teacher by domain: KL, top-1, perplexity, beside the floor.
Run in gx11:~/ling32qg (score.log, score/pack.jsonl, teacher/meta.json)."""
import collections, json, math, re

kl, t1 = collections.defaultdict(list), collections.defaultdict(list)
for line in open("score.log"):
    m = re.match(r"\[score\] row (\d+) \((\w+)\): (\d+) positions, KL ([\d.]+), top-1 ([\d.]+)", line)
    if m:
        kl[m[2]].append(float(m[4]))
        t1[m[2]].append(float(m[5]))
nll = collections.defaultdict(lambda: [0.0, 0])
for line in open("score/pack.jsonl"):
    r = json.loads(line)
    nll[r["domain"]][0] -= r["true"]
    nll[r["domain"]][1] += 1
t = json.load(open("teacher/meta.json"))
for d in ("wiki", "code", "agent"):
    tp = t["domains"][d]["ppl_pack_positions"]
    pp = math.exp(nll[d][0] / nll[d][1])
    f = t["floor_exact"][d]
    print(f"{d:5s} rows {len(kl[d]):3d}  KL {sum(kl[d]) / len(kl[d]):.4f}  top-1 {sum(t1[d]) / len(t1[d]):.4f}  "
          f"PPL teacher {tp:.4f} pack {pp:.4f} ({100 * (pp / tp - 1):+.1f}%)  floor KL {f['kl_mean']:.4f} "
          f"top-1 {f['top1']:.4f}")
