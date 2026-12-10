#!/usr/bin/env python3
"""kcat.py DB [--names] [--skip N]: a ling-tp nsys trace (sqlite) split into forwards at the embedding kernel.

Prints mean milliseconds a decode forward by category (kernel time, launches), the kernel sum, and the forward's wall
(first kernel start to last kernel end). The first forward (the prompt) and the next --skip forwards are dropped.
--names: also the 45 heaviest kernel names by grid, with their category, to check the mapping.
"""
import argparse, re, sqlite3, statistics, collections

CATS = [  # first match wins
    ("window commit", r"replay|conv_shift|convshift|rewind"),
    ("experts", r"tfq6_moe"),
    ("projections", r"tfq6_decode|tfq6_reduce_sv|tfq6_fwht|tfq6_prefill|tfq6_rmsnorm"),
    ("router", r"router|select|topk|route"),
    ("KDA recurrence", r"kda"),
    ("MLA attention", r"mla|attn|latent|rope|absorb|expand|gate"),
    ("norms", r"rms|norm"),
    ("sampler", r"sampl|argmax|draw"),
    ("comm", r"tp_|gather|nccl|pack|roce"),
    ("glue", r"add|combine|copy|embed|swiglu"),
]


def cat(name, gx):
    low = name.lower()
    for c, pat in CATS:
        if re.search(pat, low):
            if c == "projections" and gx >= 600:
                return "head"
            return c
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--names", action="store_true")
    ap.add_argument("--skip", type=int, default=4)
    a = ap.parse_args()
    c = sqlite3.connect(a.db)
    rows = c.execute("""select k.start, k.end, s.value, k.gridX, k.gridY, k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k
                        join StringIds s on k.shortName = s.id order by k.start""").fetchall()
    fwd, cur = [], None
    for r in rows:
        if "embed" in r[2].lower():
            cur = []
            fwd.append(cur)
        if cur is not None:
            cur.append(r)
    fwd = fwd[1 + a.skip:]
    if not fwd:
        raise SystemExit("no decode forwards found (is there an embed kernel?)")
    n_mode = statistics.mode(len(f) for f in fwd)
    fwd = [f for f in fwd if len(f) == n_mode]
    by = collections.defaultdict(lambda: [0.0, 0])
    names = collections.defaultdict(lambda: [0.0, 0])
    walls, sums = [], []
    for f in fwd:
        tot = 0.0
        last_end = 0
        for st, en, name, gx, gy, gz in f:
            ms = (en - st) / 1e6
            k = cat(name, gx)
            if k != "window commit":
                tot += ms
                last_end = max(last_end, en)
            by[k][0] += ms
            by[k][1] += 1
            names[(name, gx, gy, gz)][0] += ms
            names[(name, gx, gy, gz)][1] += 1
        sums.append(tot)
        walls.append((last_end - f[0][0]) / 1e6)
    n = len(fwd)
    print(f"{a.db}: {n} forwards of {n_mode} kernels")
    for k, (ms, cnt) in sorted(by.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:16s} {ms / n:8.3f} ms  {cnt / n:7.1f} launches")
    print(f"  kernel sum {statistics.mean(sums):.2f} ms (median {statistics.median(sums):.2f}); "
          f"wall first-to-last kernel {statistics.mean(walls):.2f} ms (median {statistics.median(walls):.2f})")
    if a.names:
        for (name, gx, gy, gz), (ms, cnt) in sorted(names.items(), key=lambda kv: -kv[1][0])[:45]:
            print(f"  {ms / n:8.3f} ms {cnt / n:6.1f} x {ms / cnt * 1e3:8.1f} us grid {gx}x{gy}x{gz} [{cat(name, gx)}] {name[:60]}")


if __name__ == "__main__":
    main()
