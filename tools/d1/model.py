"""Price block drafting for Ling-3.2-flash from the one-GPU slice runs in results/d1 (vcost.sh logs).

Whole model at TP=1: slice 0-11 plus 7.5 times (slice 0-19 less slice 0-11), since layers 12-71 are 7.5 groups of
8 layers like 12-19 (7 KDA and 1 MLA each). A TP=2 rank reads half of every layer's weights and heads, so a rank's
extra time for extra rows is half the TP=1 extra. Served rounds are the measured one-stream rounds with today's
drafting and 3-row verify taken out and the block's verify and drafter put in.
"""
import re, sys, os

D = os.path.join(os.path.dirname(__file__), "..", "..", "results", "d1")

def med(tag):
    p = os.path.join(D, tag + ".log")
    if not os.path.exists(p): return None
    return {int(n): float(m) for n, m in re.findall(r"verify of (\d+) rows: median ([\d.]+) ms", open(p).read())}

sA, sB, rA, dA = med("sA"), med("sB"), med("rA"), med("dA")
rows = range(1, 10)
W = {n: sA[n] + 7.5 * (sB[n] - sA[n]) for n in rows}          # whole model, TP=1, ms
R = {n: (W[n] - W[1]) / 2 for n in rows}                       # a rank's extra over one row, ms

# served one-stream facts (results/s8, results/s1): tok/s and tokens a round
PLAIN, PLAIN128 = 1000 / 26.1, 1000 / 23.7                      # ms a token, plain
TAU = 2.27                                                      # MTP tokens a round, 2 drafts
T_MTP, T_MTP128 = 1000 * TAU / 41.3, 1000 * TAU / 35.9          # ms a drafted round
DRAFT, DRAFT128 = 0.9 + 2 * 2.25, 0.9 + 2 * 2.25 + 0.1          # MTP drafting a round (window 8,192 at depth)
HOST = 0.9                                                      # a round's fixed draft-side cost, kept

# depth: the one MLA layer in slice 0-11 at 131,072 keys less the same slice at 2,048 (random drafts both), x9 / 2
depth = {}
if dA:
    known = sorted(dA)
    ex = {n: dA[n] - rA[n] for n in known}
    for n in rows:
        lo = max(k for k in known if k <= n); hi = min(k for k in known if k >= n)
        e = ex[lo] if lo == hi else ex[lo] + (ex[hi] - ex[lo]) * (n - lo) / (hi - lo)
        depth[n] = 9 * e / 2
R128 = {n: R[n] + (depth[n] - depth[1] if depth else float("nan")) for n in rows}

def served(n, deep=False):
    r = R128 if deep else R
    return (PLAIN128 if deep else PLAIN) + r[n]

print("rows | slice 0-11 | slice 0-19 | random 0-11 | deep 0-11 | whole TP=1 | rank extra | rank extra 128K | served short | served 128K")
for n in rows:
    g = lambda d: f"{d[n]:.2f}" if d and n in d else "-"
    print(f"{n} | {g(sA)} | {g(sB)} | {g(rA)} | {g(dA)} | {W[n]:.1f} | {R[n]:.2f} | {R128[n]:.2f} | {served(n):.1f} | {served(n, True):.1f}")
print(f"check: modelled MTP round short {PLAIN + R[3] + DRAFT:.1f} against measured {T_MTP:.1f};"
      f" 128K {PLAIN128 + R128[3] + DRAFT128:.1f} against {T_MTP128:.1f}")
if depth: print(f"check: plain depth cost a token, modelled {depth[1]:.2f} ms against served {PLAIN128 - PLAIN:.2f}")

print("\nblock B | X ms | round short | tokens needed short | round 128K | tokens needed 128K | ceiling B+1")
for B in (4, 6, 8):
    for X in (1, 3, 6):
        out = []
        for deep in (False, True):
            T0, r, d = (T_MTP128, R128, DRAFT128) if deep else (T_MTP, R, DRAFT)
            T = T0 - r[3] - d + r[B + 1] + HOST + X
            out += [T, TAU * T / T0]
        print(f"{B} | {X} | {out[0]:.1f} | {out[1]:.2f} | {out[2]:.1f} | {out[3]:.2f} | {B + 1}")
