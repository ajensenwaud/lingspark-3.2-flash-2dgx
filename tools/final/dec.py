#!/usr/bin/env python3
"""dec.py LOG [LO HI]: a rank-0 serve log's drafted requests with prompts between LO and HI tokens (default
100000-140000), from the 'ling mtp' timing lines and the 'done ... rounds= accepted=' lines. Copy windows are the
16-row verifies of text copied from the context; MTP windows are the 1- and 2-draft ones."""
import re, sys

def parse(path):
    out, cur = [], {'v': {}, 'd': {}, 'k': []}
    for line in open(path, errors='replace'):
        m = re.search(r'verify rows (\d+): (\d+) calls, ([\d.]+) ms', line)
        if m: cur['v'][int(m[1])] = (int(m[2]), float(m[3])); continue
        m = re.search(r'draft depth (\d+): (\d+) calls, ([\d.]+) ms', line)
        if m: cur['d'][int(m[1])] = (int(m[2]), float(m[3])); continue
        m = re.search(r'\d+ drafts: windows by drafts kept 0\.\.\d+: \{ ([\d, ]+) \}', line)
        if m: cur['k'].append([int(x) for x in m[1].split(',')]); continue
        m = re.search(r'done \S+ prompt=(\d+) .*tokens=(\d+) sha=(\w+).*rounds=(\d+) accepted=(\d+)/(\d+).*decode=([\d.]+)', line)
        if m:
            p, t, sha, r, a, n, dec = m.groups()
            out.append(dict(prompt=int(p), tokens=int(t), sha=sha, rounds=int(r), acc=int(a), drafted=int(n),
                            dec=float(dec), **cur))
            cur = {'v': {}, 'd': {}, 'k': []}
    return out

def report(path, lo=100000, hi=140000):
    rs = [x for x in parse(path) if lo <= x['prompt'] <= hi]
    plain = [x for x in rs if x['drafted'] == 0]
    dr = [x for x in rs if x['drafted'] > 0]
    agg = dict(tok=0, dec=0.0, rounds=0, mtp_r=0, mtp_t=0, v={}, d={})
    for x in dr:
        mr = sum(sum(k) for k in x['k']); mt = sum(c * (i + 1) for k in x['k'] for i, c in enumerate(k))
        V = sum(c * ms for c, ms in x['v'].values()); D = sum(c * ms for c, ms in x['d'].values())
        print(f"  prompt {x['prompt']} sha {x['sha']}: {x['tokens'] / x['dec']:.2f} tok/s, {x['rounds']} rounds, "
              f"{x['tokens'] / x['rounds']:.2f} tok/round, {1000 * x['dec'] / x['rounds']:.1f} ms/round "
              f"(verify {V / x['rounds']:.1f}, draft {D / x['rounds']:.2f}); MTP windows {mr} giving {mt} tokens, "
              f"copy windows {x['rounds'] - mr} giving {x['tokens'] - mt}")
        agg['tok'] += x['tokens']; agg['dec'] += x['dec']; agg['rounds'] += x['rounds']
        agg['mtp_r'] += mr; agg['mtp_t'] += mt
        for kind in ('v', 'd'):
            for w, (c, ms) in x[kind].items():
                a = agg[kind].setdefault(w, [0, 0.0]); a[0] += c; a[1] += c * ms
    if not dr:
        print(f"  no drafted requests between {lo} and {hi} tokens"); return None
    cr = agg['rounds'] - agg['mtp_r']; ct = agg['tok'] - agg['mtp_t']
    v = {w: (c, s / c) for w, (c, s) in agg['v'].items()}; d = {w: (c, s / c) for w, (c, s) in agg['d'].items()}
    print(f"  ALL {len(dr)} drafted: {agg['tok'] / agg['dec']:.2f} tok/s, {agg['tok'] / agg['rounds']:.3f} tok/round, "
          f"{1000 * agg['dec'] / agg['rounds']:.1f} ms/round; MTP {agg['mtp_t'] / agg['mtp_r']:.2f} tok/round over "
          f"{agg['mtp_r']} rounds; copy {ct} tokens in {cr} rounds; verify3 {v.get(3, (0, 0))[1]:.1f} ms, "
          f"verify16 {v.get(16, (0, 0))[1]:.1f} ms, draft2 {d.get(2, (0, 0))[1]:.2f} ms; "
          f"plain shas {' '.join(x['sha'] for x in plain)}")
    return dict(agg=agg, v=v, d=d)

if __name__ == '__main__':
    a = sys.argv[1:]
    lo, hi = (int(a[1]), int(a[2])) if len(a) >= 3 else (100000, 140000)
    report(a[0], lo, hi)
