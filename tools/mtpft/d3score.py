#!/usr/bin/env python3
"""d3score.py: how often the MTP layer's first, second and third drafts would be kept, on the held-out dumps.

The same layer and scorer as `mtpft.py train`'s evaluation (a draft counts when the layer's top-1 equals the pack's
top-1 for that token), carried one depth further. A depth-3 row reads the depth-2 row's output and the next token, and
attends to the depth-1 keys up to its position plus its own depth-2 and depth-3 keys, as a decode round's third draft
does.

Reported, greedy:
  marg_dj   the scorer's own figure: depth j fed the text's tokens, over every row (78% and 62% for j = 1, 2)
  chain     P(d1), P(d2 | d1 kept), P(d3 | d1, d2 kept): a row counts at depth j only when the earlier drafts were kept
            and the text's tokens equal them, so the layer reads what a served round would feed it
Sampled, at each temperature and at the served settings (1.0, top-k 20, top-p 0.95): the pack's probability of the draft (exact verify keeps a draft with that probability),
from the pack's top 32 renormalised at the temperature, weighted along the chain the same way.

  python3 d3score.py --src mtp72.safetensors [--trained run1/mtp72-trained-bf16.safetensors] --heldout heldout \
    --out d3/ft.json
"""
import argparse, glob, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mtpft as M  # noqa: E402

TEMPS = (1.0, 0.8, 0.7, 0.6)


def attn(self, xn, pos, prev=None):
    """mtpft's attention with prev a list of (k, v): the first depth's keys up to each row, later depths' at the row."""
    T = xn.shape[0]
    q = self.lin("attention.q_b_proj", M.rms(self.lin("attention.q_a_proj", xn), self.w("attention.q_a_layernorm")))
    q = q.view(T, M.H, M.NOPE + M.ROPE)
    kv = self.lin("attention.kv_a_proj_with_mqa", xn)
    lat = M.rms(kv[:, :M.LAT], self.w("attention.kv_a_layernorm"))
    kr = M.rope(kv[:, None, M.LAT:], pos).expand(T, M.H, M.ROPE)
    kvb = self.lin("attention.kv_b_proj", lat).view(T, M.H, M.NOPE + M.VD)
    k = torch.cat([kvb[..., :M.NOPE], kr], -1)
    v = kvb[..., M.NOPE:]
    q = torch.cat([q[..., :M.NOPE], M.rope(q[..., M.NOPE:], pos)], -1)
    bf = lambda t: t.transpose(0, 1)[None].to(torch.bfloat16)
    sc = (M.NOPE + M.ROPE) ** -0.5
    if prev is None:
        o = F.scaled_dot_product_attention(bf(q), bf(k), bf(v), is_causal=True, scale=sc)
    else:
        prev = [prev] if isinstance(prev, tuple) else prev
        i = torch.arange(T, device=xn.device)
        eye = i[None, :] == i[:, None]
        ks = [prev[0][0][:T]] + [p[0][:T] for p in prev[1:]] + [k]
        vs = [prev[0][1][:T]] + [p[1][:T] for p in prev[1:]] + [v]
        m = torch.cat([i[None, :] <= i[:, None]] + [eye] * len(prev), 1)
        o = F.scaled_dot_product_attention(bf(q), bf(torch.cat(ks)), bf(torch.cat(vs)), attn_mask=m, scale=sc)
    o = o[0].transpose(0, 1).float() * torch.sigmoid(self.lin("attention.g_proj", xn))[..., None]
    return self.lin("attention.dense", o.reshape(T, M.H * M.VD)), (k, v)


M.Mtp.attn = attn


def drafts(head, rows, chunk=1024):
    return torch.cat([F.linear(rows[i:i + chunk].to(torch.bfloat16), head).float().argmax(1)
                      for i in range(0, rows.shape[0], chunk)])


def ptemp(top, lp, d, temp):
    """The pack's probability of draft d at a temperature, from its top 32 (0 when d is outside them)."""
    lpt = lp / temp
    p = torch.softmax(lpt, 1) if temp != 1.0 else lp.exp()
    return (p * (top == d[:, None])).sum(1)


def pserved(top, lp, d, k=20, top_p=0.95):
    """The same at the served sampling settings: temperature 1.0, top-k 20, then top-p 0.95."""
    lps, i = lp.sort(1, descending=True)
    ts, p = top.gather(1, i)[:, :k], torch.softmax(lps[:, :k], 1)
    p = p * ((p.cumsum(1) - p) < top_p)
    p = p / p.sum(1, keepdim=True)
    return (p * (ts == d[:, None])).sum(1)


@torch.no_grad()
def score(m, d, dev):
    hid, ids, top, lp = M.batch(d, dev, 0)
    n = ids.shape[0]
    pos = torch.arange(n - 2, device=dev)
    r1, kv1 = m(hid.float(), ids[1:n - 1], pos)                              # t = 0..n-3 -> token t+2
    r2, kv2 = m(r1[: n - 3], ids[2:n - 1], pos[: n - 3] + 1, prev=kv1)       # t = 0..n-4 -> token t+3
    r3, _ = m(r2[: n - 4], ids[3:n - 1], pos[: n - 4] + 2, prev=[kv1, kv2])  # t = 0..n-5 -> token t+4
    T = n - 4
    ds = [drafts(m.head, r[:T]) for r in (r1, r2, r3)]
    tg = [top[j:j + T] for j in (1, 2, 3)]
    lg = [lp[j:j + T] for j in (1, 2, 3)]
    hit = [(ds[j] == tg[j][:, 0]) for j in range(3)]
    fed2, fed3 = ids[2:2 + T] == ds[0], ids[3:3 + T] == ds[1]  # the text's token equals the earlier draft
    out = {"rows": T}
    for j in range(3):
        out[f"marg_d{j + 1}"] = hit[j].float().sum().item()
    c1 = torch.ones_like(hit[0])
    c2 = hit[0] & fed2
    c3 = c2 & hit[1] & fed3
    for j, c in enumerate((c1, c2, c3)):
        out[f"g_n{j + 1}"] = c.float().sum().item()
        out[f"g_k{j + 1}"] = (c & hit[j]).float().sum().item()
    for temp in TEMPS + ("served",):
        p = [pserved(tg[j], lg[j], ds[j]) if temp == "served" else ptemp(tg[j], lg[j], ds[j], temp) for j in range(3)]
        w2 = p[0] * fed2
        w3 = w2 * p[1] * fed3
        out[f"s{temp}"] = [p[0].sum().item(), 0.0 + T, (w2 * p[1]).sum().item(), w2.sum().item(),
                           (w3 * p[2]).sum().item(), w3.sum().item()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--trained", default="", help="mtpft.py train's bf16 output, laid over --src")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=148)
    a = ap.parse_args()
    sd = load_file(a.src)
    if a.trained:
        for k, v in load_file(a.trained).items():
            sd[k] = v
            if k.endswith(".weight"):
                sd.pop(k[:-len(".weight")] + ".weight_scale_inv", None)  # bf16 now: no FP8 block scales
    m = M.Mtp(sd, "cuda")
    m.eval()
    files = sorted(glob.glob(f"{a.heldout}/*.bin"))[: a.n]
    per, t0 = [], time.time()
    for i, f in enumerate(files):
        r = score(m, M.read_dump(f), "cuda")
        r["file"] = os.path.basename(f)
        per.append(r)
        if i % 10 == 0:
            print(f"{i + 1}/{len(files)} {time.time() - t0:.0f} s", flush=True)
    S = lambda k: sum(r[k] for r in per)
    res = {"layer": a.trained or a.src, "sequences": len(per), "rows": S("rows"),
           "marg_seqmean": {f"d{j}": float(np.mean([r[f"marg_d{j}"] / r["rows"] for r in per])) for j in (1, 2, 3)},
           "greedy_chain": {f"d{j}": S(f"g_k{j}") / S(f"g_n{j}") for j in (1, 2, 3)},
           "greedy_chain_rows": {f"d{j}": S(f"g_n{j}") for j in (1, 2, 3)}}
    for temp in TEMPS + ("served",):
        v = np.sum([r[f"s{temp}"] for r in per], 0)
        res[f"sampled_t{temp}"] = {"d1": v[0] / v[1], "d2": v[2] / v[3], "d3": v[4] / v[5]}
    for key in [k for k in res if k == "greedy_chain" or k.startswith("sampled")]:
        c = res[key]
        res[key]["tokens_2"] = 1 + c["d1"] + c["d1"] * c["d2"]
        res[key]["tokens_3"] = res[key]["tokens_2"] + c["d1"] * c["d2"] * c["d3"]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"summary": res, "per_file": per}, open(a.out, "w"), indent=1)
    print("D3SCORE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
