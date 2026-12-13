#!/usr/bin/env python3
"""mtpft.py: fine-tune Ling-3.2-flash's MTP layer (layer 72) on the TFQ6 pack's own next-token distributions.

The MTP layer drafts token t+2 from the main model's final-norm hidden row at t and token t+1 (DeepSeek-V3's form:
enorm(embed) | hnorm(hidden) -> eh_proj -> one MLA + MoE layer -> final_layernorm -> the shared lm_head). The pack's
dump (`tf-cuda-test ling-tp --dump`, ling_dump.zig) holds, per position, that hidden row and the pack's top-32
next-token log-probabilities. Training minimises KL(pack's distribution of token t+2 || the MTP layer's) over the
layer's non-expert tensors; the routed experts, the embedding and lm_head stay frozen. An optional depth-2 term
chains the layer's own output row with token t+2, as a decode round's second draft does.

Subcommands:
  extract  (gx11)  layer 72's tensors, the embedding and lm_head from the FP8 checkpoint into one safetensors file
  parity           the torch layer's drafts against TensorFold's own MTP rows (a dump made with --mtp)
  train            eval, train, eval, then write the trained tensors (bf16 and FP8 with block scales) by checkpoint name
All tensors keep the checkpoint's names (model.layers.72.*), so the output drops into a checkpoint overlay.
"""
import argparse, glob, json, math, os, struct, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

L = "model.layers.72."
D, H, NOPE, ROPE, VD, LAT, QL = 4096, 64, 128, 64, 128, 512, 1536
E, TOPK, NG, KG, SCALE, THETA, EPS = 512, 8, 8, 4, 2.5, 6.0e6, 1e-6
NORMS = ["enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "final_layernorm",
         "attention.q_a_layernorm", "attention.kv_a_layernorm"]
LINS = ["eh_proj", "attention.q_a_proj", "attention.q_b_proj", "attention.kv_a_proj_with_mqa", "attention.kv_b_proj",
        "attention.g_proj", "attention.dense", "mlp.gate", "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj",
        "mlp.shared_experts.down_proj"]


# ---------------------------------------------------------------- checkpoint
def deq(w, s):
    """FP8 [out, in] with 128x128 block scales (weight_scale_inv) -> float32."""
    if s is None:
        return w.float()
    o, i = w.shape
    s = s.float().repeat_interleave(128, 0)[:o].repeat_interleave(128, 1)[:, :i]
    return w.float() * s


def quant(w):
    """float -> FP8 e4m3 [out, in] and its 128x128 block weight_scale_inv, the checkpoint's own layout."""
    o, i = w.shape
    bo, bi = math.ceil(o / 128), math.ceil(i / 128)
    p = F.pad(w.float(), (0, bi * 128 - i, 0, bo * 128 - o)).view(bo, 128, bi, 128)
    s = (p.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    q = (p / s[:, None, :, None]).clamp(-448, 448).view(bo * 128, bi * 128)[:o, :i].to(torch.float8_e4m3fn)
    return q.contiguous(), s.float().contiguous()


def extract(a):
    from safetensors import safe_open
    idx = json.load(open(f"{a.ckpt}/model.safetensors.index.json"))["weight_map"]
    want = [k for k in idx if k.startswith(L)] + ["model.word_embeddings.weight", "lm_head.weight", "model.norm.weight"]
    out = {}
    for f in sorted({idx[k] for k in want}):
        with safe_open(f"{a.ckpt}/{f}", "pt") as h:
            for k in want:
                if idx[k] == f:
                    out[k] = h.get_tensor(k)
    save_file(out, a.out)
    print(f"{len(out)} tensors -> {a.out}")


# ---------------------------------------------------------------- the layer
def rms(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(z, pos):
    """TensorFold's rope (cpu_mla.zig): pairs (2i, 2i+1) rotate, out as [evens' | odds'] halves."""
    i = torch.arange(ROPE // 2, device=z.device, dtype=torch.float64)
    ang = pos.double()[:, None] / THETA ** (2 * i / ROPE)
    c, s = ang.cos().float(), ang.sin().float()
    while c.dim() < z.dim():
        c, s = c[:, None], s[:, None]
    a, b = z[..., 0::2], z[..., 1::2]
    return torch.cat([a * c - b * s, b * c + a * s], -1)


class Mtp(torch.nn.Module):
    def __init__(self, sd, dev, train_shared=True):
        super().__init__()
        self.p = torch.nn.ParameterDict()
        for n in NORMS:
            self.p[n.replace(".", "__")] = torch.nn.Parameter(sd[L + n + ".weight"].float().to(dev))
        for n in LINS:
            w = deq(sd[L + n + ".weight"], sd.get(L + n + ".weight_scale_inv"))
            train = train_shared or "shared_experts" not in n
            self.p[n.replace(".", "__")] = torch.nn.Parameter(w.to(dev), requires_grad=train)
        self.bias = sd[L + "mlp.gate.expert_bias"].float().to(dev)  # picks experts only: no gradient reaches it
        self.embed = sd["model.word_embeddings.weight"].to(dev, torch.bfloat16)
        self.head = sd["lm_head.weight"].to(dev, torch.bfloat16)
        ex = lambda part: torch.stack([sd[f"{L}mlp.experts.{e}.{part}.weight"] for e in range(E)]).to(dev)
        sc = lambda part: torch.stack([sd[f"{L}mlp.experts.{e}.{part}.weight_scale_inv"] for e in range(E)]).to(dev)
        self.ew = {k: (ex(k), sc(k)) for k in ("gate_proj", "up_proj", "down_proj")}

    def w(self, n):
        return self.p[n.replace(".", "__")]

    def lin(self, n, x):
        return F.linear(x.to(torch.bfloat16), self.w(n).to(torch.bfloat16)).float()

    def attn(self, xn, pos, prev=None):
        T = xn.shape[0]
        q = self.lin("attention.q_b_proj", rms(self.lin("attention.q_a_proj", xn), self.w("attention.q_a_layernorm")))
        q = q.view(T, H, NOPE + ROPE)
        kv = self.lin("attention.kv_a_proj_with_mqa", xn)
        lat = rms(kv[:, :LAT], self.w("attention.kv_a_layernorm"))
        kr = rope(kv[:, None, LAT:], pos).expand(T, H, ROPE)
        kvb = self.lin("attention.kv_b_proj", lat).view(T, H, NOPE + VD)
        k = torch.cat([kvb[..., :NOPE], kr], -1)
        v = kvb[..., NOPE:]
        q = torch.cat([q[..., :NOPE], rope(q[..., NOPE:], pos)], -1)
        bf = lambda t: t.transpose(0, 1)[None].to(torch.bfloat16)
        if prev is None:
            o = F.scaled_dot_product_attention(bf(q), bf(k), bf(v), is_causal=True, scale=(NOPE + ROPE) ** -0.5)
        else:  # a depth-2 row at t: the depth-1 keys at positions <= t, then its own
            k1, v1 = prev
            i = torch.arange(T, device=xn.device)
            m = torch.cat([i[None, :] <= i[:, None], i[None, :] == i[:, None]], 1)
            o = F.scaled_dot_product_attention(bf(q), bf(torch.cat([k1[:T], k])), bf(torch.cat([v1[:T], v])),
                                               attn_mask=m, scale=(NOPE + ROPE) ** -0.5)
        o = o[0].transpose(0, 1).float() * torch.sigmoid(self.lin("attention.g_proj", xn))[..., None]
        return self.lin("attention.dense", o.reshape(T, H * VD)), (k, v)

    def experts(self, xn, ids, wt):
        out = torch.zeros_like(xn)
        flat = ids.flatten()
        for e in torch.unique(flat).tolist():
            r = (flat == e).nonzero()[:, 0]
            t = r // TOPK
            x = xn[t].to(torch.bfloat16)
            g, u, d = (deq(*[w[e] for w in self.ew[k]]).to(torch.bfloat16) for k in ("gate_proj", "up_proj", "down_proj"))
            y = F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d).float()
            out.index_add_(0, t, y * wt.flatten()[r, None])
        return out

    def moe(self, xn):
        score = torch.sigmoid(F.linear(xn.float(), self.w("mlp.gate").float()))
        with torch.no_grad():
            ch = (score + self.bias).view(-1, NG, E // NG)
            gs = ch.topk(2, -1).values.sum(-1)
            keep = torch.zeros_like(gs).scatter_(1, gs.topk(KG, -1).indices, 1.0)
            ch = ch.masked_fill(keep[..., None] == 0, float("-inf")).view(-1, E)
            ids = ch.topk(TOPK, -1).indices
        wt = score.gather(1, ids)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * SCALE
        routed = checkpoint(self.experts, xn, ids, wt, use_reentrant=False)  # the experts' weights again in backward
        sh = lambda n: self.lin("mlp.shared_experts." + n, xn)
        return routed + self.lin("mlp.shared_experts.down_proj", F.silu(sh("gate_proj")) * sh("up_proj"))

    def forward(self, hidden, nxt, pos, prev=None):
        """Rows of (hidden at t, token t+1) at MTP positions `pos` -> the final-norm rows lm_head reads, keys."""
        e = rms(self.embed[nxt], self.w("enorm"))
        h = rms(hidden, self.w("hnorm"))
        x = self.lin("eh_proj", torch.cat([e, h], -1))
        a, kv = self.attn(rms(x, self.w("input_layernorm")), pos, prev)
        x = x + a
        x = x + self.moe(rms(x, self.w("post_attention_layernorm")))
        return rms(x, self.w("final_layernorm")), kv


def head_loss(head, rows, top, lp, chunk=1024):
    """KL(target top-K plus its tail || the layer's), the layer's top-1 == the target's top-1, and its top-K."""
    def one(r, t, l):
        lq = F.log_softmax(F.linear(r.to(torch.bfloat16), head).float(), -1)
        lqt = lq.gather(1, t)
        pt = l.exp()
        ptail = (1 - pt.sum(1)).clamp_min(1e-8)
        qtail = (1 - lqt.exp().sum(1)).clamp_min(1e-8)
        kl = (pt * (l - lqt)).sum(1) + ptail * (ptail.log() - qtail.log())
        return kl, (lq.argmax(1) == t[:, 0]).float(), lq.topk(top.shape[1], -1)
    kls, agree, tops = [], [], []
    for i in range(0, rows.shape[0], chunk):
        sl = slice(i, i + chunk)
        kl, ag, tk = checkpoint(one, rows[sl], top[sl], lp[sl], use_reentrant=False)
        kls.append(kl), agree.append(ag), tops.append(tk.indices)
    return torch.cat(kls), torch.cat(agree), torch.cat(tops)


# ---------------------------------------------------------------- data
def read_dump(path):
    b = np.memmap(path, np.uint8, mode="r")
    assert bytes(b[:8]) == b"TFLMD001", path
    n, d, k, mtp = (int(x) for x in np.frombuffer(b[8:24], np.uint32))
    o, out = 24, {}
    for name, dt, shape in [("ids", np.uint32, (n,)), ("hidden", np.int16, (n, d)), ("top", np.uint32, (n, k)),
                            ("lp", np.float32, (n, k))] + ([("mtop", np.uint32, (n, k)), ("mlp", np.float32, (n, k))] if mtp else []):
        c = int(np.prod(shape))
        out[name] = np.frombuffer(b, dt, c, o).reshape(shape)
        o += c * np.dtype(dt).itemsize
    return out


def masks(seqs_dir):
    """Per sequence index: its assistant-token mask (make_data.py's mask.bin), or None without seqs_dir."""
    if not seqs_dir:
        return None
    raw, m = open(f"{seqs_dir}/seqs.bin", "rb").read(), np.fromfile(f"{seqs_dir}/mask.bin", np.uint8)
    out, o, mo = [], 0, 0
    while o < len(raw):
        n = struct.unpack_from("<I", raw, o)[0]
        out.append(m[mo:mo + n])
        o, mo = o + 4 + 4 * n, mo + n
    return out


def batch(d, dev, depth2):
    t = lambda x, dt=None: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    n = d["ids"].shape[0]
    hid = t(d["hidden"][: n - 2]).view(torch.bfloat16)  # rows t = 0 .. n-3: hidden t, token t+1 -> target row t+1
    ids = t(d["ids"].astype(np.int64))
    return hid, ids, t(d["top"].astype(np.int64)), t(d["lp"])


def step(m, d, dev, depth2, weight=None):
    """One sequence: depth-1 rows t = 0 .. n-3 (target: the pack's row t+1); depth-2 rows t = 0 .. n-4 (row t+2)."""
    hid, ids, top, lp = batch(d, dev, depth2)
    n = ids.shape[0]
    pos = torch.arange(n - 2, device=dev)
    rows, kv = m(hid.float(), ids[1:n - 1], pos)
    kl, ag, _ = head_loss(m.head, rows, top[1:n - 1], lp[1:n - 1])
    w = torch.ones_like(kl) if weight is None else weight[2:n].to(kl)
    loss, out = (kl * w).sum() / w.sum(), {"kl1": kl.mean().item(), "top1": ag.mean().item()}
    if depth2 > 0 and n > 4:
        rows2, _ = m(rows[: n - 3], ids[2:n - 1], pos[: n - 3] + 1, prev=kv)
        kl2, ag2, _ = head_loss(m.head, rows2, top[2:n - 1], lp[2:n - 1])
        loss = loss + depth2 * (kl2 * w[1:]).sum() / w[1:].sum()
        out.update(kl2=kl2.mean().item(), top1_d2=ag2.mean().item())
    return loss, out


@torch.no_grad()
def evaluate(m, files, dev, depth2, tag):
    acc = {}
    for f in files:
        _, o = step(m, read_dump(f), dev, depth2)
        for k, v in o.items():
            acc.setdefault(k, []).append(v)
    r = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
    print(f"EVAL {tag} over {len(files)} sequences: {r}", flush=True)
    return r


def load(a, dev):
    sd = load_file(a.src)
    m = Mtp(sd, dev, train_shared=not a.freeze_shared)
    return m, sd


# ---------------------------------------------------------------- subcommands
@torch.no_grad()
def parity(a):
    dev = "cuda"
    m, _ = load(a, dev)
    res = []
    for f in sorted(glob.glob(f"{a.heldout}/*.bin"))[: a.n]:
        d = read_dump(f)
        assert "mtop" in d, "parity needs a dump made with --mtp"
        hid, ids, top, lp = batch(d, dev, 0)
        n = ids.shape[0]
        rows, _ = m(hid.float(), ids[1:n - 1], torch.arange(n - 2, device=dev))
        mtop = torch.from_numpy(d["mtop"][: n - 2].astype(np.int64)).to(dev)
        mlp = torch.from_numpy(np.ascontiguousarray(d["mlp"][: n - 2])).to(dev)
        ok = mlp.abs().sum(1) > 0  # rows TensorFold dumped (chunk ends and the last row are zero)
        kl, ag, tk = head_loss(m.head, rows[ok], mtop[ok], mlp[ok])  # KL(TF's MTP || torch's), top-1 equal
        tf_agree = (mtop[ok][:, 0] == top[1:n - 1][ok][:, 0]).float().mean().item()
        pt_agree = (tk[:, 0] == top[1:n - 1][ok][:, 0]).float().mean().item()
        res.append({"file": os.path.basename(f), "rows": int(ok.sum()), "kl_tf_torch": kl.mean().item(),
                    "top1_tf_eq_torch": ag.mean().item(), "tf_vs_pack": tf_agree, "torch_vs_pack": pt_agree})
        print("PARITY", json.dumps(res[-1]), flush=True)
    print("PARITY MEAN", json.dumps({k: round(float(np.mean([r[k] for r in res])), 4) for k in res[0] if k != "file"}))


def write(m, sd, out):
    bf, f8 = {}, {}
    for n in NORMS + LINS:
        key = L + n + ".weight"
        w = m.w(n).detach().float().cpu()
        bf[key] = w.to(torch.bfloat16)
        if L + n + ".weight_scale_inv" in sd:  # FP8 in the checkpoint: FP8 again with fresh block scales
            f8[key], f8[L + n + ".weight_scale_inv"] = quant(w)
        else:
            f8[key] = w.to(sd[key].dtype)
    bf[L + "mlp.gate.expert_bias"] = f8[L + "mlp.gate.expert_bias"] = sd[L + "mlp.gate.expert_bias"]
    save_file(bf, f"{out}/mtp72-trained-bf16.safetensors")
    save_file(f8, f"{out}/mtp72-trained-fp8.safetensors")
    print(f"wrote {out}/mtp72-trained-bf16.safetensors and -fp8 ({len(f8)} tensors)")


def train(a):
    dev = "cuda"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    m, sd = load(a, dev)
    files = sorted(glob.glob(f"{a.dumps}/*.bin"))
    val, tr = files[: a.val], files[a.val:]
    held = sorted(glob.glob(f"{a.heldout}/*.bin"))[: a.held] if a.heldout else []
    mk = masks(a.seqs)
    log = {"args": vars(a), "before": {"val": evaluate(m, val, dev, a.depth2, "before val")}}
    if held:
        log["before"]["heldout"] = evaluate(m, held, dev, a.depth2, "before held-out")
    params = [p for p in m.p.values() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    total = a.steps or a.epochs * len(tr) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    rng, t0, s, k = np.random.default_rng(a.seed), time.time(), 0, 0
    order = np.concatenate([rng.permutation(len(tr)) for _ in range(max(1, math.ceil(total * a.accum / len(tr))))])
    run = {}
    while s < total:
        f = tr[order[k]]
        k += 1
        wt = None
        if mk is not None:
            msk = torch.from_numpy(mk[int(os.path.basename(f)[:5])].astype(np.float32))
            wt = msk + a.other_weight * (1 - msk)
        loss, o = step(m, read_dump(f), dev, a.depth2, wt)
        (loss / a.accum).backward()
        for key, v in o.items():
            run.setdefault(key, []).append(v)
        if k % a.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        s += 1
        if s % a.log_every == 0 or s == total:
            r = {key: round(float(np.mean(v)), 4) for key, v in run.items()}
            print(f"step {s}/{total} lr {sched.get_last_lr()[0]:.2e} {r} {time.time() - t0:.0f} s", flush=True)
            run = {}
    log["after"] = {"val": evaluate(m, val, dev, a.depth2, "after val")}
    if held:
        log["after"]["heldout"] = evaluate(m, held, dev, a.depth2, "after held-out")
    if total > 0:
        write(m, sd, a.out)
    json.dump(log, open(f"{a.out}/train-log.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--ckpt", required=True)
    x.add_argument("--out", required=True)
    for name in ("parity", "train"):
        p = sub.add_parser(name)
        p.add_argument("--src", required=True, help="extract's file: layer 72, embedding, lm_head")
        p.add_argument("--heldout", default="", help="a dump dir of the held-out rows (with --mtp for parity)")
        p.add_argument("--freeze-shared", action="store_true")
    p = sub.choices["parity"]
    p.add_argument("--n", type=int, default=4)
    t = sub.choices["train"]
    t.add_argument("--dumps", required=True)
    t.add_argument("--seqs", default="", help="make_data.py's output (mask.bin): assistant tokens weigh 1")
    t.add_argument("--out", required=True)
    t.add_argument("--other-weight", type=float, default=0.25, help="the loss weight of non-assistant tokens")
    t.add_argument("--depth2", type=float, default=0.3)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--steps", type=int, default=0, help="optimiser steps (0: epochs' worth)")
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--warmup", type=int, default=30)
    t.add_argument("--val", type=int, default=40)
    t.add_argument("--held", type=int, default=148)
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"extract": extract, "parity": parity, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
