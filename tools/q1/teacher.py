#!/usr/bin/env python3
"""Q1 teacher: Ling-3.2-flash's FP8 source streamed module by module through exllamav3 on one GB10.

  python3 teacher.py FLAT_MODEL ROWS_JSONL OUT [--prompt 1024] [--floor 8] [--skip-module 30] [--limit N] [--dry]

FLAT_MODEL is make_flat.py's header copy (text_config lifted, 54 FP8 shards symlinked). exllamav3 dequantises each
128x128-block FP8 linear as its module loads; one module is resident at a time, applied to every sequence, then
unloaded. Calls as LingSpark 3.1's ling_ref_stream.py (params {"attn_mode": "flash_attn_nc"}, no cache, one sequence
at a time). TF32 off.

Sequences: every row of ROWS_JSONL (2,048 ids); for the noise floor the first --floor rows of each domain cut to
--floor-len ids (exllamav3 against itself on the same positions with a different sequence length); for the liveness
proof two wiki rows with module --skip-module passed through untouched.

Writes OUT/teacher.jsonl (kl_score.py position file: every position 1..T-1, true-token logprob, top-32),
OUT/floor.jsonl (the cut forwards, positions --prompt..floor_len-1, same format), OUT/lsm/<row>.npy (fp16
log-softmax of the rows that predict ids[--prompt:], the pack arm's positions, for exact full-vocabulary KL),
OUT/meta.json (per-domain NLL/PPL over all positions and over the pack's positions, exact floor KL/top-1, liveness
NLLs, versions, peak memory, wall time).
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

TOPK = 32


def lines(lsm, ids, lo, row, domain):
    T = ids.numel()
    tgt = ids[1:].to(lsm.device)
    true = lsm[:-1].gather(1, tgt[:, None])[:, 0]
    tv, ti = lsm[:-1].topk(TOPK, -1)
    tv, ti, tt = tv.cpu().tolist(), ti.cpu().tolist(), true.cpu().tolist()
    out = [json.dumps({"row": row, "domain": domain, "pos": p, "true": round(tt[p - 1], 6),
                       "top": [[ti[p - 1][j], round(tv[p - 1][j], 6)] for j in range(TOPK)]}) for p in range(lo, T)]
    return "\n".join(out) + "\n", true


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("rows")
    ap.add_argument("out")
    ap.add_argument("--prompt", type=int, default=1024)
    ap.add_argument("--floor", type=int, default=8)
    ap.add_argument("--floor-len", type=int, default=1536)
    ap.add_argument("--skip-module", type=int, default=30, help="module index (embedding = 0) skipped on 2 wiki rows")
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (test)")
    ap.add_argument("--arms", default="", help="ARM=FILE,...: each FILE lists tensor names taken from --override-dir")
    ap.add_argument("--override-dir", default="", help="safetensors dir of the pack's decoded tensors (tfq6_dense_dq.py)")
    ap.add_argument("--arm-rows", default="wiki:12,code:8,agent:4", help="first N rows of each domain for the arms")
    ap.add_argument("--arms-only", action="store_true", help="run only the arms (ARM=VARIANT_DIR from make_variant.py)")
    ap.add_argument("--base-dir", default="", help="the teacher run whose lsm/ the arms are scored against")
    ap.add_argument("--route-trace", default="", help="write the source's expert picks as TFQ --trace counts")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from exllamav3 import Config, Model

    out = Path(a.out)
    (out / "lsm").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = [json.loads(x) for x in Path(a.rows).read_text().splitlines() if x.strip()]
    if a.limit:
        rows = rows[: a.limit]
    config = Config.from_directory(a.model)
    model = Model.from_config(config)
    V = config.vocab_size
    P, FL = a.prompt, a.floor_len
    floor_rows = set()
    for d in ("wiki", "code", "agent"):
        floor_rows |= {r["row"] for r in [r for r in rows if r["domain"] == d][: a.floor]}
    skip_rows = [r["row"] for r in rows if r["domain"] == "wiki"][:2]
    seqs, dom = {}, {}
    for r in rows:  # a floor cut right after its row, so only one slice waits at the head
        dom[r["row"]] = r["domain"]
        seqs[r["row"]] = torch.tensor(r["ids"], dtype=torch.long)[None]
        if r["row"] in floor_rows:
            seqs[f"floor:{r['row']}"] = seqs[r["row"]][:, :FL]
    for row in skip_rows:
        seqs[f"skip:{row}"] = seqs[row]
    arms, arm_keys = {}, []
    if a.arms:
        from exllamav3.loader.safetensors import SafetensorsCollection, VariantSafetensorsCollection
        for spec in a.arms.split(","):
            name, f = spec.split("=")
            if Path(f).is_dir():  # a make_variant.py dir: the group's decoded tensors replace the source's
                c2 = Config.from_directory(a.model)
                c2.stc.add_tensor_files(f)
                keys = [x for x in (Path(f) / "names.txt").read_text().split() if x]
            else:
                keys = [x.strip() for x in Path(f).read_text().split() if x.strip()]
                c2 = Config.from_directory(a.model)
                v = VariantSafetensorsCollection(c2.stc)
                v.add_stc([f"{k}.*" for k in keys], SafetensorsCollection(a.override_dir))
                c2.stc = v
            arms[name] = {"model": Model.from_config(c2), "tensors": len(keys), "acc": {},
                          "lsm": Path(a.base_dir or a.out) / "lsm"}
            print(f"[teacher] arm {name}: {len(keys)} tensors from {a.override_dir}", flush=True)
        for spec in a.arm_rows.split(","):
            d, n = spec.split(":")
            arm_keys += [r["row"] for r in rows if r["domain"] == d][: int(n)]
    nmod = model.logit_layer_idx + 1
    sm = model.modules[a.skip_module]
    print(f"[teacher] {len(rows)} rows, {len(floor_rows)} floor and {len(skip_rows)} skip sequences; {nmod} modules "
          f"(first block {model.first_block_idx}, head {model.logit_layer_idx}); skipped module {a.skip_module}: "
          f"{type(sm).__name__} {getattr(sm, 'key', '')}", flush=True)
    if a.dry:
        return
    dev = torch.device("cuda:0")
    params = {k: {"attn_mode": "flash_attn_nc", "dev_cache": None} for k in seqs}
    x = {k: model.prepare_inputs(v, params[k]) for k, v in seqs.items()}
    ft, ff = open(out / "teacher.jsonl", "w"), open(out / "floor.jsonl", "w")
    nll, floor, live, pending = {}, {}, {}, {}
    counts, cur = {}, [None]  # route trace: layer -> picks per expert, over the rows themselves only

    def traced(fn, layer):
        def wrap(bsz, cfg, y, params):
            sel, w = fn(bsz, cfg, y, params)
            if isinstance(cur[0], int):
                c = counts.setdefault(layer, torch.zeros(cfg.num_experts if hasattr(cfg, "num_experts") else 512,
                                                         dtype=torch.long))
                c += torch.bincount(sel.flatten().long().cpu(), minlength=c.numel())[: c.numel()]
            return sel, w
        return wrap

    for i, m in enumerate(model.modules[:nmod]):
        t1 = time.perf_counter()
        if not a.arms_only:
            config.stc.begin_deferred_load()
            m.load(dev)
            config.stc.end_deferred_load()
        if a.route_trace:
            stack = [m]
            while stack:
                s = stack.pop()
                stack += list(getattr(s, "modules", []) or [])
                if hasattr(s, "routing_fn") and getattr(s, "routing_fn", None) is not None:
                    s.routing_fn = traced(s.routing_fn, i - model.first_block_idx)
        with torch.inference_mode():
            for k in ([] if a.arms_only else seqs):
                cur[0] = k
                if i == a.skip_module and str(k).startswith("skip:"):
                    continue
                # clone as model_diff does: a module may return its own scratch buffer, which the next
                # sequence's forward overwrites (without it every row read noise: PPL ~40,000)
                y = m.forward(m.prepare_for_device(x[k], params[k]), params[k]).clone()
                if i < model.logit_layer_idx:
                    x[k] = y
                    continue
                x[k] = None
                ids = seqs[k][0]
                lsm = torch.log_softmax(y.float()[0, :, :V], -1)
                del y
                if isinstance(k, int):
                    text, true = lines(lsm, ids, 1, k, dom[k])
                    ft.write(text)
                    s = nll.setdefault(dom[k], {"rows": 0, "nll_all": 0.0, "n_all": 0, "nll_pack": 0.0, "n_pack": 0})
                    s["rows"] += 1
                    s["nll_all"] += float(-true.sum()); s["n_all"] += true.numel()
                    s["nll_pack"] += float(-true[P - 1:].sum()); s["n_pack"] += true[P - 1:].numel()
                    live[k] = float(-true.mean())
                    np.save(out / "lsm" / f"{k:03d}.npy", lsm[P - 1:-1].half().cpu().numpy())
                    if k in floor_rows:
                        pending[k] = lsm[P - 1:FL - 1].clone()
                elif k.startswith("floor:"):
                    row = int(k.split(":")[1])
                    text, _ = lines(lsm, ids, P, row, dom[row])
                    ff.write(text)
                    full, cut = pending.pop(row), lsm[P - 1:FL - 1]
                    kl = (full.exp() * (full - cut)).sum(-1)
                    f = floor.setdefault(dom[row], {"positions": 0, "top1": 0, "kls": []})
                    f["positions"] += kl.numel()
                    f["top1"] += int((full.argmax(-1) == cut.argmax(-1)).sum())
                    f["kls"] += kl.cpu().tolist()
                else:
                    row = int(k.split(":")[1])
                    tgt = ids[1:].to(lsm.device)
                    live[k] = float(-lsm[:-1].gather(1, tgt[:, None]).mean())
                del lsm
        if not a.arms_only:
            m.unload()
        torch.cuda.empty_cache()
        for an, arm in list(arms.items()):
            try:
                run_arm(arm, i, model.logit_layer_idx, arm_keys, seqs, params, dev, P, dom, out)
            except Exception as e:  # an arm never costs the teacher
                print(f"[teacher] arm {an} dropped at module {i}: {type(e).__name__} {e}", flush=True)
                arm["error"] = f"module {i}: {type(e).__name__} {e}"
                arms.pop(an)
                ARMS_DROPPED[an] = arm
            torch.cuda.empty_cache()
        print(f"[teacher] module {i + 1}/{nmod} {type(m).__name__} {time.perf_counter() - t1:.1f}s "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    ft.close(); ff.close()
    if a.route_trace:  # TFQ's --trace form: LAYER <layer> E<expert> <picks>
        with open(a.route_trace, "w") as f:
            for layer, c in sorted(counts.items()):
                f.writelines(f"LAYER {layer} E{e} {int(n)}\n" for e, n in enumerate(c.tolist()))
        print(f"[teacher] route trace: {len(counts)} layers, picks a layer {sorted({int(c.sum()) for c in counts.values()})}",
              flush=True)

    meta = {"model": a.model, "rows_sha256": hashlib.sha256(Path(a.rows).read_bytes()).hexdigest(), "rows": len(rows),
            "prompt": P, "floor_len": FL, "skip_module": a.skip_module, "skip_module_key": getattr(sm, "key", ""),
            "vocab": V, "torch": torch.__version__, "tf32": False, "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    try:
        meta["exllamav3"] = Path("/opt/exllamav3.commit").read_text().strip()
    except OSError:
        pass
    for d, s in nll.items():
        s["ppl_all"] = math.exp(s["nll_all"] / s["n_all"])
        s["ppl_pack_positions"] = math.exp(s["nll_pack"] / s["n_pack"])
    meta["domains"] = nll
    for d, f in floor.items():
        kls = np.array(f.pop("kls"))
        f.update(kl_mean=float(kls.mean()), kl_median=float(np.median(kls)), kl_p90=float(np.percentile(kls, 90)),
                 kl_max=float(kls.max()), top1=f["top1"] / f["positions"])
    meta["floor_exact"] = floor
    meta["arms_only"] = a.arms_only
    meta["liveness"] = {k: {"nll_skipped": live[k], "nll_normal": live[int(k.split(":")[1])]}
                        for k in live if isinstance(k, str)}
    meta["arms"] = {}
    for an, arm in {**arms, **ARMS_DROPPED}.items():
        e = {"tensors": arm["tensors"], "rows": arm_keys, "error": arm.get("error"), "domains": {}}
        for d, z in arm["acc"].items():
            kl = np.concatenate(z["kl"])
            e["domains"][d] = {"positions": int(kl.size), "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)),
                               "kl_p90": float(np.percentile(kl, 90)), "top1": float(np.mean(np.concatenate(z["top1"]))),
                               "ppl_base": math.exp(float(np.mean(np.concatenate(z["nll_base"])))),
                               "ppl_arm": math.exp(float(np.mean(np.concatenate(z["nll_arm"]))))}
        meta["arms"][an] = e
    meta["wall_s"] = time.perf_counter() - t0
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("domains", "floor_exact", "liveness", "arms", "wall_s", "peak_gib")}, indent=1))


ARMS_DROPPED = {}


def run_arm(arm, i, head_idx, keys, seqs, params, dev, P, dom, out):
    """Module i of an arm's model (the source with some tensors from the pack) over the arm rows; at the head, exact
    KL against the teacher's saved log-softmax on the pack's positions."""
    m = arm["model"].modules[i]
    xs = arm.setdefault("x", {})
    if i == 0:
        for k in keys:
            xs[k] = arm["model"].prepare_inputs(seqs[k], params[k])
    arm["model"].config.stc.begin_deferred_load()
    m.load(dev)
    arm["model"].config.stc.end_deferred_load()
    with torch.inference_mode():
        for k in keys:
            y = m.forward(m.prepare_for_device(xs[k], params[k]), params[k]).clone()
            if i < head_idx:
                xs[k] = y
                continue
            xs[k] = None
            V = arm["model"].config.vocab_size
            q = torch.log_softmax(y.float()[0, :, :V], -1)[P - 1:-1]
            del y
            t = torch.from_numpy(np.load(arm["lsm"] / f"{k:03d}.npy")).to(q.device).float()
            t = t - torch.logsumexp(t, -1, keepdim=True)
            tgt = seqs[k][0, P:].to(q.device)
            z = arm["acc"].setdefault(dom[k], {"kl": [], "top1": [], "nll_base": [], "nll_arm": []})
            z["kl"].append((t.exp() * (t - q)).sum(-1).cpu().numpy())
            z["top1"].append((t.argmax(-1) == q.argmax(-1)).cpu().numpy())
            z["nll_base"].append((-t.gather(1, tgt[:, None])[:, 0]).cpu().numpy())
            z["nll_arm"].append((-q.gather(1, tgt[:, None])[:, 0]).cpu().numpy())
            del q, t
    m.unload()


if __name__ == "__main__":
    main()
