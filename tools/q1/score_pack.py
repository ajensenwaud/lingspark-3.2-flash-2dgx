#!/usr/bin/env python3
"""Q1 pack scorer: TensorFold's teacher-forced logits (ling-tp TFLTP001, bf16) against the teacher's fp16 log-softmax.

  python3 score_pack.py TEACHER_DIR ROWS_JSONL PACK_RUN_DIR OUT_DIR

PACK_RUN_DIR holds jJ.rows (row indices of job J, in --ids order) and jJ.K (the K-th file's output): row r of an
output is the forward that predicts ids[P + r] (r = 0: the prompt pass's last row; r >= 1: forced decode rows), the
same positions as TEACHER_DIR/lsm/<row>.npy. Per row, exact over the full vocabulary: KL(teacher || pack),
KL(pack || teacher), top-1 agreement, both true-token NLLs and the teacher's top probability, saved to
OUT_DIR/pos/<row>.npz; and a kl_score.py position file OUT_DIR/pack.jsonl (true-token logprob, top-32). Rows already
scored are skipped, so it can run after each job.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

TOPK = 32


def read_tfltp(p: Path):
    b = p.read_bytes()
    assert b[:8] == b"TFLTP001", p
    world, vocab, rows = np.frombuffer(b, "<u4", 3, 8)
    raw = np.frombuffer(b, "<u2", rows * vocab, 20 + 4 * rows).reshape(rows, vocab)
    return torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32))


def main():
    tdir, rows_path, run, out = map(Path, sys.argv[1:5])
    (out / "pos").mkdir(parents=True, exist_ok=True)
    rows = {r["row"]: r for r in map(json.loads, rows_path.read_text().splitlines())}
    meta = json.loads((tdir / "meta.json").read_text()) if (tdir / "meta.json").exists() else {"prompt": 1024}
    P = meta["prompt"]
    torch.set_num_threads(16)
    done = 0
    with open(out / "pack.jsonl", "a") as fj:
        for rf in sorted(run.glob("j*.rows")):
            j = rf.stem
            for k, row in enumerate(int(x) for x in rf.read_text().split()):
                src = run / f"{j}.{k}"
                dst = out / "pos" / f"{row:03d}.npz"
                if dst.exists() or not src.exists() or not (tdir / "lsm" / f"{row:03d}.npy").exists():
                    continue
                q = torch.log_softmax(read_tfltp(src), -1)
                t = torch.from_numpy(np.load(tdir / "lsm" / f"{row:03d}.npy")).float()
                t = t - torch.logsumexp(t, -1, keepdim=True)  # fp16 storage: renormalise
                n = min(len(q), len(t))
                q, t = q[:n], t[:n]
                ids = torch.tensor(rows[row]["ids"][P:P + n])
                pt, pq = t.exp(), q.exp()
                kl_tq = (pt * (t - q)).sum(-1)
                kl_qt = (pq * (q - t)).sum(-1)
                tq, tt = q.gather(1, ids[:, None])[:, 0], t.gather(1, ids[:, None])[:, 0]
                np.savez(dst, kl_tq=kl_tq.numpy(), kl_qt=kl_qt.numpy(), top1=(q.argmax(-1) == t.argmax(-1)).numpy(),
                         nll_pack=(-tq).numpy(), nll_teacher=(-tt).numpy(), t_top=pt.max(-1).values.numpy())
                tv, ti = q.topk(TOPK, -1)
                tv, ti, tql = tv.tolist(), ti.tolist(), tq.tolist()
                fj.write("".join(json.dumps({"row": row, "domain": rows[row]["domain"], "pos": P + r,
                                             "true": round(tql[r], 6),
                                             "top": [[ti[r][x], round(tv[r][x], 6)] for x in range(TOPK)]}) + "\n"
                                 for r in range(n)))
                done += 1
                print(f"[score] row {row} ({rows[row]['domain']}): {n} positions, KL {float(kl_tq.mean()):.4f}, "
                      f"top-1 {float((q.argmax(-1) == t.argmax(-1)).float().mean()):.4f}", flush=True)
    print(f"[score] {done} rows scored")


if __name__ == "__main__":
    main()
