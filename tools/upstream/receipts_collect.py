#!/usr/bin/env python3
"""receipts_collect.py: pull gx10:~/up-tp2/rc/res into results/upstream/receipts/, verify each perf receipt with
origin/main's tools three ways, and write summary.txt with the opt-in's numbers. Run from the project root."""
import json, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/upstream/receipts"
TF = pathlib.Path.home() / "code/tf-upmain"
SHA = {9: "6593fe8febeb6b1c8503402b046c80ac0e5a7b08", 10: "66f3747a935609933a6f8ea87fcd47dd1f64a208",
       11: "2d6f60bd861eb968d6c168e3f0790792ca8e592d", 12: "37b8b4146fec80339229847a9728c1c709526b33"}
SLUGS = {"ling-pr10-verify-window": (9, 10), "ling-pr11-mtp-drafter": (10, 11), "ling-pr12-k16w": (11, 12)}
sh = lambda c, **k: subprocess.run(c, shell=True, capture_output=True, text=True, **k)

OUT.mkdir(parents=True, exist_ok=True)
sh(f"rsync -a --exclude '.*' gx10:up-tp2/rc/res/ {OUT}/run/ && rsync -a gx10:up-tp2/rc/receipts.log {OUT}/run/")
tools = pathlib.Path(tempfile.mkdtemp()) / "tf"
tools.mkdir()
sh(f"git -C {TF} archive origin/main tools | tar x -C {tools}")
mb = sh(f"git -C {TF} merge-base origin/main {SHA[12]}").stdout.strip()
lines = []
for slug, (b, h) in SLUGS.items():
    src = OUT / "run/receipts" / slug / "perf-receipt.json"
    if not src.exists():
        lines.append(f"{slug}: no receipt yet")
        continue
    dst = OUT / slug / "perf-receipt.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    r = json.loads(src.read_text())
    s = r["summary"]
    rounds = " ".join(f"{x['arm'][0]}{x['agg_tok_s']}" for x in r["rounds"])
    eq = sum(1 for p in r["prompts"].values() if p.get("token_equal"))
    lines.append(f"{slug}: base {s['mean_base_tok_s']} head {s['mean_head_tok_s']} gain {s['gain_pct']}% noise "
                 f"{s['base_noise_pct']}% rounds [{rounds}] token_equal {eq}/{len(r['prompts'])} (skips: "
                 f"{[k for k, p in r['prompts'].items() if 'skipped' in p.get('head', {})]}) draft_check "
                 f"{(r.get('draft_check') or {}).get('equal')} control {r['control']['diverged']}")
    v = [f"# verify {slug}, receipt {r['receipt_sha256'][:16]}"]
    for name, extra in (("as CONTRIBUTING (merge base with origin/main)", f"--expect-base {mb} --expect-head {SHA[h]}"),
                        ("parent PR head as base", f"--expect-base {SHA[b]} --expect-head {SHA[h]}"),
                        ("parent PR head, --allow-no-speedup", f"--expect-base {SHA[b]} --expect-head {SHA[h]} --allow-no-speedup")):
        p = sh(f"python3 {tools}/tools/perf_receipt.py verify {dst} {extra}")
        v.append(f"## {name}\n$ perf_receipt.py verify {slug}/perf-receipt.json {extra}\n{p.stdout}{p.stderr}")
        lines.append(f"  verify {name}: {(p.stdout.strip().splitlines() or ['?'])[-1]}; "
                     f"{' | '.join(x[7:] for x in p.stderr.splitlines() if x.startswith('ERROR'))}")
    (OUT / slug / "verify.txt").write_text("\n".join(v))
    md = OUT / "run/receipts" / slug / "run.log"
    text = md.read_text() if md.exists() else ""
    if "### Performance Receipt" in text:
        (OUT / slug / "receipt.md").write_text(text[text.index("### Performance Receipt"):])

opt = OUT / "run/opt"
def load(n):
    p = opt / n
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None
def shas(obj, path="", acc=None):
    acc = {} if acc is None else acc
    if isinstance(obj, dict):
        if "token_sha256" in obj:
            key = path + "/" + str(obj.get("name") or obj.get("prompt") or obj.get("label") or "")
            acc.setdefault(key, []).append((obj.get("token_sha256"), obj.get("decode_tps")))
        for k, v in obj.items():
            if k != "token_sha256":
                shas(v, f"{path}/{k}" if not isinstance(v, (dict, list)) or k not in ("rows",) else path, acc)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            shas(v, f"{path}[{i}]", acc)
    return acc
arms = {"a1": "PR 11", "b1": "PR 12 unset", "c1": "PR 12 K16W=1", "b2": "PR 12 unset (2)"}
for t, name in arms.items():
    sh_ = load(f"short-{t}.json")
    if sh_:
        pl = [r["decode_tps"] for r in sh_ if not r["draft"]]
        dr = [r["decode_tps"] for r in sh_ if r["draft"]]
        same = sum(1 for i in range(0, len(sh_), 2) if sh_[i]["sha"] == sh_[i + 1]["sha"])
        lines.append(f"short {t} {name}: plain mean {sum(pl) / len(pl):.2f} drafted mean {sum(dr) / len(dr):.2f} tok/s, "
                     f"drafted==plain {same}/{len(sh_) // 2}")
    dp = load(f"deep-{t}.json")
    if dp and dp.get("cells"):
        c = dp["cells"][0]
        lines.append(f"deep {t} {name}: 128K prompt {c['prompt_tokens']} new_tps {c['new_tps']}; plain "
                     f"{c.get('plain_tps')} drafted {c.get('drafted_tps')} same_all {c.get('same_all')} "
                     f"needle {c.get('needle_found')}")
    cd = load(f"cold-{t}.json")
    if cd:
        r0 = cd["rows"][0]
        lines.append(f"cold {t} {name}: 32K first ttft_s {r0.get('ttft_s')} state {r0.get('cache_state')} prompt "
                     f"{r0.get('prompt_tokens')} qualified {cd.get('qualified')}")
ref_short = {r["name"] + str(r["draft"]): r["sha"] for r in (load("short-a1.json") or [])}
for t in ("b1", "b2", "c1"):
    s2 = load(f"short-{t}.json") or []
    if ref_short and s2:
        eq = sum(1 for r in s2 if ref_short.get(r["name"] + str(r["draft"])) == r["sha"])
        lines.append(f"short shas {t} == a1 (PR 11): {eq}/{len(s2)}")
bref = shas(load("bc-a1.json"))
for t in ("b1", "b2", "c1"):
    bt = shas(load(f"bc-{t}.json"))
    if bref and bt:
        keys = sorted(set(bref) & set(bt))
        eq = sum(1 for k in keys if [x[0] for x in bref[k]] == [x[0] for x in bt[k]])
        lines.append(f"bench_concurrent token_sha256 {t} == a1 (PR 11): {eq}/{len(keys)} rows")
for q in ("pin", "ref", "opt", "fill", "compare"):
    p = OUT / "run/q" / f"{q}.log"
    if p.exists():
        lines.append(f"quality {q}: {p.read_text().strip().splitlines()[-1:]}")
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(sh("ssh -n gx10 'tail -3 ~/up-tp2/rc/receipts.log; docker ps --format {{.Names}}'").stdout)
