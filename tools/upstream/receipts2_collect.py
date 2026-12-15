#!/usr/bin/env python3
"""receipts2_collect.py: pull gx10:~/up-tp2/rc/res2 (receipts2-gx10.sh) into results/upstream/receipts/run2/, copy
PR 12's receipts into their folders, verify them with origin/main's tools, and write summary2.txt: the default check
(PR 12 unset and =0 against PR 11), the opt-in's numbers and token agreement, and PR 13's 1M run. PR 13's files are
copied to results/upstream/pr12-17/n13-recut/. Run from the project root."""
import json, pathlib, subprocess, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/upstream/receipts"
RUN = OUT / "run2"
N13 = ROOT / "results/upstream/pr12-17/n13-recut"
TF = pathlib.Path.home() / "code/tf-upmain"
SHA = {"11": "2d6f60bd861eb968d6c168e3f0790792ca8e592d", "12f": "34622d73a099a9e38d50b0d0237edde3eacceeaf"}
SLUGS = {"ling-pr12-default": ("11", "12f"), "ling-pr12-fast": ("12f", "12f")}
sh = lambda c, **k: subprocess.run(c, shell=True, capture_output=True, text=True, **k)

RUN.mkdir(parents=True, exist_ok=True)
N13.mkdir(parents=True, exist_ok=True)
sh(f"rsync -a --exclude '.*' --exclude n13 gx10:up-tp2/rc/res2/ {RUN}/ && rsync -a gx10:up-tp2/rc/receipts2.log {RUN}/")
sh(f"rsync -a gx10:up-tp2/rc/res2/n13/ {N13}/")
tools = pathlib.Path(tempfile.mkdtemp()) / "tf"
tools.mkdir()
sh(f"git -C {TF} archive origin/main tools | tar x -C {tools}")
mb = sh(f"git -C {TF} merge-base origin/main {SHA['12f']}").stdout.strip()
lines = []
for slug, (b, h) in SLUGS.items():
    src = RUN / "receipts" / slug / "perf-receipt.json"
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
    lines.append(f"{slug}: receipt {r['receipt_sha256'][:16]} base {s['mean_base_tok_s']} head {s['mean_head_tok_s']} "
                 f"gain {s['gain_pct']}% noise {s['base_noise_pct']}% rounds [{rounds}] token_equal "
                 f"{eq}/{len(r['prompts'])} (skips: {[k for k, p in r['prompts'].items() if 'skipped' in p.get('head', {})]}) "
                 f"exactness {r.get('exactness_sha256', '')[:12]} draft_check {(r.get('draft_check') or {}).get('equal')} "
                 f"control {r['control']['diverged']}")
    v = [f"# verify {slug}, receipt {r['receipt_sha256'][:16]}"]
    for name, extra in (("as CONTRIBUTING (merge base with origin/main)", f"--expect-base {mb} --expect-head {SHA[h]}"),
                        ("parent PR head as base", f"--expect-base {SHA[b]} --expect-head {SHA[h]}"),
                        ("parent PR head, --allow-no-speedup", f"--expect-base {SHA[b]} --expect-head {SHA[h]} --allow-no-speedup")):
        p = sh(f"python3 {tools}/tools/perf_receipt.py verify {dst} {extra}")
        v.append(f"## {name}\n$ perf_receipt.py verify {slug}/perf-receipt.json {extra}\n{p.stdout}{p.stderr}")
        lines.append(f"  verify {name}: {(p.stdout.strip().splitlines() or ['?'])[-1]}; "
                     f"{' | '.join(x[7:] for x in p.stderr.splitlines() if x.startswith('ERROR'))}")
    (OUT / slug / "verify.txt").write_text("\n".join(v))
    md = RUN / "receipts" / slug / "run.log"
    text = md.read_text() if md.exists() else ""
    if "### Performance Receipt" in text:
        (OUT / slug / "receipt.md").write_text(text[text.index("### Performance Receipt"):])

opt = RUN / "opt"
def load(p):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except (OSError, ValueError):
        return None
def bc_rows(obj):
    """bench_concurrent rows keyed by label-free identity, in file order."""
    acc = {}
    def walk(o, path):
        if isinstance(o, dict):
            if "token_sha256" in o:
                key = path + "/" + str(o.get("name") or o.get("prompt") or "")
                acc.setdefault(key, []).append(o["token_sha256"])
            for k, v in o.items():
                if k not in ("token_sha256", "label"):
                    walk(v, f"{path}/{k}" if isinstance(v, (dict, list)) and k != "rows" else path)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(obj, "")
    return acc
arms = {"a": "PR 11", "b": "PR 12 unset", "z": "PR 12 FAST=0", "f": "PR 12 FAST=1", "b2": "PR 12 unset (2)"}
for t, name in arms.items():
    s_ = load(opt / f"short-{t}.json")
    if s_:
        pl = [r["decode_tps"] for r in s_ if not r["draft"]]
        dr = [r["decode_tps"] for r in s_ if r["draft"]]
        same = sum(1 for i in range(0, len(s_), 2) if s_[i]["sha"] == s_[i + 1]["sha"])
        lines.append(f"short {t} {name}: plain mean {sum(pl) / len(pl):.2f} drafted mean {sum(dr) / len(dr):.2f} tok/s, "
                     f"drafted==plain {same}/{len(s_) // 2}")
    dp = load(opt / f"deep-{t}.json")
    if dp and dp.get("cells"):
        c = dp["cells"][0]
        pt, dt = c.get("plain_tps") or [], c.get("drafted_tps") or []
        lines.append(f"deep {t} {name}: 128K prompt {c['prompt_tokens']} new_tps {c['new_tps']}; plain {pt} mean "
                     f"{sum(pt) / max(1, len(pt)):.2f} drafted {dt} mean {sum(dt) / max(1, len(dt)):.2f} same_all "
                     f"{c.get('same_all')} needle {c.get('needle_found')} plain sha {c['plain'].get('sha')}")
    cd = load(opt / f"cold-{t}.json")
    if cd:
        r0 = cd["rows"][0]
        lines.append(f"cold {t} {name}: 32K first ttft_s {r0.get('ttft_s')} state {r0.get('cache_state')} prompt "
                     f"{r0.get('prompt_tokens')} qualified {cd.get('qualified')}")
ref_short = {r["name"] + str(r["draft"]): r["sha"] for r in (load(opt / "short-a.json") or [])}
old_short = {r["name"] + str(r["draft"]): r["sha"] for r in (load(OUT / "run/opt/short-a1.json") or [])}
if ref_short and old_short:
    lines.append(f"short shas a (PR 11 today) == PR 11 on 15 Dec: "
                 f"{sum(1 for k, v in ref_short.items() if old_short.get(k) == v)}/{len(ref_short)}")
for t in ("b", "z", "b2", "f"):
    s2 = load(opt / f"short-{t}.json") or []
    if ref_short and s2:
        eq = sum(1 for r in s2 if ref_short.get(r["name"] + str(r["draft"])) == r["sha"])
        lines.append(f"short shas {t} {arms[t]} == a (PR 11): {eq}/{len(s2)}")
bref = bc_rows(load(opt / "bc-a.json"))
for t in ("b", "z", "b2", "f"):
    bt = bc_rows(load(opt / f"bc-{t}.json"))
    if bref and bt:
        keys = sorted(set(bref) & set(bt))
        eq = sum(1 for k in keys if bref[k] == bt[k])
        lines.append(f"bench_concurrent token_sha256 {t} {arms[t]} == a (PR 11): {eq}/{len(keys)} rows "
                     f"({sum(len(bref[k]) for k in keys)} hashes)")
db, df = load(opt / "deep-b.json"), load(opt / "deep-f.json")
if db and df and db.get("cells") and df.get("cells"):
    lines.append(f"deep 128K plain sha FAST=1 == unset: {db['cells'][0]['plain'].get('sha') == df['cells'][0]['plain'].get('sha')}")
lg = load(N13 / "long.json")
if lg:
    for c in lg.get("cells", []):
        pt, dt = c.get("plain_tps") or [], c.get("drafted_tps") or []
        lines.append(f"13 1M: {c['size']} prompt {c['prompt_tokens']} new_tps {c['new_tps']}; plain mean "
                     f"{sum(pt) / max(1, len(pt)):.2f} {pt} drafted mean {sum(dt) / max(1, len(dt)):.2f} {dt} same_all "
                     f"{c.get('same_all')}" + (f" needle {c.get('needle_found')} follow {c.get('follow_found')}"
                                               if "needle_found" in c else ""))
for f in ("start.txt", "mem.txt"):
    p = N13 / f
    if p.exists():
        lines.append(f"13 {f}: " + " | ".join(p.read_text().strip().splitlines()[-3:]))
(OUT / "summary2.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(sh("ssh -n gx10 'tail -3 ~/up-tp2/rc/receipts2.log; docker ps --format {{.Names}}'").stdout)
