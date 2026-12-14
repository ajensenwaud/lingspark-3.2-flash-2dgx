#!/usr/bin/env python3
"""Write results/upstream/pr14-pricing/README.md and the docs/UPSTREAM.md section from the gx10 run's files.

Run from the project root after copying gx10:~/up-tp2/p14/res/ to results/upstream/pr14-pricing/ (and nv01's
check-c9.log there when it exists). Prints the section it appended.
"""
import json, os, re, sys

D = "results/upstream/pr14-pricing"
HEADS = {13: "68fd300e5b", 14: "a1a3c4c4a9", 15: "9553d819ad", 16: "1b98946c97", 17: "2d7d3557ab"}
# the run built and the receipt names these commits; each has the same tree as the head above (refs/up-ling-p14/measured-*)
MEASURED = {14: "c5ed43b7288c82cd65fbb0f49b5ba7744fb2d0ae", 15: "85ee213638", 16: "8dc8eedd8c", 17: "8a641a8a97"}
OLD = {14: "89c370f6e3", 15: "f0fd37faf6", 16: "cf17cd6ef3", 17: "4e214e98eb"}

NOTE = ("Ran on 13 `68fd300e5bc944de0c9bbd05dda4bd1829ce8222` (base) and 14 `c5ed43b7288c82cd65fbb0f49b5ba7744fb2d0ae` (head);"
        " the branch now carries the change as one commit, `a1a3c4c4a9` on the old 14 `89c370f6e3`, with the same tree."
        " 12-17 will move under it: PR 12's default path is not bit-exact with PR 11 (0/16 token shas), so its tensor-core"
        " prompt kernel goes behind a default-off switch and 13-17 are re-cut. Drafted vs plain and concurrent vs solo"
        " stay valid, since both arms share PR 12's code; the receipt holds only for the heads it names.")


def rd(p):
    p = os.path.join(D, p)
    return open(p).read() if os.path.exists(p) else ""


def multi(text):
    out = {}
    for m in re.finditer(r"^x(\d+) (plain|mtp)\s*: aggregate\s+([\d.]+) tok/s", text, re.M):
        out.setdefault(int(m[1]), {})[m[2]] = float(m[3])
    return out, re.findall(r"^GATE .*$", text, re.M)


new, gates = multi(rd("multi.txt"))
old, _ = multi(open("results/upstream/pr12-17/multi.txt").read())
rows = []
for n in sorted(new):
    p, d = new[n].get("plain"), new[n].get("mtp")
    op, od = old.get(n, {}).get("plain"), old.get(n, {}).get("mtp")
    gain = f"{(d / p - 1) * 100:+.1f}%" if p and d else ""
    rows.append(f"| {n} | {p} | {d} | {gain} | {op} / {od} |")
ok = all(v.get("mtp", 0) >= v.get("plain", 1e9) for v in new.values()) and len(new) == 4
verify = rd("receipt/verify.txt")
vlines = [ln for ln in verify.splitlines() if ln.startswith("==") or ln.startswith("rc=") or "FAIL" in ln or "PASS" in ln
          or "ok" in ln.lower()][:12]
rlog = rd("receipt/run.log").strip().splitlines()[-8:]
try:
    rj = json.load(open(os.path.join(D, "receipt/perf-receipt.json")))
    rh = rj.get("receipt_hash") or rj.get("hashes", {}).get("receipt", "")
except Exception:
    rh = ""
c9 = rd("check-c9.log")
c9sum = [ln for ln in c9.splitlines() if re.match(r"^(==|\S+ rc=|  err:)", ln)]
runlog = rd("run.log")
builds = [ln for ln in runlog.splitlines() if "hash check" in ln or "builds in" in ln]

readme = f"""# PR 14 with each stream's own pricing, TP=2 on gx10 and gx11

PR 14 (`up-ling-14` at `{HEADS[14]}`) no longer caps a round of four or more streams at one draft a stream. Ling now
turns on the round loop's `plain_guard`: every stream's draft depth comes from its own timed rounds, and a shared
round of N streams weighs drafting against its measured plain round, so it runs no drafts when the extra verify rows
cost more than they earn. The change is one commit on top of the old 14 that also removes the core `busy_streams` cap. Host test: `ling/lanes.zig`, "a shared round drafts
where the streams' own timed rows pay, and none where a busy round's rows cost more".

Built on gx10 in Docker under gx10's GPU lock (13 and 14 side by side), `zig-out` copied to gx11 with sha256 checks.
Pack `Ling-3.2-flash-TFQ6-xt-mtpft`, two MTP drafts. Script `tools/upstream/p14-tp2-gx10.sh` (gx10:~/up-tp2/p14),
serve script `tools/upstream/serve-p14.sh`.

{chr(10).join('- ' + b for b in builds)}

## Several streams

`multi_probe.py`, `--parallel 8 --context 129024 --decode-share 0.5 --mtp-drafts 2`, 512 tokens, total tok/s:

| Streams | Plain | Drafted | Drafted vs plain | Old 14 plain / drafted |
| --- | --- | --- | --- | --- |
{chr(10).join(rows)}

{chr(10).join(gates)}

Drafted is at least plain at every count: {"YES" if ok else "NO"}.

## Perf receipt, base 13, head 14

`tools/perf_receipt.py run` through `tp2-wrap.sh` launchers (as `receipts-gx10.sh`), `--draft --check-draft`, 32K
context. Receipt hash `{rh}`.\n\n{NOTE}

```
{chr(10).join(rlog)}
```

`verify --expect-base` 13's head (`verify.txt`):

```
{chr(10).join(vlines)}
```

## Host checks on nv01 (14-17)

```
{chr(10).join(c9sum) if c9sum else "pending: nv01:~/up-ling/c9/c9.sh waits for C8-DONE, then writes check-c9.log"}
```
"""
open(os.path.join(D, "README.md"), "w").write(readme)

sec = f"""
## PR 14 priced by each stream's own rounds, 15 December

- **Change.** Ling turns on `plain_guard`, so each stream's draft depth in a shared round comes from its own timed
  rounds and the measured plain round of that stream count, down to no drafts. The core cap on busy rounds is dropped. It is one commit on 14, so it rebases.
  A host test in `ling/lanes.zig` checks that two streams draft and eight streams with costly rows do not.
- **Heads.** 13 `{HEADS[13]}` (unchanged), 14 `{HEADS[14]}`, 15 `{HEADS[15]}`, 16 `{HEADS[16]}`, 17 `{HEADS[17]}`.
  Old heads under `refs/up-ling-old9/14..17` ({', '.join(f'{k} {v}' for k, v in OLD.items())}).
- **Streams.** {'; '.join(f"{n}: {v.get('plain')} plain, {v.get('mtp')} drafted" for n, v in sorted(new.items()))} tok/s.
  Drafted at least plain at every count: {"yes" if ok else "no"}. {' '.join(g.replace('GATE ', '') for g in gates)}
- **Receipt.** `{rh[:16]}`; verify against 13's head: {'; '.join(re.sub(r'\s+', ' ', v) for v in vlines if v.startswith('rc=') or v.startswith('=='))}.
- **Host checks.** {'; '.join(c9sum[:12]) if c9sum else 'pending on nv01 (c9.sh after C8-DONE)'}.
- **Heads it ran on.** {NOTE}
- Details in `results/upstream/pr14-pricing/README.md`.
"""
with open("docs/UPSTREAM.md", "a") as f:
    f.write(sec)
print(sec)
