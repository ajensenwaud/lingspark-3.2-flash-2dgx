#!/usr/bin/env python3
"""Open the series on ashhart/TensorFold in order; each body gets the real numbers of the PRs opened before it."""
import json, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(__file__))
import pr_texts  # noqa: E402

REPO = "ashhart/TensorFold"
ATC = "/home/aj/.hermes/cache/scratch/atc"
LOG = "/home/aj/projects/lingspark-3.2-flash-2dgx/results/upstream/opened.json"
OUTDIR = "/home/aj/.hermes/cache/scratch/bodies"

numbers = json.load(open(LOG)) if os.path.exists(LOG) else {}
atc = {}
for p in pr_texts.PRS:
    f = f"{ATC}/{p['n']}.txt"
    raw = open(f).read().strip() if os.path.exists(f) else ""
    m = re.match(r"(\d+) open PRs share files; (\d+) would conflict: (.*?); (\d+) not test-merged", raw)
    if m:
        shared, k, which, unk = m.groups()
        line = f"{shared} open PRs share files with this branch; {k} of those test-merged would conflict"
        line += f" ({which})" if int(k) else ""
        line += f"; {unk} were not test-merged within ATC's limits."
    else:
        line = "not run"
    atc[str(p["n"])] = line

for p in pr_texts.PRS:
    key = str(p["n"])
    if key in numbers:
        print(key, "already #" + numbers[key]); continue
    pr_texts.bodies(numbers, atc, OUTDIR)
    body = f"{OUTDIR}/{key}.md"
    left = re.findall(r"ATC-AT-OPENING|PENDING|`atc overlap --json`: not run", open(body).read())
    if left:
        sys.exit(f"{key}: placeholder left: {left}")
    r = subprocess.run(["gh", "pr", "create", "--repo", REPO, "--base", "main", "--head", f"ajensenwaud:{p['branch']}",
                        "--title", p["title"], "--body-file", body], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{key}: gh failed: {r.stderr.strip()}")
    url = r.stdout.strip().splitlines()[-1]
    numbers[key] = url.rsplit("/", 1)[1]
    json.dump(numbers, open(LOG, "w"), indent=1)
    print(key, url, flush=True)
print("OPEN-DONE")
