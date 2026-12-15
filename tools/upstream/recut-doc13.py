#!/usr/bin/env python3
"""Add the long-prompt and eight-stream lines to PR 13's Ling-3.2 recipe doc and carry 14-17 over it.

Each commit from up-ling-12 to up-ling-17 keeps its tree, with the recipe doc given the two lines at its end.
Writes new commits only; `--apply` moves up-ling-13..17 (old heads under refs/up-ling-old15/). Plumbing only.
"""
import os
import re
import subprocess
import sys

R = "/home/aj/code/tf-upmain"
BASE, TOP = "up-ling-12", "up-ling-17"
DOC = "docs/recipes/ling-3.2-flash-cuda.md"
ADD = (
    "- For long prompts set `TF_LING_MLA_FAST=1`. A 128K prompt then reads at about 430 tokens a second, against\n"
    "  about 175 with the default kernels. It changes the sums, so replies differ from the default's.\n"
    "- With the bf16 cache, two GB10s fit eight streams at `--parallel 8 --context 65536`, not at 131072.\n"
)
SCRATCH = os.environ.get("TMPDIR", "/tmp")


def git(*a, inp=None, env=None):
    p = subprocess.run(["git", "-C", R, *a], input=inp, capture_output=True, text=True,
                       env=dict(os.environ, **(env or {})))
    if p.returncode:
        sys.exit(f"git {' '.join(a)}: {p.stderr}")
    return p.stdout


def main():
    apply = "--apply" in sys.argv
    commits = git("rev-list", "--reverse", f"{BASE}..{TOP}").split()
    heads = {git("rev-parse", f"up-ling-{i}").strip(): i for i in range(13, 18)}
    idx = os.path.join(SCRATCH, "recut-doc13.index")
    parent, new = git("rev-parse", BASE).strip(), {}
    for c in commits:
        env = {"GIT_INDEX_FILE": idx}
        git("read-tree", f"{c}^{{tree}}", env=env)
        doc = git("show", f"{c}:{DOC}")
        if ADD in doc or not doc.endswith(".\n"):
            sys.exit(f"{c[:10]}: unexpected doc end")
        blob = git("hash-object", "-w", "--stdin", inp=doc + ADD).strip()
        git("update-index", "--cacheinfo", f"100644,{blob},{DOC}", env=env)
        tree = git("write-tree", env=env).strip()
        hdr, msg = git("cat-file", "commit", c).split("\n\n", 1)
        a = re.search(r"^author (.*) <(.*)> (\d+ [+-]\d{4})$", hdr, re.M)
        env = {"GIT_AUTHOR_NAME": a.group(1), "GIT_AUTHOR_EMAIL": a.group(2), "GIT_AUTHOR_DATE": a.group(3)}
        parent = git("commit-tree", tree, "-p", parent, inp=msg, env=env).strip()
        new[c] = parent
        if c in heads:
            print(f"up-ling-{heads[c]} {c[:10]} -> {parent[:10]}")
    os.remove(idx)
    if apply:
        for old, i in heads.items():
            git("update-ref", f"refs/up-ling-old15/up-ling-{i}", old)
            git("update-ref", f"refs/heads/up-ling-{i}", new[old], old)
        print("branches moved; old heads under refs/up-ling-old15/")


if __name__ == "__main__":
    main()
