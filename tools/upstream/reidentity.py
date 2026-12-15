#!/usr/bin/env python3
"""Rewrite author and committer email of the upstream branches to the GitHub noreply address, trees and dates kept."""
import os, subprocess, sys

NAME = "Anders Jensen-Waud"
MAIL = "5827908+ajensenwaud@users.noreply.github.com"
OLD = "anders@jensenwaud.com"
BASES = ["92e090462", "536eb68b1"]
BRANCHES = ["up-fix-nvfp4-tile"] + [f"up-ling-{i}" for i in range(1, 18)]


def git(*a, env=None, inp=None):
    return subprocess.run(["git", *a], check=True, capture_output=True, env=env, input=inp).stdout


def fields(c):
    raw = git("cat-file", "commit", c)
    head, _, msg = raw.partition(b"\n\n")
    h = {"parent": []}
    for line in head.decode().split("\n"):
        k, _, v = line.partition(" ")
        if k == "parent":
            h["parent"].append(v)
        elif k in ("tree", "author", "committer"):
            h[k] = v
        elif k in ("gpgsig", "encoding", "mergetag"):
            sys.exit(f"{c}: header {k} not handled")
    return h, msg


def ident(v):
    name, _, rest = v.partition(" <")
    mail, _, date = rest.partition("> ")
    return name, mail, date


def main():
    revs = git("rev-list", "--topo-order", "--reverse", *BRANCHES, *[f"^{b}" for b in BASES]).decode().split()
    new = {}
    for c in revs:
        h, msg = fields(c)
        an, am, ad = ident(h["author"])
        cn, cm, cd = ident(h["committer"])
        if OLD not in (am, cm) and all(p not in new for p in h["parent"]):
            new[c] = c
            continue
        env = dict(os.environ)
        env.update(GIT_AUTHOR_NAME=NAME if am == OLD else an, GIT_AUTHOR_EMAIL=MAIL if am == OLD else am,
                   GIT_AUTHOR_DATE=ad, GIT_COMMITTER_NAME=NAME if cm == OLD else cn,
                   GIT_COMMITTER_EMAIL=MAIL if cm == OLD else cm, GIT_COMMITTER_DATE=cd)
        args = ["commit-tree", h["tree"]]
        for p in h["parent"]:
            args += ["-p", new.get(p, p)]
        new[c] = git(*args, env=env, inp=msg).decode().strip()
    for b in BRANCHES:
        old = git("rev-parse", b).decode().strip()
        git("update-ref", f"refs/up-ling-old6/{b}", old)
        git("update-ref", f"refs/heads/{b}", new[old], old)
        assert git("rev-parse", f"{old}^{{tree}}") == git("rev-parse", f"{new[old]}^{{tree}}")
        print(b, old[:10], "->", new[old][:10])


if __name__ == "__main__":
    main()
