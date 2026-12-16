#!/usr/bin/env python3
"""Carry up-ling-15..17 over PR 14's new commit (one draft depth for every stream of a shared round). Plumbing only.

NEW14 must descend from up-ling-14 (one or more new commits). Each of 15-17's commits is replayed onto its new parent with
`git merge-tree --write-tree --merge-base <old parent>`, keeping author, committer, dates and message.
`--apply` saves the old heads under refs/up-ling-old17/up-ling-14..17, moves up-ling-14..16 with update-ref, and
moves up-ling-17 with `reset --keep` in the worktree that has it checked out (tf-up-ling-12).
"""
import os
import subprocess
import sys

R = "/home/aj/code/tf-upmain"
WT17 = "/home/aj/code/tf-up-ling-12"


def git(*a, cwd=R, env=None):
    p = subprocess.run(["git", "-C", cwd, *a], capture_output=True, text=True, env=dict(os.environ, **(env or {})))
    if p.returncode:
        sys.exit(f"git {' '.join(a)}: {p.stderr}{p.stdout}")
    return p.stdout.strip()


def merged(base, ours, theirs):
    """The 3-way tree; a file where both sides only add lines side by side takes both (merge-file --union)."""
    p = subprocess.run(["git", "-C", R, "merge-tree", "--write-tree", "--name-only", f"--merge-base={base}", ours,
                        theirs], capture_output=True, text=True)
    lines = p.stdout.splitlines()
    if p.returncode == 0:
        return lines[0]
    idx = os.path.join(os.environ.get("TMPDIR", "/tmp"), "recut-p14round.index")
    env = {"GIT_INDEX_FILE": idx}
    git("read-tree", lines[0], env=env)
    for path in [x for x in lines[1:] if x and not x.startswith(("Auto-merging", "CONFLICT"))]:
        files = []
        for rev in (ours, base, theirs):
            f = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"recut-{len(files)}")
            open(f, "w").write(git("show", f"{rev}:{path}") + "\n")
            files.append(f)
        out = subprocess.run(["git", "merge-file", "-p", "--union", *files], capture_output=True, text=True).stdout
        blob = subprocess.run(["git", "-C", R, "hash-object", "-w", "--stdin"], input=out, capture_output=True,
                              text=True).stdout.strip()
        git("update-index", "--cacheinfo", f"100644,{blob},{path}", env=env)
        print(f"  union merge of {path} for {theirs[:10]}")
    return git("write-tree", env=env)


def main():
    new14 = git("rev-parse", sys.argv[1])
    old = {i: git("rev-parse", f"up-ling-{i}") for i in range(14, 18)}
    if subprocess.run(["git", "-C", R, "merge-base", "--is-ancestor", old[14], new14]).returncode:
        sys.exit("NEW14 does not descend from up-ling-14")
    new = {14: new14}
    for i in (15, 16, 17):
        commits = git("rev-list", "--reverse", f"{old[i - 1]}..{old[i]}").split()
        parent = new[i - 1]
        for c in commits:
            base = git("rev-parse", f"{c}^")
            tree = merged(base, parent, c)
            f = git("show", "-s", "--format=%an%x00%ae%x00%aI%x00%cn%x00%ce%x00%cI%x00%B", c).split("\x00")
            env = dict(GIT_AUTHOR_NAME=f[0], GIT_AUTHOR_EMAIL=f[1], GIT_AUTHOR_DATE=f[2],
                       GIT_COMMITTER_NAME=f[3], GIT_COMMITTER_EMAIL=f[4], GIT_COMMITTER_DATE=f[5])
            p = subprocess.run(["git", "-C", R, "commit-tree", tree, "-p", parent], input=f[6], text=True,
                               capture_output=True, env=dict(os.environ, **env))
            if p.returncode:
                sys.exit(p.stderr)
            parent = p.stdout.strip()
        new[i] = parent
    for i in range(14, 18):
        print(f"up-ling-{i} {old[i][:10]} -> {new[i][:10]}")
    if "--apply" not in sys.argv:
        return
    if git("status", "--porcelain", "--untracked-files=no", cwd=WT17):
        sys.exit(f"{WT17} has local changes")
    for i in range(14, 18):
        git("update-ref", f"refs/up-ling-old17/up-ling-{i}", old[i])
    for i in (14, 15, 16):
        git("update-ref", f"refs/heads/up-ling-{i}", new[i], old[i])
    git("reset", "--keep", new[17], cwd=WT17)
    print("applied")


if __name__ == "__main__":
    main()
