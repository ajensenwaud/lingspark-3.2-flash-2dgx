#!/usr/bin/env python3
"""Compare a PR's added and removed lines with the commits a later branch carries for it, file by file."""
import collections, subprocess, sys


def lines(rng, files=None):
    out = subprocess.run(["git", "diff", "-U0", rng, "--", *(files or [])], check=True, capture_output=True,
                         text=True).stdout
    per, f = collections.defaultdict(collections.Counter), None
    for ln in out.splitlines():
        if ln.startswith("+++ "):
            f = ln[6:]
        elif ln.startswith("--- "):
            continue
        elif ln[:1] in "+-" and f:
            per[f][ln] += 1
    return per


def main():
    pr, carried = sys.argv[1], sys.argv[2]
    a = lines(pr)
    b = lines(carried, list(a))
    bad = 0
    for f in sorted(set(a) | set(b)):
        only_a, only_b = a[f] - b[f], b[f] - a[f]
        if only_a or only_b:
            bad += 1
            print(f"{f}: {sum(only_a.values())} lines only in PR, {sum(only_b.values())} only carried")
            for ln in list(only_a)[:4]:
                print("  PR     ", ln[:150])
            for ln in list(only_b)[:4]:
                print("  carried", ln[:150])
    print(f"{pr} vs {carried}: {len(a)} files, {bad} differ")


if __name__ == "__main__":
    main()
