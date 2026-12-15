#!/usr/bin/env python3
"""Fix the six new lean findings of 12-17 in the commits that add them, then carry later branches (git only)."""
import subprocess, sys

R = "/home/aj/code/tf-up-ling-12"
def git(*a): return subprocess.run(["git", "-C", R, *a], check=True, capture_output=True, text=True).stdout.strip()

FIXES = {
    "ling: prompt keys and values on tensor cores with TF_LING_MLA_FAST": {
        "zig/src/families/ling/block_mla_prompt.zig": [(
            "/// Keys and values [n][heads][256] from n latent rows (576 wide) through kv_b's absorbed bf16 copies (tf_ling_kvb),\n"
            "/// with TF_LING_MLA_FAST=1; its sums run in another order than kv_b's own on the decode lane.\n",
            "/// Keys and values [n][heads][256] from latent rows through kv_b's bf16 copies (tf_ling_kvb), TF_LING_MLA_FAST=1.\n")],
        "zig/tests/cuda/contract_ling_kvb.zig": [(
            "//! Ling's MLA prompt keys and values on tensor cores (tf_ling_kvb, TF_LING_MLA_FAST=1) against float64, and beside\n"
            "//! the path they replace in serving: a TFQ6 kv_b on the decode lane, whose bits they do not keep.\n",
            "//! tf_ling_kvb (TF_LING_MLA_FAST=1) against float64, and beside the TFQ6 decode-lane path it replaces in serving.\n"), (
            "    /// Kernel within the float64 bar of its inputs; on random inputs the served path within two bars of it, plus the\n"
            "    /// bf16 rounding of each copied weight (half a unit, so at most 2^-9 of a term; twice that for the lane's own sums).\n",
            "    /// The kernel within its float64 bar; the served path within two bars plus each copied weight's bf16 rounding.\n")],
    },
    "ling: set shared-round drafts from each stream's own timing": {
        "zig/src/families/ling/lanes.zig": [(
            "/// Shared rounds of `n` streams as Ling's facts price them: plain rounds of `plain` ms, rounds of one draft a stream of\n"
            "/// `drafted` ms with `head` ms of draft steps; returns the next round's drafts a stream.\n",
            "/// The next round's drafts a stream for `n` streams, from plain, drafted and draft-step times in ms.\n"), (
            "    // TP=2 on two GB10s: two streams decode 2 tokens in 51 ms plain and draft cheaply; eight take 129 ms plain and\n"
            "    // their eight drafted rows add about 110 ms, more than the drafts they keep are worth\n",
            "    // two streams draft cheaply; eight streams' drafted rows cost more than the drafts they keep are worth\n")],
    },
}

for n in range(12, 18): git("update-ref", f"refs/up-ling-old13/{n}", f"up-ling-{n}")
for subject, files in FIXES.items():
    c = git("log", "--format=%H", "--fixed-strings", f"--grep={subject}", "up-ling-11..up-ling-17").splitlines()
    assert len(c) == 1, (subject, c)
    c = c[0]
    git("checkout", "-q", "--detach", c)
    for path, reps in files.items():
        p = f"{R}/{path}"; s = open(p).read()
        for old, new in reps:
            assert s.count(old) == 1, (path, old[:60])
            assert all(len(l) <= 120 for l in new.splitlines()), new
            s = s.replace(old, new)
        open(p, "w").write(s)
        git("add", path)
    git("commit", "-q", "--amend", "--no-edit")
    new = git("rev-parse", "HEAD")
    git("checkout", "-q", "up-ling-17")
    git("rebase", "-q", "--update-refs", "--onto", new, c, "up-ling-17")
    print(subject, "->", new[:10])
for n in range(12, 18): print(n, git("rev-parse", "--short=10", f"up-ling-{n}"))
