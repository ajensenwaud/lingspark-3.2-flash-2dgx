#!/usr/bin/env python3
"""Re-cut up-ling-15..17 with PR 15's fix: ling-lanes resumes its kept states latest first, as slot rows need.

Run in the TensorFold repo. Rebuilds every commit from R15_BASE (up-ling-14) to R15_TIP (up-ling-17) in order with the
text rules below, keeps each commit's message, author and dates, and prints `N sha` for each new head; moves no refs.
Rules are idempotent text edits, so a commit that lacks the text is copied as it is.

Cause (ling-lanes on PR 15, 4 of 107 failed): with rows kept in their slot, the pass resumed at 37 went back to the
slot that also held the states kept at 101, 150, 263 and 349. Its writes from 37 on marked them stale, so those
passes restored nothing. The release passes because its test runs the copy mode (TF_LING_KEEP_ROWS unset); the
release serves with TF_LING_KEEP_ROWS=slot, where the same order loses the same states. PR 15 made slot rows the only
mode but left the test's order. A first try (`slotFor` moving the stream to another slot) failed the same 4: with one
stream the only free slot is its own. A loop variable `i` shadowed the test's own and failed the build. The test now resumes the latest state first and builds the other tail's fresh
reply before the marked pass, so no pass writes below a state it still needs.
"""
import os, subprocess, sys

BASE = os.environ.get("R15_BASE", "up-ling-14")
HEADS = {n: os.environ.get(f"R15_{n}", f"refs/up-ling-old4/{n}") for n in range(15, 18)}
TIP = os.environ.get("R15_TIP", HEADS[17])

ENGINE = "zig/src/families/ling/engine.zig"
KEPT = "zig/src/families/ling/kept.zig"
TEST = "zig/tests/cuda/ling_lanes.zig"
PATHS = [ENGINE, KEPT, TEST]

TEST_OLD = """        const marks = [_]u32{ 37, 101, 150, 263, 349 };
        const marked = try c.run(.{ .prompt = copy_prompt, .max_new = 64, .truth = g, .reuse = .{ .marks = &marks, .hook = keeper.hook() } });
        try c.same("a drafted pass cut at its marks, against the plain fresh pass", marked, g[0..64], .length);
        try c.expect(keeper.n == marks.len, "the pass kept {d} states at its marks ({d} asked)", .{ keeper.n, marks.len });
        for (keeper.kept[0..keeper.n], keeper.at[0..keeper.n]) |kept, at| {
            const got = try c.run(.{ .prompt = copy_prompt, .max_new = 64, .truth = g, .reuse = .{ .saved = kept, .at = at } });
            try c.expect(got.cached == at, "the pass resumed at {d} ({d} restored)", .{ at, got.cached });
            try c.same(try std.fmt.allocPrint(a, "resumed at {d}, drafted, against the plain fresh pass", .{at}), got, g[0..64], .length);
        }
        const other = try std.mem.concat(a, u32, &.{ copy_prompt[0..263], try walk(a, 60, V, 3) });
        const other_fresh = try c.run(.{ .prompt = other, .max_new = 64, .drafts = false });
        const got = try c.run(.{ .prompt = other, .max_new = 64, .drafts = false, .reuse = .{ .saved = keeper.kept[3], .at = 263 } });
        try c.same("another tail after the kept 263, against its fresh pass", got, other_fresh.ids, .length);
    }
"""
TEST_NEW = """        const marks = [_]u32{ 37, 101, 150, 263, 349 };
        const other = try std.mem.concat(a, u32, &.{ copy_prompt[0..263], try walk(a, 60, V, 3) });
        const other_fresh = try c.run(.{ .prompt = other, .max_new = 64, .drafts = false });
        const marked = try c.run(.{ .prompt = copy_prompt, .max_new = 64, .truth = g, .reuse = .{ .marks = &marks, .hook = keeper.hook() } });
        try c.same("a drafted pass cut at its marks, against the plain fresh pass", marked, g[0..64], .length);
        try c.expect(keeper.n == marks.len, "the pass kept {d} states at its marks ({d} asked)", .{ keeper.n, marks.len });
        // the states' rows stay in their slot, where a resumed pass writes past its mark: the latest resumes first
        var left = keeper.n;
        while (left > 0) {
            left -= 1;
            const at = keeper.at[left];
            const got = try c.run(.{ .prompt = copy_prompt, .max_new = 64, .truth = g, .reuse = .{ .saved = keeper.kept[left], .at = at } });
            try c.expect(got.cached == at, "the pass resumed at {d} ({d} restored)", .{ at, got.cached });
            try c.same(try std.fmt.allocPrint(a, "resumed at {d}, drafted, against the plain fresh pass", .{at}), got, g[0..64], .length);
            if (at != 263) continue;
            const tail = try c.run(.{ .prompt = other, .max_new = 64, .drafts = false, .reuse = .{ .saved = keeper.kept[left], .at = at } });
            try c.same("another tail after the kept 263, against its fresh pass", tail, other_fresh.ids, .length);
        }
    }
"""
BYTES_E_OLD = "    /// Bytes a state kept at `at` takes: the KDA part and the MLA rows below `at`.\n"
BYTES_E_NEW = "    /// Bytes a state kept at `at` takes: the KDA part and the held row (its rows stay in the slot).\n"
HEAD_OLD = "//! Ling's kept prompt states: a state copies its KDA part and held row. Its cache rows stay in the slot it was kept in,\n"
HEAD_NEW = ("//! Ling's kept prompt states: a state copies its KDA part and held row. Its cache rows stay in the slot it was kept in,\n"
            "//! which no later write below its position may touch (`written` marks it stale when one does).\n")
BYTES_K_OLD = "/// Bytes a sequence kept at `at` holds: its KDA part, its cache rows below `at`, and the MTP layer's rows and held row.\n"
BYTES_K_NEW = "/// Bytes a sequence kept at `at` holds: its KDA part and held row. Its cache rows below `at` stay in the slot.\n"


def rules(path, text):
    pairs = {TEST: [(TEST_OLD, TEST_NEW)],
             ENGINE: [(BYTES_E_OLD, BYTES_E_NEW)],
             KEPT: [(HEAD_OLD + "const std", HEAD_NEW + "const std"), (BYTES_K_OLD, BYTES_K_NEW)]}[path]
    for old, new in pairs:
        if old in text and new not in text:
            assert text.count(old) == 1, (path, old[:40])
            text = text.replace(old, new)
    return text


def git(*a, inp=None, env=None):
    r = subprocess.run(["git", *a], input=inp, capture_output=True, env=dict(os.environ, **(env or {})))
    if r.returncode:
        raise SystemExit(f"git {' '.join(a)}: {r.stderr.decode()}")
    return r.stdout.decode()


def show(c, p):
    r = subprocess.run(["git", "show", f"{c}:{p}"], capture_output=True)
    return r.stdout.decode() if r.returncode == 0 else None


def main():
    head_of = {git("rev-parse", HEADS[n]).strip(): n for n in HEADS}
    parent = git("rev-parse", BASE).strip()
    idx = os.path.join(os.environ.get("TMPDIR", "/tmp"), "recut15.index")
    n, out = 15, {}
    for c in git("rev-list", "--reverse", f"{BASE}..{TIP}").split():
        env = {"GIT_INDEX_FILE": idx}
        git("read-tree", c, env=env)
        changed = []
        for p in PATHS:
            t = show(c, p)
            if t is not None and rules(p, t) != t:
                blob = git("hash-object", "-w", "--stdin", inp=rules(p, t).encode()).strip()
                git("update-index", "--add", "--cacheinfo", f"100644,{blob},{p}", env=env)
                changed.append(os.path.basename(p))
        tree = git("write-tree", env=env).strip()
        f = git("log", "-1", "--format=%an%x00%ae%x00%aD%x00%cn%x00%ce%x00%cD", c).strip().split("\0")
        e = dict(zip(["GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_AUTHOR_DATE",
                      "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "GIT_COMMITTER_DATE"], f))
        msg = git("log", "-1", "--format=%B", c).encode()
        parent = git("commit-tree", tree, "-p", parent, inp=msg, env=e).strip()
        if changed:
            print(f"# {c[:10]} PR{n}: {', '.join(changed)}", file=sys.stderr)
        if c in head_of:
            assert head_of[c] == n, (c, n)
            out[n] = parent
            n += 1
    assert n == 18, n
    for k in sorted(out):
        print(k, out[k])


main()
