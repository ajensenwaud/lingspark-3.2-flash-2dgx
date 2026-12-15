#!/usr/bin/env python3
"""Re-cut the upstream branches for CONTRIBUTING: PR 12's 16-key decode attention behind TF_LING_MLA_K16W (default off,
main's tiles), source comments without measurements or history, and 10's carried PR 4 and PR 1 equal to their PRs.

Run in the TensorFold repo with the noreply identity configured. Each commit is rebuilt from its own snapshot with the
rules below; a rule lands in the commit that adds its line (or at its named commit) and later commits carry it.
Authors, author dates and messages are kept, except PR 12's attention commit, which says what it now does.
Old heads go to refs/up-ling-old7/<branch>; `--dry` prints what would change and moves nothing.
"""
import os, subprocess, sys, tempfile

DRY = "--dry" in sys.argv


def git(*a, inp=None, env=None, text=True):
    r = subprocess.run(["git", *a], input=inp, capture_output=True, env=dict(os.environ, **(env or {})), text=text)
    if r.returncode:
        raise SystemExit(f"git {' '.join(a)}: {r.stderr}")
    return r.stdout


def added(rng, path):
    out = git("diff", "-U0", rng, "--", path)
    return [ln[1:] for ln in out.splitlines() if ln.startswith("+") and not ln.startswith("+++")]


# Lines replaced by their stripped text wherever they appear (indentation kept); None deletes the line.
LINES = {
    "zig/kernels/cuda/tfq6_common.cuh": [(
        "// tfq6_decode_steps_i8_dyn on words already loaded; a copy, so main's kernels compile as before.",
        "// tfq6_decode_steps_i8_dyn on words already loaded; a copy, so main's kernels keep their own code.")],
    "zig/src/cuda/moe_glue.zig": [(
        "/// Rows the group-limited score form takes a block a row at most (decode windows): one warp a row is ~20 us at 512.",
        "/// Rows the group-limited score form takes a block a row at most (decode windows).")],
    "zig/src/families/ling/weights_proj.zig": [(
        "/// The three short-conv weights [n, 1, taps] as one fp32 [3n][taps]: #804 KDA's q|k|v channels (`s` of each).",
        "/// The three short-conv weights [n, 1, taps] as one fp32 [3n][taps]: KDA's q|k|v channels (`s` of each).")],
    "zig/src/families/ling/lanes.zig": [(
        "/// A window's ms by rows until the round loop times its own, measured at TP=2; each row past the first adds 18 ms.",
        "/// A window's ms by rows until the round loop times its own: a fixed cost, plus one for each row past the first."), (
        "// chains run a stream at a time: two streams' shared rounds were slower drafted",
        "// chains run a stream at a time")],
    "zig/src/families/ling/pictures.zig": [(
        "/// What the tower takes on a GB10 beyond its arena: its kernels, cuBLASLt's handle and the kernels cuBLASLt loads.",
        "/// What the tower takes beyond its arena: its kernels, cuBLASLt's handle and the kernels cuBLASLt loads.")],
    "zig/tests/cuda/main_usage.zig": [(
        "\\\\  ernie5_5-tfq6             TFQ v6 routed experts at ERNIE 5.5's widths through launchMoe with SiTU: one call, "
        "steps of 4 and of 1, and each half of the experts alone, byte for byte, at A16 and A8", None)],
}
LINES_ONLY = {"zig/tests/cuda/main_usage.zig": "S"}  # the ernie line is main's own on PRs 1-6

ATTN_OLD = """/// latent.attention with roped keys: 16-key stages on chunks as wide as a row's keys allow, then their merge.
pub fn attention(k: *const Kernels, set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, pos: u64, p: latent.Partials, out: u64, dummy: u64, rows: usize, heads: usize, lw: usize, nch: usize, scale: f32) !void {
    _ = .{ set, dummy }; // main's merge took them
    if (lw != mla.latent_width) return error.LatentShape;
    try k.mla.chunksK16w(stream, qa, cache, pos, parts(p), rows, heads, nch, scale, mla.wide_lg);
    try k.mla.mergeK16w(stream, parts(p), out, rows, heads, pos, mla.wide_lg);
}
"""
ATTN_NEW = """/// latent.attention with roped keys: main's chunk tiles and GLM's merge, or the 16-key stages (TF_LING_MLA_K16W=1).
pub fn attention(k: *const Kernels, set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, pos: u64, p: latent.Partials, out: u64, dummy: u64, rows: usize, heads: usize, lw: usize, nch: usize, scale: f32) !void {
    if (lw != mla.latent_width) return error.LatentShape;
    if (k.attn == .k16w) {
        try k.mla.chunksK16w(stream, qa, cache, pos, parts(p), rows, heads, nch, scale, mla.wide_lg);
        return k.mla.mergeK16w(stream, parts(p), out, rows, heads, pos, mla.wide_lg);
    }
    try k.mla.chunks(stream, qa, cache, pos, parts(p), rows, heads, nch, scale);
    try latent.merge(set, stream, p, out, dummy, rows, heads, lw, nch, false);
}

/// Decode attention's kernels: main's chunk tiles by default, or the 16-key stages, whose sums run in another order.
pub const Attention = enum { tiles, k16w };

/// TF_LING_MLA_K16W through `get`: unset or 0 keeps main's chunk tiles, 1 opts into the 16-key stages.
pub fn attentionFrom(get: *const fn ([*:0]const u8) ?[:0]const u8) !Attention {
    const on = try @import("sys").environment.value(bool, "TF_LING_MLA_K16W", get("TF_LING_MLA_K16W"), false);
    return if (on) .k16w else .tiles;
}

test "TF_LING_MLA_K16W: unset and 0 keep main's chunk tiles, 1 opts into the 16-key stages, other values are refused" {
    const Env = struct {
        var v: ?[:0]const u8 = null;
        fn get(_: [*:0]const u8) ?[:0]const u8 {
            return v;
        }
    };
    for ([_]?[:0]const u8{ null, "0" }) |v| {
        Env.v = v;
        try std.testing.expectEqual(Attention.tiles, try attentionFrom(Env.get));
    }
    Env.v = "1";
    try std.testing.expectEqual(Attention.k16w, try attentionFrom(Env.get));
    Env.v = "2";
    if (attentionFrom(Env.get)) |_| return error.TestUnexpectedResult else |_| {}
}
"""
# (path, old, new) whole-text replacements wherever `old` appears.
BLOCKS = [
    ("zig/src/families/ling/ops.zig", ATTN_OLD, ATTN_NEW),
    ("zig/src/families/ling/ops.zig",
     "    swiglu: [2]cuda.Function, // 512 and 64 blocks, min(silu(g), L) * clip(u, -L, L)\n",
     "    swiglu: [2]cuda.Function, // 512 and 64 blocks, min(silu(g), L) * clip(u, -L, L)\n"
     "    attn: Attention, // TF_LING_MLA_K16W: decode attention on main's tiles or the 16-key stages\n"),
    ("zig/src/families/ling/ops.zig",
     "        k.swiglu = .{ try k.act.function(\"tf_ling_swiglu_512\"), try k.act.function(\"tf_ling_swiglu_64\") };\n",
     "        k.swiglu = .{ try k.act.function(\"tf_ling_swiglu_512\"), try k.act.function(\"tf_ling_swiglu_64\") };\n"
     "        k.attn = try attentionFrom(@import(\"sys\").getenv);\n"),
]

K16W_SUBJECT = "ling: decode attention in 16-key stages on wide chunks"
K16W_MSG = """ling: opt into 16-key decode attention with TF_LING_MLA_K16W

Main's chunk tiles stay the default, so decode keeps its bits.
TF_LING_MLA_K16W=1 runs the 16-key stages on wide chunks instead; their
sums run in another order.
"""
DOC_P4 = "<tfq6 expert windows paragraph>"
P4_SUBJECT = "moe_glue: group-limited top-k with a block a row for decode windows"


def inserts_k16w():
    """(path, anchor line, lines after it) for PR 12's switch: registry, settings table and docs."""
    fam = '&.{ "bailing_hybrid", "bailing_moe_v3_vl" }'
    return [
        ("zig/src/core/profile.zig", "    TF_GLM_VISION_FUSED,", ["    TF_LING_MLA_K16W,"]),
        ("zig/src/core/profile.zig", "    .{ .id = .TF_GLM_VISION_FUSED,",
         [f"    .{{ .id = .TF_LING_MLA_K16W, .families = {fam}, .class = .arithmetic, .syntax = .one, .effect = "
          "\"Run Ling's decode attention in 16-key stages on wide chunks; its sums run in another order than main's "
          "tiles\", .evidence = \"Refs #850; default-off\" },"]),
        ("zig/src/platform/environment_ling_rules.zig",
         "    .{ .name = \"TF_LING_WORLD\",",
         ["    .{ .name = \"TF_LING_MLA_K16W\", .scope = .cuda, .kind = .flag, .forms = \"0 or 1\" },"]),
        ("docs/environment.md", "| `TF_LING_RANK`, `TF_LING_WORLD` |",
         ["| `TF_LING_MLA_K16W` | Ling on CUDA: exactly `0` or `1`; default off (main's chunk tiles). `1` runs decode "
          "attention in 16-key stages on wide chunks, whose sums run in another order |"]),
        ("docs/profiles.md", "| `TF_GLM_VISION_FUSED` |",
         ["| `TF_LING_MLA_K16W` | CUDA, Ling | arithmetic | Exact `1`, which runs decode attention in 16-key stages on "
          "wide chunks |"]),
    ]


def inserts_before_k16w():
    return [("docs/environment-names.md", "| `TF_LING_RANK` | release, tool, test | other |",
             ["| `TF_LING_MLA_K16W` | release, tool, test | other |"])]


K16W_HEADER = ("//! Ling's TP rank settings kept in their original startup-table position.",
               "//! Ling's settings: the TP ranks in their original startup-table position, then the attention opt-in.")


def inserts_p4():
    """PR 4's records, contract name and doc paragraph, which 10's carried commit lacked."""
    rng = "92e090462..up-ling-4"
    n133 = added(rng, "zig/src/core/contract/nvcc_133_records.zig")
    row = added(rng, "zig/src/core/contract/row_cuda_records.zig")
    doc = added(rng, "docs/kernel-contract.md")
    assert len(n133) == 1 and len(row) == 1 and len(doc) == 6 and doc[0] == "", (n133, row, doc)
    return [
        ("zig/src/core/contract/nvcc_133_records.zig", "pub const cuda_133 = [_]registry.Override{", n133),
        ("zig/src/core/contract/row_cuda_records.zig",
         '    .{ .launch = .{ .name = "moe tf_moe_topk_sigmoid_score_groups", ', row),
        ("docs/kernel-contract.md", DOC_P4, doc),
    ]


def p4_name():
    a = [x for x in added("92e090462..up-ling-4", "zig/tests/cuda/contract_moe.zig") if "_row up to 8 rows" in x]
    assert len(a) == 1
    return ("    .{ .name = \"cuda moe top-k tf_moe_topk_sigmoid_score_groups(_row to 8 rows) (Ling: 512 experts, 4 of 8 "
            "groups, top 8 x2.5 + shared)\",", a[0].split(", .shared")[0] + ",")


def insert(text, anchor, new, before=False):
    lines = text.split("\n")
    if anchor == DOC_P4:  # the end of the TFQ6 expert windows paragraph
        at = [i for i, ln in enumerate(lines) if "`tfq6_moe_rows_records.zig` holds" in ln]
        if len(at) != 1:
            raise SystemExit(f"doc anchor: {len(at)} hits")
        end = next(i for i in range(at[0], len(lines)) if lines[i] == "")
        anchor = lines[end - 1]
    hits = [i for i, ln in enumerate(lines) if ln.startswith(anchor)]
    if len(hits) != 1:
        raise SystemExit(f"anchor {anchor[:50]!r}: {len(hits)} hits")
    if new[-1] in lines or (new[0] and new[0] in lines):
        return text
    i = hits[0] + (0 if before else 1)
    return "\n".join(lines[:i] + new + lines[i:])


def fold_groups(path, text):
    """PR 2's grouped loads ran one pass of a G = 8 loop over 8 steps; the pass inline keeps tfq6_moe.cuh at 600 lines."""
    if path != "zig/kernels/cuda/tfq6_moe.cuh" or "constexpr uint32_t G = 8u;" not in text:
        return text
    lines = text.split("\n")
    i = lines.index("            constexpr uint32_t G = 8u;")
    assert lines[i + 1] == "            #pragma unroll" and lines[i + 2] == "            for (uint32_t g0 = 0u; g0 < 8u; g0 += G) {"
    end = next(j for j in range(i + 3, len(lines)) if lines[j] == "            }")
    body = [ln[4:] if ln.startswith("    ") else ln for ln in lines[i + 3:end]]
    body = [ln.replace("[G]", "[8]").replace("i < G;", "i < 8u;").replace("(g0 + i)", "i") for ln in body]
    assert not any("G" in ln.replace("GROUP", "") and "G]" in ln for ln in body) and not any("g0" in ln for ln in body)
    return "\n".join(lines[:i] + body + lines[end + 1:])


def transform(chain, idx, landed, path, text):
    text = fold_groups(path, text)
    for old, new in LINES.get(path, []):
        if LINES_ONLY.get(path, chain) != chain:
            continue
        out = []
        for ln in text.split("\n"):
            if ln.strip() == old:
                if new is not None:
                    out.append(ln[: len(ln) - len(ln.lstrip())] + new)
            else:
                out.append(ln)
        text = "\n".join(out)
    if chain == "S":
        if landed.get("k16w", 99) <= idx:
            for p, old, new in BLOCKS:
                if p == path and old in text and new not in text:
                    text = text.replace(old, new)
            for p, anchor, new in inserts_k16w():
                if p == path:
                    text = insert(text, anchor, new)
            for p, anchor, new in inserts_before_k16w():
                if p == path:
                    text = insert(text, anchor, new, before=True)
            if path == "zig/src/platform/environment_ling_rules.zig":
                text = text.replace(K16W_HEADER[0] + "\n", K16W_HEADER[1] + "\n")
        if landed.get("p4", 99) <= idx:
            for p, anchor, new in inserts_p4():
                if p == path:
                    text = insert(text, anchor, new)
            old, new = p4_name()
            if path == "zig/tests/cuda/contract_moe.zig" and old in text:
                text = text.replace(old, new)
    return text


PATHS = sorted(set(LINES) | {"zig/kernels/cuda/tfq6_moe.cuh"} | {b[0] for b in BLOCKS} | {"zig/src/core/profile.zig", "zig/src/platform/environment_ling_rules.zig",
               "docs/environment.md", "docs/profiles.md", "docs/environment-names.md",
               "zig/src/core/contract/nvcc_133_records.zig", "zig/src/core/contract/row_cuda_records.zig",
               "docs/kernel-contract.md", "zig/tests/cuda/contract_moe.zig"})


def rebuild(chain, base, tip):
    revs = git("rev-list", "--reverse", "--first-parent", f"{base}..{tip}").split()
    landed, new, parent, changed = {}, {}, git("rev-parse", base).strip(), []
    for idx, c in enumerate(revs):
        subj = git("log", "-1", "--format=%s", c).strip()
        if subj == K16W_SUBJECT:
            landed["k16w"] = idx
        if subj == P4_SUBJECT and chain == "S":
            landed["p4"] = idx
        fd, index = tempfile.mkstemp(prefix="recut-idx-")
        os.close(fd)
        env = {"GIT_INDEX_FILE": index}
        git("read-tree", c, env=env)
        diffs = []
        for p in PATHS:
            try:
                old = git("show", f"{c}:{p}")
            except SystemExit:
                continue
            nt = transform(chain, idx, landed, p, old)
            if nt != old:
                blob = git("hash-object", "-w", "--stdin", inp=nt).strip()
                mode = git("ls-tree", c, p).split()[0]
                git("update-index", "--cacheinfo", f"{mode},{blob},{p}", env=env)
                diffs.append(p)
        tree = git("write-tree", env=env).strip()
        os.unlink(index)
        oldp = git("rev-parse", f"{c}^").strip()
        if tree == git("rev-parse", f"{c}^{{tree}}").strip() and parent == oldp:
            new[c] = c
        else:
            msg = git("log", "-1", "--format=%B", c)
            if subj == K16W_SUBJECT:
                msg = K16W_MSG
            a = git("log", "-1", "--format=%an%n%ae%n%aI", c).split("\n")
            new[c] = git("commit-tree", tree, "-p", parent, inp=msg,
                         env={"GIT_AUTHOR_NAME": a[0], "GIT_AUTHOR_EMAIL": a[1], "GIT_AUTHOR_DATE": a[2]}).strip()
            if diffs:
                changed.append((c[:10], subj, diffs))
        parent = new[c]
    return new, changed


def main():
    plan = [("P2", "up-ling-1", "up-ling-5", ["up-ling-2", "up-ling-5"]),
            ("P4", "92e090462", "up-ling-4", ["up-ling-4"]),
            ("S", "536eb68b1", "up-ling-17", [f"up-ling-{i}" for i in range(7, 18)])]
    for chain, base, tip, branches in plan:
        new, changed = rebuild(chain, base, tip)
        for c, s, d in changed:
            print(f"{chain} {c} {s}: {', '.join(d)}")
        for b in branches:
            old = git("rev-parse", b).strip()
            print(f"  {b} {old[:10]} -> {new[old][:10]}")
            if not DRY and new[old] != old:
                git("update-ref", f"{os.environ.get('RC_OLDREF', 'refs/up-ling-old7')}/{b}", old)
                git("update-ref", f"refs/heads/{b}", new[old], old)


if __name__ == "__main__":
    main()
