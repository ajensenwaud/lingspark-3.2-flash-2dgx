#!/usr/bin/env python3
"""Re-cut up-ling-7..17 from snapshots: each commit's tree with fixes applied, so no rebase conflicts.

Run in the TensorFold repo. Reads the original commits 536eb68b1..up-ling-17 (or ORIG_TIP), writes new commits and
prints `N sha` for each branch head; moves no refs. Rules are text edits applied to every snapshot in their range.
"""
import os, subprocess, sys

BASE = "536eb68b1"
TIP = os.environ.get("ORIG_TIP", "up-ling-17")
HEADS = {n: os.environ.get(f"ORIG_{n}", f"up-ling-{n}") for n in range(7, 18)}
ANDERS = {"GIT_AUTHOR_NAME": "Anders Jensen-Waud", "GIT_AUTHOR_EMAIL": "anders@jensenwaud.com",
          "GIT_COMMITTER_NAME": "Anders Jensen-Waud", "GIT_COMMITTER_EMAIL": "anders@jensenwaud.com"}
EXTRA = os.environ.get("EXTRA_RULES")  # a python file defining extra(path, text, n) -> text and more_paths


def git(*a, inp=None, env=None):
    e = dict(os.environ, **(env or {}))
    r = subprocess.run(["git", *a], input=inp, capture_output=True, env=e)
    if r.returncode:
        raise SystemExit(f"git {' '.join(a)}: {r.stderr.decode()}")
    return r.stdout


def show(c, p):
    r = subprocess.run(["git", "show", f"{c}:{p}"], capture_output=True)
    return r.stdout.decode() if r.returncode == 0 else None


L = "zig/src/families/ling/"
# (file, first line of a multi-line comment block, its one-line replacement)
COMMENTS = [
    (L + "block_ffn.zig", "/// TFQ6 experts on every row's top-k slots",
     "/// TFQ6 experts on each row's top-k slots: a window's rows share one launch, and an A8 pack's prompt rows take int8."),
    (L + "config.zig", "/// Ling-3.2's 3D rope for images and video",
     "/// Ling-3.2's 3D rope for images and video; text takes one position in all three, which is the plain rope."),
    (L + "engine.zig", "    /// A chunk's rows through the MTP layer, each with the token after it",
     "    /// A chunk's rows through the MTP layer with the token after each; its last row waits for the next chunk."),
    (L + "engine.zig", "    /// The MTP layer reads the kept rows with `follow`",
     "    /// The MTP layer reads the kept rows with `follow`, the token after each, then chains `depth` drafts into `out`."),
    (L + "graph.zig", "    /// A TFQ6 matrix: decode rows split K as one row does",
     "    /// A TFQ6 matrix: a window reads the weights once, and each of its rows equals plain decode's."),
    (L + "kept.zig", "/// Bytes a sequence kept at `at` holds",
     "/// Bytes a sequence kept at `at` holds: its KDA part, its cache rows below `at`, and the MTP layer's rows and held row."),
    (L + "lanes.zig", "/// A window's ms by rows until the round loop has timed its own",
     "/// A window's ms by rows until the round loop times its own, measured at TP=2; each row past the first adds 18 ms."),
    (L + "mtp.zig", "//! Ling's MTP layer (model.layers.{num_hidden_layers}) as the draft head",
     "//! Ling's MTP layer as the draft head, in DeepSeek-V3's form: one MLA and MoE layer after the model's last layer."),
    (L + "mtp.zig", "    /// `next` (the token after each row) beside `hidden`'s rows",
     "    /// `hidden`'s rows and the token after each through the layer; b.normed then holds the rows the head reads."),
    (L + "ops.zig", "/// Group-limited routing on moe_glue's score form",
     "/// Group-limited routing on moe_glue's score form; `logits` holds `slices` fp32 partials, added in slice order."),
    (L + "weights.zig", "/// Layers `layers` from `ck` (backbone, then the MTP layer",
     "/// Layers `layers` from `ck`, the MTP layer last, each tensor in its stored format; FP8 and NVFP4 are refused."),
    (L + "weights_proj.zig", "    /// `module`'s plain weight; an FP8 block-128 one",
     "    /// `module`'s plain weight; an FP8 one, such as the MTP layer's g_proj in TFQ6 packs, is widened to bf16."),
    (L + "weights_tfq.zig", "/// Tensor `m` of `sh` into `l`:",
     "/// Tensor `m` of `sh` into `l`, whole or cut on 128-blocks; a cut copies each super-block's words and scale as stored."),
    ("zig/kernels/cuda/moe_glue.cu", "// score_warp<PER, true>'s picks and weights",
     "// score_warp's group-limited picks, a block a row and an expert a thread; each group is whole warps, ne <= 512."),
    (L + "native.zig", "//! Ling-3.1-flash and Ling-3.2-flash's text model on the native CUDA server",
     "//! Ling-3.1-flash and Ling-3.2-flash on the native CUDA server: one GPU, or TP=2 where rank 1 follows rank 0."),
]
for _, _, new in COMMENTS:
    assert len(new) <= 120, (len(new), new)

MOE_ZIG_OLD = ('.topk_groups_fn = try mod.function("tf_moe_topk_sigmoid_score_groups"),\n'
               '            .topk_groups_row_fn')
MOE_ZIG_NEW = '.topk_groups_fn = try mod.function("tf_moe_topk_sigmoid_score_groups"), .topk_groups_row_fn'
KEEP_OLD = "        cached += @intFromBool(keeps and !again);\n"
KEEP_NEW = KEEP_OLD + ("        // a model_type the family also opens counts when the row names it\n"
                       "        if (@hasDecl(F, \"cuda_also_model_types\")) {\n"
                       "            for (F.cuda_also_model_types) |t| cached += @intFromBool(keeps and row.applies(t, \"cuda\"));\n"
                       "        }\n")
ERNIE = '    if (std.mem.eql(u8, cmd, "ernie5_5-tfq6")) return @import("ernie5_5_tfq6.zig").run(gpu);\n'
MTP_YARN = ["        h.g.rope_scale = main.rope_scale;\n", "        h.g.sm = main.sm;\n",
            "        h.g.split = main.split;\n", "        h.g.table = main.table;\n"]
LANES_FIELD = "    shared: u64 = 0, // forwards that held several streams' windows (checks read it)\n"
LANES_SLOT_ROWS = "    slot_rows: bool = true, // a new stream's slot weighs kept rows (slotFor); the slot check turns it off\n"
LANES_LOWEST = "        const lowest = self.freeSlot();\n"
MEDIA_LIMITS = "pub const Limits = struct { image_tokens: u32 = 4096, max_images: u32 = 4 };\n"
MEDIA_LIMITS_MAIN = ("/// A request's images, and its videos when the family reads them (0 videos: images only).\n"
                     "pub const Limits = struct { image_tokens: u32 = 4096, max_images: u32 = 4, video_tokens: u32 = 0, "
                     "max_videos: u32 = 0, max_frames: u32 = 0 };\n")
MEDIA_CHECK = "        return error.BadImageLimits;\n}\n"
MEDIA_ROWS = ("/// Rows a prompt may hold: its images' and its videos'.\npub fn maxRows(l: Limits) usize {\n"
              "    return @as(usize, l.image_tokens) + l.video_tokens;\n}\n")


def block(text, key, new):
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if not ln.startswith(key):
            continue
        tok = ln[len(ln) - len(ln.lstrip()):].split(" ")[0]  # ///, //! or //
        ind = ln[: len(ln) - len(ln.lstrip())]
        j = i + 1
        while j < len(lines) and lines[j].startswith(ind + tok) and not lines[j].startswith(ind + tok + "/"):
            j += 1
        lines[i:j] = [new]
        return "\n".join(lines)
    return text


def rules(path, text, n, tree_has):
    """`n`: the PR the snapshot belongs to."""
    for f, key, new in COMMENTS:
        if f == path:
            text = block(text, key, new)
    if path == L + "weights.zig" and "if (c.mtp == 0) c.mtp" in text:
        text = text.replace("    const c = try config.parseWith(gpa, json, hf, why);", "    var c = try config.parseWith(gpa, json, hf, why);")
    if path == "zig/src/native/cuda_keep_others_test.zig" and "cuda_also_model_types" not in text:
        text = text.replace(KEEP_OLD, KEEP_NEW)
    if path == "zig/tests/cuda/main.zig" and not tree_has("zig/tests/cuda/ernie5_5_tfq6.zig"):
        text = text.replace(ERNIE, "")
    if path == "zig/src/cuda/moe_glue.zig":
        text = text.replace(MOE_ZIG_OLD, MOE_ZIG_NEW)
    if path == L + "mtp.zig" and n < 13:
        for x in MTP_YARN:
            text = text.replace(x, "")
    if path == L + "kept.zig" and n < 13:
        text = text.replace("if (q.hd) |h| h.below(at) * cache_row", "if (q.hd != null) at * cache_row")
        text = text.replace("h.below(at) * cache_row", "at * cache_row").replace("q.st.mla_layers * q.at * cache_row", "q.st.mla_layers * at * cache_row")
    if path == "zig/tests/ling_vision_main.zig":
        text = text.replace(" else\n        std.mem.readInt(u16, bytes[8..10], .little);", " else std.mem.readInt(u16, bytes[8..10], .little);")
    # 15: the KV8 cache's `row` is not carried; the rig reads the bf16 width as before
    if path == "zig/tests/cuda/ling_lanes_rig.zig":
        text = text.replace("p.pos * p.row), ", "p.pos * ling.forward.cache_width * 2), ")
        text = text.replace("p.pos * q.row))", "p.pos * ling.forward.cache_width * 2))")
    # 15: the slot check's stand-in streams and engine cannot be read, so it turns the kept-rows choice off
    if path == L + "lanes.zig" and "if (s.reuse.saved) |saved|" in text and "slot_rows" not in text:
        text = text.replace(LANES_FIELD, LANES_FIELD + LANES_SLOT_ROWS, 1)
        text = text.replace(LANES_LOWEST, LANES_LOWEST + "        if (!self.slot_rows) return lowest;\n", 1)
        text = text.replace("    var ll: Lanes = .{ .e = undefined };", "    var ll: Lanes = .{ .e = undefined, .slot_rows = false };")
    # 16: the narrower merger reads `mid()`, which the tower weights test's fixture lacked
    if path == "zig/src/vision/qwen_cuda_weights_fixture.zig" and n >= 16 and "mid" not in text:
        text = text.replace("        return c.hidden * 4;\n    }\n", "        return c.hidden * 4;\n    }\n    pub const mid = merged;\n", 1)
    # 17: #2340's base has no video limits in qwen_cuda_media.Limits; 17 carries main's three fields and maxRows
    if path == "zig/src/vision/qwen_cuda_media.zig" and n >= 17 and "max_videos" not in text:
        text = text.replace(MEDIA_LIMITS, MEDIA_LIMITS_MAIN, 1)
        text = text.replace(MEDIA_CHECK, MEDIA_CHECK + MEDIA_ROWS, 1)
    if extra:
        text = extra(path, text, n)
    return text


extra, more_paths = None, []
if EXTRA:
    ns = {}
    exec(open(EXTRA).read(), ns)
    extra, more_paths = ns["extra"], ns.get("more_paths", [])

PATHS = sorted({f for f, _, _ in COMMENTS} | {L + "weights.zig", "zig/src/native/cuda_keep_others_test.zig",
               "zig/tests/cuda/main.zig", "zig/src/cuda/moe_glue.zig", L + "mtp.zig", L + "kept.zig", "zig/tests/ling_vision_main.zig",
               "zig/tests/cuda/ling_lanes_rig.zig", L + "lanes.zig", "zig/src/vision/qwen_cuda_weights_fixture.zig",
               "zig/src/vision/qwen_cuda_media.zig"} | set(more_paths))

# PR 17's MRoPE in the MLA layers moves into 16: these files take 17's version (after the rules) at 16.
MROPE_FILES = ["zig/kernels/cuda/ling_rope3.cu", "zig/src/cuda/kernels.zig", "zig/build/cuda_kernels.zig",
               L + "state.zig", L + "ops.zig", L + "block_mla.zig"]
MSG16 = """ling: add the vision tower and 3D positions for pictures and video

Ling-3.2-flash's tower is the Qwen tower with a narrower first merger
Linear. Pictures and video frames get their time, height and width
positions, and video frames are sampled and sized as the checkpoint
does. The MLA layers can rope each row at its own three positions with
a new kernel, tf_ling_rope3. Tests check the tower against the
checkpoint's own outputs and the kernel against the plain rope.
"""
MSG17 = """ling: serve pictures and video on two ranks

The server's image and video parts now reach Ling-3.2-flash. Picture
prompts set each row's time, height and width for the MLA layers, a
video part reaches the template as type video, and rank 0 broadcasts
the tower's rows to rank 1. Rank 0 counts the tower's driver memory and
the largest request's pixels.
"""


def vision16(more17, main16):
    ls = more17.split("\n")
    at = next(i for i, x in enumerate(ls) if x.startswith("/// tf_ling_rope3 at equal positions"))
    head = ["//! tf-ling-vision's MRoPE check: tf_ling_rope3 against the plain rope and float64."] + ls[1:9]
    more = "\n".join(head + ls[at:])
    m = main16.replace('const lv = @import("ling_vision");\n', 'const lv = @import("ling_vision");\nconst more = @import("ling_vision_more.zig");\n', 1)
    k = "    defer stream.deinit();\n"
    assert k in m and "more.rope" not in m
    m = m.replace(k, k + "    if (!try more.rope(a, ctx.d, stream)) fail = true;\n", 1)
    return more, m


def main():
    commits = git("rev-list", "--reverse", f"{BASE}..{TIP}").decode().split()
    head_of = {git("rev-parse", HEADS[n]).decode().strip(): n for n in HEADS}
    order = []
    n = 7
    for c in commits:
        order.append((c, n))
        if c in head_of:
            assert head_of[c] == n, (c, n)
            n += 1
    assert n == 18, n
    h17 = git("rev-parse", HEADS[17]).decode().strip()
    parent = git("rev-parse", BASE).decode().strip()
    idx = os.path.join(os.environ.get("TMPDIR", "/tmp"), "recut.index")
    out = {}
    for c, n in order:
        os.environ["RECUT_COMMIT"] = c
        env = {"GIT_INDEX_FILE": idx}
        git("read-tree", c, env=env)
        names = set(git("ls-tree", "-r", "--name-only", c).decode().split("\n"))
        has = names.__contains__
        changes = {}
        for p in PATHS:
            t = show(c, p)
            if t is None:
                continue
            u = rules(p, t, n, has)
            if u != t:
                changes[p] = u
        msg = git("log", "-1", "--format=%B", c).decode()
        if c in head_of and n == 16:
            for p in MROPE_FILES:
                changes[p] = rules(p, show(h17, p), 16, has)
            more, m = vision16(show(h17, "zig/tests/ling_vision_more.zig"), show(c, "zig/tests/ling_vision_main.zig"))
            changes["zig/tests/ling_vision_more.zig"] = more
            changes["zig/tests/ling_vision_main.zig"] = rules("zig/tests/ling_vision_main.zig", m, 16, has)
            msg = MSG16
        if c == h17:
            msg = MSG17
        for p, u in changes.items():
            blob = git("hash-object", "-w", "--stdin", inp=u.encode()).decode().strip()
            mode = "100644"
            git("update-index", "--add", "--cacheinfo", f"{mode},{blob},{p}", env=env)
        tree = git("write-tree", env=env).decode().strip()
        date = git("log", "-1", "--format=%aD", c).decode().strip()
        e = dict(ANDERS, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        parent = git("commit-tree", tree, "-p", parent, inp=msg.encode(), env=e).decode().strip()
        if changes:
            print(f"# {c[:10]} PR{n}: {', '.join(sorted(os.path.basename(p) for p in changes))}", file=sys.stderr)
        if c in head_of:
            out[n] = parent
    for n in sorted(out):
        print(n, out[n])


main()
