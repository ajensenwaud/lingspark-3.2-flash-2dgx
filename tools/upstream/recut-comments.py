#!/usr/bin/env python3
"""Re-cut up-ling-12..17 with whole comments: lines an earlier joining script cut mid-sentence, and the two-line doc
comments the lean checker counted as its 45th problem (PR 12's contract_ling_kvb.zig, PR 15's kept.zig header).

Run in the TensorFold repo. Rebuilds every commit from RC_BASE (up-ling-11) to RC_TIP (up-ling-17) from its own
snapshot with the line rules below, keeps each commit's message, author and dates, and prints `N sha` for each new
head; moves no refs. A rule replaces a whole line (indent included) and lands in the commit that adds the line.
New wording follows the release branch (ling32-release 4c4145107b, ling32-vmem 6b4d7b7d2b), cut to one line.
"""
import os, subprocess, sys

BASE = os.environ.get("RC_BASE", "up-ling-11")
HEADS = {n: os.environ.get(f"RC_{n}", f"refs/up-ling-old5/{n}") for n in range(12, 18)}
TIP = os.environ.get("RC_TIP", HEADS[17])

L = "zig/src/families/ling/"
RULES = {
    L + "ops.zig": [(
        "/// latent.attention with roped keys: 16-key stages on chunks as wide as a row's keys allow, then their merge. Each row",
        "/// latent.attention with roped keys: 16-key stages on chunks as wide as a row's keys allow, then their merge.")],
    "zig/kernels/cuda/ling_kvb.cuh": [(
        "// Ling's MLA prompt keys and values from the latent cache on tensor cores: kv_b's absorbed bf16 copies (wk, wv) over",
        "// Ling's MLA prompt keys and values from latent rows through kv_b's bf16 copies on tensor cores, in a fixed order."), (
        "// out [n][heads][nope 128 | v 128] bf16 = lat [n][ld] (the first 512 dims) through wk, wv [heads][128][512] bf16. Grid",
        "// out [n][heads][nope 128 | v 128] bf16 = lat [n][ld] (the first 512 dims) through wk, wv [heads][128][512] bf16.")],
    "zig/tests/cuda/contract_ling_kvb.zig": [(
        "    /// Kernel and lane each within the contract's float64 bar, so within two bars of each other; NaN and infinity\n"
        "    /// classes equal float64's for both.",
        "    /// Kernel and lane each within the float64 bar, so within two bars of each other; NaN and infinity as float64's.")],
    L + "graph.zig": [(
        "    /// Chunks a windowed graph's decode attention skips at `pos`: whole steps of `window_step` chunks, so a captured",
        "    /// Chunks a windowed graph's attention skips at `pos`, in whole steps of `window_step`; 0 without a window.")],
    L + "steps.zig": [(
        "/// The chunk count a graph of `rows` rows at `st`'s position runs (0 without MLA layers): a multiple of `bucket`, past",
        "/// The chunks a graph of `rows` rows at `st`'s position runs, past any windowed skip: a multiple of `bucket`."), (
        "/// A shared pass's graph: the model (backbone or MTP layer), streams, rows, each stream's KDA copy (a bit each) and the",
        "/// A shared pass's graph: the model (backbone or MTP layer), streams, rows, each stream's KDA copy and the chunk count."), (
        "/// A shared window's forward after eager()'s check: in decode a graph held by streams, rows, KDA copies and chunk",
        "/// A shared window's forward after eager()'s check: in decode, a graph held by streams, rows, KDA copies and chunks.")],
    L + "rope.zig": [(
        "/// What the forward applies under --rope-yarn `factor`: config.json's yarn, else the card's, at that factor. Without",
        "/// What the forward applies under --rope-yarn `factor`: config.json's yarn, else the card's, at that factor.")],
    L + "draft_shared.zig": [(
        "//! Several streams' MTP drafts in one pass a step: every stream's kept rows go through the MTP layer together, then",
        "//! Several streams' MTP drafts in one pass a step: their rows go through the MTP layer and its head together.")],
    L + "lanes.zig": [(
        "/// A shared forward's ms by its rows across streams, until measured: the one-row forward, then each row's experts",
        "/// A shared forward's ms by its rows, until measured: the one-row forward, then each row's experts and attention."), (
        "    /// A new stream's slot: the slot holding its kept state's rows when free, else a free slot whose rows no kept state",
        "    /// A new stream's slot: its kept state's slot when free, else a free slot no kept state needs, else the oldest.")],
    L + "mtp.zig": [(
        "    /// Several streams' rows through the layer in one pass: `segs` over their own MTP states, `next` and `hidden` (bf16",
        "    /// Several streams' rows through the layer in one pass: `segs` over their own MTP states, rows in segment order.")],
    L + "kept.zig": [(
        "//! Ling's kept prompt states: a state copies its KDA part and held row. Its cache rows stay in the slot it was kept in,\n"
        "//! which no later write below its position may touch (`written` marks it stale when one does).",
        "//! Ling's kept prompt states: a state copies its KDA part and held row; its cache rows stay in the slot it was kept in.")],
    "zig/tests/cuda/ling_lanes_bytes.zig": [(
        "/// States kept on slot 2, which its stream then leaves, while other streams use the cache. Each state then resumes on",
        "/// States kept on slot 2 while other streams use the cache resume on another slot and their own as a fresh pass.")],
    "zig/kernels/cuda/ling_rope3.cu": [(
        "// Ling-3.2's MRoPE on the MLA's 64 roped columns (GPT-J pairs): pair i turns at its row's time, height or width",
        "// Ling-3.2's MRoPE on the MLA's 64 roped columns (GPT-J pairs): each pair turns at its row's time, height or width.")],
    L + "vision_rope.zig": [(
        "//! Ling-3.2's pictures and video in the text model: the shared Qwen tower's settings for its checkpoint, and the 3D",
        "//! Ling-3.2's pictures and video in the text model: the Qwen tower's settings for its checkpoint and 3D rope positions."), (
        "/// The checkpoint's own video reader (bailingmm_utils_video.py, v1_fetch_video, its default) samples and sizes a clip",
        "/// The checkpoint's own video reader (v1_fetch_video) samples two frames a second and sizes each frame on its own."), (
        "/// What v1_fetch_video and the processor make of clip `s` (a qwen_vl video Source) as `Plan`: its frames, their size",
        "/// What v1_fetch_video and the processor make of clip `s` as `Plan`: its frames, their size and each pair's time."), (
        "/// The position a rope frequency pair reads. Ling's \"video rope\" gives the first height + width pairs to height and",
        "/// The position a rope frequency pair reads: the first height + width pairs alternate height and width, the rest time."), (
        "/// get_rope_index for one prompt: each token's time, height and width positions into `pos`. Every run of picture or",
        "/// get_rope_index for one prompt: each token's time, height and width positions into `pos`; returns the rope delta."), (
        "    // The served test clip (tools/vision_clip.py): eight 256 x 256 frames at 2 fps. The checkpoint's processor reads",
        "    // The served test clip (tools/vision_clip.py): eight 256 x 256 frames at 2 fps, read as four pairs, 318 tokens."), (
        "    // Other clip shapes, pinned to the checkpoint's own functions (tools/vision_clip_ref.py): frames, rate, height,",
        "    // Other clip shapes, pinned to the checkpoint's own functions (tools/vision_clip_ref.py): frames read, sizes.")],
    "zig/tests/ling_vision_main.zig": [(
        "//! `tf-ling-vision <vision dir> <pack dir> <reference dir>`: Ling-3.2's tower, picture preprocessing and 3D rope",
        "//! `tf-ling-vision <vision dir> <pack dir> <reference dir>`: Ling-3.2's tower, preprocessing and 3D rope positions.")],
    L + "pictures.zig": [(
        "//! Ling-3.2's pictures and video on the server: the shared Qwen tower on rank 0, its rows sent to the other rank, the",
        "//! Ling-3.2's pictures and video on the server: the Qwen tower on rank 0, its rows sent to the other rank and spliced."), (
        "    /// A clip's frames as pairs, sampled and sized as the checkpoint's own video reader does (vision_rope.zig), each",
        "    /// A clip's frames as pairs, sampled and sized as the checkpoint's video reader does, each pair in one tower call."), (
        "/// What the tower takes on a GB10 beyond its arena: its kernels, cuBLASLt's handle and the kernels cuBLASLt loads on",
        "/// What the tower takes on a GB10 beyond its arena: its kernels, cuBLASLt's handle and the kernels cuBLASLt loads."), (
        "/// Host bytes rank 0 holds for the largest request the server admits, in the memory the GPU shares: its pixels in fp32,",
        "/// Host bytes rank 0 holds for the largest request the server admits, in the memory the GPU shares; 0 on other ranks.")],
    "zig/src/server/ling_video_test.zig": [(
        "//! Ling 3.2's video parts through the chat route: OpenAI's video_url parts and plain video parts reach Ling's chat",
        "//! Ling 3.2's video parts through the chat route: video_url and plain video parts reach the template as type video.")],
    "zig/src/server/messages.zig": [(
        "/// One video part as the template and video path read it: {\"type\": `kind`, \"video_url\": {\"url\"}, \"video\": null}. A",
        "/// One video part as the template and video path read it: {\"type\": `kind`, \"video_url\": {\"url\"}, \"video\": null}.")],
}
for _p, _rs in RULES.items():
    for _o, _n in _rs:
        assert len(_n) <= 120 and "\n" not in _n, (_p, len(_n), _n)
USED = set()


def rules(path, text):
    for old, new in RULES[path]:
        if old + "\n" in text:
            assert text.count(old + "\n") == 1, (path, old[:40])
            text = text.replace(old + "\n", new + "\n")
            USED.add(old)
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
    idx = os.path.join(os.environ.get("TMPDIR", "/tmp"), "recut-comments.index")
    n, out = 12, {}
    for c in git("rev-list", "--reverse", "--first-parent", f"{BASE}..{TIP}").split():
        env = {"GIT_INDEX_FILE": idx}
        git("read-tree", c, env=env)
        changed = []
        for p in RULES:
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
    missing = [o[:60] for rs in RULES.values() for o, _ in rs if o not in USED]
    assert not missing, missing
    for k in sorted(out):
        print(k, out[k])


main()
