#!/usr/bin/env python3
"""Re-cut up-ling-7..17 so the series adds as few lines as possible to main's crowded Zig files.

Each commit's tree is its old tree with the affected files rewritten from that commit's own content, so every move
lands in the commit that adds the lines. Writes new commits only; `--apply` moves the branches (old heads are kept
under refs/up-ling-old14/). Git plumbing only, no build.
"""
import os
import re
import subprocess
import sys

R = "/home/aj/code/tf-upmain"
BASE = "536eb68b1"
TOP = "up-ling-17"
SCRATCH = os.environ.get("TMPDIR", "/tmp")


def git(*a, inp=None, env=None):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run(["git", "-C", R, *a], input=inp, capture_output=True, text=True, env=e)
    if p.returncode:
        sys.exit(f"git {' '.join(a)}: {p.stderr}")
    return p.stdout


def show(c, path):
    p = subprocess.run(["git", "-C", R, "show", f"{c}:{path}"], capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else None


def fmt(src):
    p = subprocess.run(["zig", "fmt", "--stdin"], input=src, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"zig fmt: {p.stderr}\n{src[:2000]}")
    return p.stdout


def sub(s, old, new, count=1):
    if s.count(old) != count:
        sys.exit(f"expected {count} of {old!r}, found {s.count(old)}")
    return s.replace(old, new)


# --- cuda_refusal.zig: Ling's MTP flag checks into ling_refusal.zig, one hook line left behind
LING_IS = '@import("ling_refusal.zig").is(o)'
HOOK = '    if (@import("ling_refusal.zig").refusal(o)) |why| return why;\n'
WINDOW = ('    if (o.mtp_window != null and !ling_type) return "--mtp-window: only Ling\'s MTP layer reads a window of keys; '
          'serve without --mtp-window";\n')


def refusal(s):
    s = sub(s, '        const ling = std.mem.eql(u8, o.model_type, "bailing_hybrid") or '
               'std.mem.eql(u8, o.model_type, "bailing_moe_v3_vl");\n', "")
    s = sub(s, '        if (ling and o.mtp_confidence != null) return "--mtp-confidence is not supported by Ling\'s MTP '
               'layer";\n', "")
    s = sub(s, "if (!qwen_mtp and !ling and ", f"if (!qwen_mtp and !{LING_IS} and ")
    window = WINDOW in s
    if window:
        s = sub(s, '    const ling_type = std.mem.eql(u8, o.model_type, "bailing_hybrid") or '
                   'std.mem.eql(u8, o.model_type, "bailing_moe_v3_vl");\n', "")
        s = sub(s, WINDOW, HOOK)
    else:
        s = sub(s, '    if (o.policy.len > 0) return', HOOK + '    if (o.policy.len > 0) return')
    if "!ling_type and " in s:
        s = sub(s, "!ling_type and ", f"!{LING_IS} and ")
    m = re.search(r'\ntest "Ling takes --mtp-drafts[^"]*" \{\n.*?\n\}\n', s, re.S)
    if not m or "ling_type" in s or " ling " in s:
        sys.exit("cuda_refusal: Ling test or names left")
    test = m.group(0)
    s = s[: m.start()] + "\n" + s[m.end():] if m.end() < len(s) else s[: m.start()] + "\n"
    s = s.rstrip("\n") + "\n"
    win = ('    if (o.mtp_window != null and !is(o)) return "--mtp-window: only Ling\'s MTP layer reads a window of keys; '
           'serve without --mtp-window";\n') if window else ""
    lr = ('//! What the CUDA server refuses for Ling\'s MTP flags; cuda_refusal.backend calls it after the other families.\n'
          'const std = @import("std");\n'
          'const api = @import("engine_api");\n'
          'const backend = @import("cuda_refusal.zig").backend;\n\n'
          '/// Ling-3.1 and Ling-3.2, text and vision checkpoints alike.\n'
          'pub fn is(o: api.Open) bool {\n'
          '    return std.mem.eql(u8, o.model_type, "bailing_hybrid") or std.mem.eql(u8, o.model_type, "bailing_moe_v3_vl");\n'
          '}\n\n'
          '/// Ling\'s MTP layer takes --mtp-drafts and refuses --mtp-confidence.\n'
          'pub fn refusal(o: api.Open) ?[]const u8 {\n'
          '    if (is(o) and o.mtp_confidence != null) return "--mtp-confidence is not supported by Ling\'s MTP layer";\n'
          + win +
          '    return null;\n'
          '}\n' + test)
    return s, lr


# --- ling/config.zig: Ling-3.2's wrapper and 3D rope parsing into config_vl.zig
CONFIG_VL = '''//! Ling-3.2-flash's config.json: the Ling-3.1 text model under text_config, and the 3D rope for pictures and video.
const std = @import("std");
const config = @import("config.zig");
const ObjectMap = std.json.ObjectMap;

/// Ling-3.2 wraps the same text model for images and video: its fields sit under text_config.
pub fn wraps(top: ObjectMap) bool {
    return archIs(top, "BailingMoeV3VLForConditionalGeneration") and std.mem.eql(u8, modelType(top), "bailing_moe_v3_vl");
}

/// The object holding the text model's fields; refuses a checkpoint that is neither Ling-3.1 nor Ling-3.2.
pub fn textModel(top: ObjectMap, vl: bool, why: *config.Why) !ObjectMap {
    const tv = if (vl) top.get("text_config") else null;
    if (vl and (tv == null or tv.? != .object)) {
        why.set("bailing_moe_v3_vl without a text_config object", .{});
        return error.BadConfig;
    }
    const o = if (vl) tv.?.object else top;
    if (!(vl or archIs(o, "BailingMoeV3ForCausalLM")) or !std.mem.eql(u8, modelType(o), "bailing_hybrid")) {
        why.set("not a Ling-3.1 or 3.2 checkpoint: model_type bailing_hybrid, or bailing_moe_v3_vl around it", .{});
        return error.NotLing;
    }
    return o;
}

'''
TAIL_VL = '''
fn archIs(o: ObjectMap, name: []const u8) bool {
    const a = o.get("architectures") orelse return false;
    return a == .array and a.array.items.len == 1 and a.array.items[0] == .string and std.mem.eql(u8, a.array.items[0].string, name);
}

fn modelType(o: ObjectMap) []const u8 {
    const v = o.get("model_type") orelse return "";
    return if (v == .string) v.string else "";
}
'''


def config(s):
    s = sub(s, 'const route = @import("route.zig");\n', 'const route = @import("route.zig");\nconst config_vl = @import("config_vl.zig");\n')
    a, t = s.index("fn archIs("), s.index("fn tokens(")
    moved = s[a:t]
    m = re.search(r"(/// Ling-3.2's 3D rope.*?\nfn mropeSection\(.*?\n\}\n)", moved, re.S)
    if not m:
        sys.exit("config: mropeSection not found")
    rope = m.group(1).replace("fn mropeSection(o: std.json.ObjectMap, c: *const Config, why: *Why)",
                              "pub fn mropeSection(o: ObjectMap, c: *const config.Config, why: *config.Why)")
    if "pub fn mropeSection(o: ObjectMap" not in rope:
        sys.exit("config: mropeSection signature changed")
    s = s[:a] + s[t:]
    i, j = s.index("    const top = parsed.value.object;\n"), s.index("        return error.NotLing;\n    }\n")
    s = s[:i] + ("    const top = parsed.value.object;\n    const vl = config_vl.wraps(top);\n"
                 "    const o = try config_vl.textModel(top, vl, why);\n") + s[j + len("        return error.NotLing;\n    }\n"):]
    s = sub(s, "try mropeSection(o, &c, why);", "try config_vl.mropeSection(o, &c, why);")
    if "archIs" in s:
        sys.exit("config: archIs left")
    return s, CONFIG_VL + rope + TAIL_VL


# --- environment_valid_cases.zig: Ling's rows into environment_ling_valid.zig, joined on main's closing line
ENV_ROWS = ('    .{ .name = "TF_LING_MLA_FAST", .raw = "1", .n = 1 },\n', '    .{ .name = "TF_LING_RANK", .raw = "1", .n = 1 },\n',
            '    .{ .name = "TF_LING_WORLD", .raw = "2", .n = 2 },\n')
ENV_LING = ('//! Valid-value rows for Ling\'s CUDA switches, concatenated into environment_valid_cases.zig.\n'
            'pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {\n    return Cases(Case).all;\n}\n\n'
            'fn Cases(comptime Case: type) type {\n    return struct {\n        const all = [_]Case{\n'
            + "".join("        " + r[4:] for r in ENV_ROWS) + '        };\n    };\n}\n')


def env(s):
    for r in ENV_ROWS:
        s = sub(s, r, "")
    end = '} ++ @import("environment_inkling2_valid.zig").cases(Case);\n'
    s = sub(s, end, end[:-2] + ' ++ @import("environment_ling_valid.zig").cases(Case);\n')
    return s


# --- vision/qwen_cuda.zig: the merger width as an optional field, no helper
def qwen(s):
    s = sub(s, "    merger_mid: usize = 0, // the merger's first Linear's width: 0 is the merged width (Ling's projector: 4,096)\n",
            "    merger_mid: ?usize = null, // the merger's first Linear's width when it is not the merged width (Ling's)\n")
    s = sub(s, "    /// The merger's first Linear's output width.\n    pub fn mid(c: Config) usize {\n"
               "        return if (c.merger_mid == 0) c.merged() else c.merger_mid;\n    }\n\n", "")
    s = sub(s, "        const mid = c.mid();\n        n += 2 * a(hidden * 2) + a(mid * merged * 2) + a(mid * 2) + a(out_hidden * mid * 2)",
            "        n += 2 * a(hidden * 2) + a((c.merger_mid orelse merged) * merged * 2) + a((c.merger_mid orelse merged) * 2)"
            " + a(out_hidden * (c.merger_mid orelse merged) * 2)")
    s = sub(s, "c.mid()", "c.merger_mid orelse merged", 3)
    return s


def weights(s):
    return sub(s, "c.mid()", "c.merger_mid orelse merged", 3)


# --- build/cuda.zig: Ling's runner module and vision check through ling_vision.zig, in place of the ling_cuda line
def build_cuda(s):
    s = sub(s, '    @import("ling_vision.zig").targets(b, target, optimize, cuda, mods.core, mods.qwen_vision);\n', "")
    s, n = re.subn(r'    runner\.addImport\("ling_cuda", engines_build\.lingCuda\(b, target, optimize, cuda, mods\.core, mods\.lanes, '
                   r'runner\.import_table\.get\("glm_cuda"\)\.\?(, mods\.qwen_vision)?\)\);\n',
                   '    @import("ling_vision.zig").targets(b, target, optimize, cuda, mods.core, mods.lanes, mods.qwen_vision, runner);\n', s)
    if n != 1:
        sys.exit("build/cuda.zig: ling_cuda line not found")
    return s


def ling_vision(s, with_vision):
    s = sub(s, "//! Ling-3.2's vision check: tf-ling-vision runs the shared Qwen tower on the checkpoint's own reference inputs.\n",
            "//! Ling's CUDA family for the test runner, and tf-ling-vision: the Qwen tower on Ling-3.2's reference inputs.\n")
    s = sub(s, "    core: *std.Build.Module,\n    qwen_vision: *std.Build.Module,\n) void {\n",
            "    core: *std.Build.Module,\n    lanes: *std.Build.Module,\n    qwen_vision: *std.Build.Module,\n"
            "    runner: *std.Build.Module,\n) void {\n    const glm = runner.import_table.get(\"glm_cuda\").?;\n"
            "    runner.addImport(\"ling_cuda\", @import(\"cuda_engines.zig\").lingCuda(b, target, optimize, cuda, core, lanes, glm"
            + (", qwen_vision" if with_vision else "") + "));\n")
    return s


P = {"ref": "zig/src/native/cuda_refusal.zig", "lref": "zig/src/native/ling_refusal.zig",
     "cfg": "zig/src/families/ling/config.zig", "cvl": "zig/src/families/ling/config_vl.zig",
     "env": "zig/src/platform/environment_valid_cases.zig", "envl": "zig/src/platform/environment_ling_valid.zig",
     "qw": "zig/src/vision/qwen_cuda.zig", "qww": "zig/src/vision/qwen_cuda_weights.zig",
     "bc": "zig/build/cuda.zig", "lv": "zig/build/ling_vision.zig", "eng": "zig/build/cuda_engines.zig"}


def overrides(c):
    out = {}
    s = show(c, P["ref"])
    if s and "const ling = std.mem.eql" in s:
        out[P["ref"]], out[P["lref"]] = refusal(s)
    s = show(c, P["cfg"])
    if s and "fn archIs(" in s:
        out[P["cfg"]], out[P["cvl"]] = config(s)
    s = show(c, P["env"])
    if s and "TF_LING_MLA_FAST" in s:
        out[P["env"]], out[P["envl"]] = env(s), ENV_LING
    s = show(c, P["qw"])
    if s and "merger_mid" in s:
        out[P["qw"]], out[P["qww"]] = qwen(s), weights(show(c, P["qww"]))
    s = show(c, P["bc"])
    if s and "ling_vision.zig" in s:
        out[P["bc"]] = build_cuda(s)
        out[P["lv"]] = ling_vision(show(c, P["lv"]), "qwen_vision: *std.Build.Module) *std.Build.Module" in show(c, P["eng"]))
    return {k: fmt(v) for k, v in out.items()}


def main():
    apply = "--apply" in sys.argv
    commits = git("rev-list", "--reverse", f"{BASE}..{TOP}").split()
    heads = {git("rev-parse", f"up-ling-{i}").strip(): i for i in range(7, 18)}
    idx = os.path.join(SCRATCH, "recut-lengths.index")
    parent, new = git("rev-parse", BASE).strip(), {}
    for c in commits:
        env = {"GIT_INDEX_FILE": idx}
        git("read-tree", f"{c}^{{tree}}", env=env)
        for path, text in overrides(c).items():
            blob = git("hash-object", "-w", "--stdin", inp=text).strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
        tree = git("write-tree", env=env).strip()
        raw = git("cat-file", "commit", c)
        hdr, msg = raw.split("\n\n", 1)
        a = re.search(r"^author (.*) <(.*)> (\d+ [+-]\d{4})$", hdr, re.M)
        env = {"GIT_AUTHOR_NAME": a.group(1), "GIT_AUTHOR_EMAIL": a.group(2), "GIT_AUTHOR_DATE": a.group(3)}
        parent = git("commit-tree", tree, "-p", parent, inp=msg, env=env).strip()
        new[c] = parent
        if c in heads:
            print(f"up-ling-{heads[c]} {c[:10]} -> {parent[:10]}")
    os.remove(idx)
    if apply:
        for old, i in heads.items():
            git("update-ref", f"refs/up-ling-old14/up-ling-{i}", old)
            git("update-ref", f"refs/heads/up-ling-{i}", new[old], old)
        print("branches moved; old heads under refs/up-ling-old14/")


if __name__ == "__main__":
    main()
