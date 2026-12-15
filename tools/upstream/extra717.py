"""Extra rules for recut717.py: contract records for tf_ling_kvb (PR 12) and tf_ling_rope3 (PR 16).

Reads nvcc usage from $USAGE_LOG (lines `13.0 sm_80 ling_glue:  Function tf_ling_kvb:` then `... REG:96 ... SHARED:0`).
"""
import os, re

SMS = ["80", "86", "89", "120", "121"]
use = {}  # (ver, kernel) -> {sm: (regs, shared)}
fn = None
for ln in open(os.environ["USAGE_LOG"]):
    m = re.match(r"(13\.\d) sm_(\d+) \w+: .*Function (tf_ling_\w+):", ln)
    if m:
        fn = m.groups()
        continue
    m = re.match(r"(13\.\d) sm_(\d+) \w+: .*REG:(\d+) .*SHARED:(\d+)", ln)
    if m and fn and fn[:2] == m.groups()[:2]:
        use.setdefault((fn[0], fn[2]), {})[fn[1]] = (int(m.group(3)), int(m.group(4)))
        fn = None


def usage(ver, k, bound):
    u = dict(use[(ver, k)])
    # cuobjdump counts sm_120's 1 KiB reserve in tf_ling_kvb's 48 KiB of tiles; the driver, and so the record, does not
    if k == "tf_ling_kvb":
        u = {s: (r, st - 1024 if s in ("120", "121") and st == 50176 else st) for s, (r, st) in u.items()}
    return ".{ " + ", ".join(f".{{ .regs = {u[s][0]}, .static = {u[s][1]}, .bound = {bound} }}" for s in SMS) + " }"


REC = "zig/src/core/contract/ling_cuda_records.zig"
P133 = "zig/src/core/contract/measurements/pending_133.zig"
LIM = "zig/tests/cuda/contract_limits.zig"
more_paths = [REC, P133, LIM]
KVB = (f'    .{{ .launch = .{{ .name = "ling_glue tf_ling_kvb", .symbol = "tf_ling_kvb", .image = "ling_glue", .threads = 256, '
       f'.opt_in = true, .min_sm = 80 }}, .usage = {usage("13.0", "tf_ling_kvb", 256)}, .later_pending = true }},')
# sm_120's 48 KiB of static tiles count its 1 KiB reserve, past the default limit: the loader raises it
GRAPH = "zig/src/families/ling/graph.zig"
KVB_FN = '        m.kvb = try m.mods[4].function("tf_ling_kvb");\n'
KVB_RAISE = "        try m.kvb.allowDynamicShared(1024); // sm_120 adds a 1 KiB reserve to the 48 KiB of static tiles\n"
KVB133 = f'    .{{ .name = "ling_glue tf_ling_kvb", .usage = {usage("13.3", "tf_ling_kvb", 256)} }},'
R3 = (f'    .{{ .launch = .{{ .name = "ling_rope3 tf_ling_rope3", .symbol = "tf_ling_rope3", .image = "ling_rope3", .threads = 32 }}, '
      f'.usage = {usage("13.0", "tf_ling_rope3", 32)}, .later_pending = true }},')
R3133 = f'    .{{ .name = "ling_rope3 tf_ling_rope3", .usage = {usage("13.3", "tf_ling_rope3", 32)} }},'
LIMR3 = '    if (std.mem.eql(u8, name, "ling_rope3")) return kk.ling_rope3;'
# PR 12's commits before the kernel lands
BEFORE_KVB = ("af60fe4027", "3f4e3ad239")


def after(text, anchor, line):
    if line in text:
        return text
    ls = text.split("\n")
    i = next(i for i, x in enumerate(ls) if anchor in x)
    ls.insert(i + 1, line)
    return "\n".join(ls)


def extra(path, text, n):
    c = os.environ.get("RECUT_COMMIT", "")
    kvb = n > 12 or (n == 12 and not c.startswith(BEFORE_KVB))
    if path == GRAPH and KVB_FN in text and KVB_RAISE not in text:
        text = text.replace(KVB_FN, KVB_FN + KVB_RAISE, 1)
    if kvb and path == REC:
        text = after(text, '"ling_glue tf_ling_pattn"', KVB)
    if kvb and path == P133:
        text = after(text, '"ling_glue tf_ling_pattn"', KVB133)
    if n >= 16 and path == REC:
        text = after(text, '"ling_glue tf_ling_kvb"', R3)
        text = text.replace("//! Ling-3.1-flash's own launches: ling_glue's and ling_act's.",
                            "//! Ling's own launches: ling_glue's, ling_act's and ling_rope3's.")
    if n >= 16 and path == P133:
        text = after(text, '"ling_glue tf_ling_kvb"', R3133)
    if n >= 16 and path == LIM:
        text = after(text, '"ling_act")) return kk.ling_act;', LIMR3)
    return text
