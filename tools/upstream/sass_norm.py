#!/usr/bin/env python3
"""Compare cuobjdump -sass output by kernel, ignoring layout.

Usage: sass_norm.py A.sass B.sass [pattern] [--show N]

Each instruction keeps its opcode and operands. Addresses, /*offset*/ comments, encodings,
branch targets, relocations (`(sym)`, 32@lo/hi) and constant bank offsets are dropped, so two
kernels match when they run the same instructions in the same order on the same registers.
"""
import difflib
import gzip
import re
import sys

INS = re.compile(r"^\s+/\*[0-9a-f]+\*/\s+(.*?)\s*;")
FUN = re.compile(r"^\s+Function : (\S+)")
CBANK = re.compile(r"c\[0x[0-9a-f]+\]\[[^\]]+\]")
RELOC = re.compile(r"(32@(lo|hi)\()?`\([^)]*\)\)?")
HEX = re.compile(r"0x[0-9a-f]+")
BRANCH = ("BRA", "BSSY", "CALL", "JMP", "JMX", "BRX", "SSY", "PBK", "PCNT", "BREAK", "RET")


def norm(ins):
    ins = RELOC.sub("SYM", CBANK.sub("c[B][O]", ins))
    op = ins.lstrip("@!P0123456789T ").split(" ")[0]
    if op.split(".")[0] in BRANCH:
        ins = HEX.sub("ADDR", ins)
    return ins


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    out, cur = {}, None
    with opener(path, "rt") as f:
        for line in f:
            m = FUN.match(line)
            if m:
                cur = out.setdefault(m.group(1), [])
                continue
            m = INS.match(line)
            if m and cur is not None:
                cur.append(norm(m.group(1)))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
    if show:
        args = [a for a in args if a != str(show)]
    a, b = load(args[0]), load(args[1])
    pat = re.compile(args[2] if len(args) > 2 else ".")
    for name in sorted(n for n in a if pat.search(n)):
        x, y = a[name], b.get(name)
        if y is None:
            print(f"{name} n={len(x)} absent")
            continue
        print(f"{name} n={len(x)}/{len(y)} {'same' if x == y else 'differs'}")
        if x != y and show:
            sm = difflib.SequenceMatcher(None, x, y, autojunk=False)
            for tag, i1, i2, j1, j2 in [o for o in sm.get_opcodes() if o[0] != "equal"][:show]:
                print(f"  {tag} a[{i1}:{i2}] b[{j1}:{j2}]")
                for s in x[i1:min(i2, i1 + 4)]:
                    print(f"    - {s}")
                for s in y[j1:min(j2, j1 + 4)]:
                    print(f"    + {s}")


if __name__ == "__main__":
    main()
