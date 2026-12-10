#!/usr/bin/env python3
"""cmp_w.py A B [A B ...]: two ling-tp outputs (TFLTP001), row by row: how many rows' bf16 logits are byte-equal."""
import struct, sys


def load(p):
    b = open(p, "rb").read()
    assert b[:8] == b"TFLTP001", p
    world, vocab, rows = struct.unpack("<III", b[8:20])
    toks = b[20:20 + 4 * rows]
    return vocab, rows, toks, b[20 + 4 * rows:]


tot = eq = 0
for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
    va, ra, ta, la = load(a)
    vb, rb, tb, lb = load(b)
    assert (va, ra) == (vb, rb), (a, b)
    same = sum(la[r * va * 2:(r + 1) * va * 2] == lb[r * va * 2:(r + 1) * va * 2] and ta[4 * r:4 * r + 4] == tb[4 * r:4 * r + 4]
               for r in range(ra))
    print(f"{a} vs {b}: {same}/{ra} rows byte-equal")
    tot += ra
    eq += same
print(f"TOTAL {eq}/{tot} rows byte-equal")
sys.exit(0 if eq == tot else 1)
