"""cmp_tp.py A B: two ling-tp outputs (TFLTP001): tokens equal, per-row logits rel L2 and top-1 agreement."""
import array
import math
import struct
import sys


def read(path):
    b = open(path, "rb").read()
    assert b[:8] == b"TFLTP001", path
    world, vocab, rows = struct.unpack_from("<3I", b, 8)
    toks = list(struct.unpack_from(f"<{rows}I", b, 20))
    raw = array.array("H")
    raw.frombytes(b[20 + 4 * rows:20 + 4 * rows + 2 * rows * vocab])
    f = array.array("I", (x << 16 for x in raw))
    logits = array.array("f")
    logits.frombytes(f.tobytes())
    return world, vocab, rows, toks, logits


wa, va, ra, ta, la = read(sys.argv[1])
wb, vb, rb, tb, lb = read(sys.argv[2])
assert va == vb, (va, vb)
rows = min(ra, rb)
same = sum(1 for i in range(rows) if ta[i] == tb[i])
first = next((i for i in range(rows) if ta[i] != tb[i]), None)
worst = 0.0
top = 0
for r in range(rows):
    x = la[r * va:(r + 1) * va]
    y = lb[r * va:(r + 1) * va]
    num = math.sqrt(sum((p - q) ** 2 for p, q in zip(x, y)))
    den = math.sqrt(sum(q * q for q in y)) or 1.0
    worst = max(worst, num / den)
    if r < 6 or "-v" in sys.argv:
        print(f"row {r}: rel L2 {num / den:.3e}, tokens {ta[r]} {tb[r]}")
    top += max(range(va), key=x.__getitem__) == max(range(va), key=y.__getitem__)
print(f"world {wa} vs {wb}, {rows} rows: tokens equal {same}/{rows} (first differs at {first}), "
      f"top-1 agree {top}/{rows}, worst row logits rel L2 {worst:.3e}")
