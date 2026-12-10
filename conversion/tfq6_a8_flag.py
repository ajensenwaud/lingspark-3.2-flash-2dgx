#!/usr/bin/env python3
"""Set or clear TFQ6's A8 flag (FLAG_A8_HADAMARD) on .tffp6 shards in place.

TFQ's converters write the same weight words with or without --a8; the flag lives only in the shard header (offset
12) and each tensor's metadata (offset 76). No checksum covers either field: each tensor's XXH64 covers its weight
words alone. Usage: tfq6_a8_flag.py on|off FILE...
"""
import struct, sys

MAGIC, A8, META = 0x36504654, 0x8, 128

def flip(path, on):
    with open(path, "r+b") as f:
        h = f.read(64)
        magic, ver, n, flags = struct.unpack_from("<IIII", h, 0)
        off_meta = struct.unpack_from("<Q", h, 16)[0]
        if magic != MAGIC or ver != 6:
            sys.exit(f"{path}: not a TFP6 v6 shard")
        f.seek(12); f.write(struct.pack("<I", (flags | A8) if on else (flags & ~A8)))
        for i in range(n):
            at = off_meta + i * META + 76
            f.seek(at); m = struct.unpack("<I", f.read(4))[0]
            f.seek(at); f.write(struct.pack("<I", (m | A8) if on else (m & ~A8)))
    return n

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("on", "off"):
        sys.exit(__doc__)
    for p in sys.argv[2:]:
        print(p, flip(p, sys.argv[1] == "on"), "tensors")
