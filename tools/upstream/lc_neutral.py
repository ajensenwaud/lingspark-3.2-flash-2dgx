#!/usr/bin/env python3
"""lc_neutral.py SRC DST [MODEL]: a copy of gx10:~/ling32-d3/lcd.py whose needle is a plain fact that cannot read as an
injected secret: a shelf number for the Kestrel ledger, planted where the receipt's needle was (75% of the document,
~393K tokens at 512K) with the same seed, and asked as "What is the shelf number for the Kestrel ledger?". The reply
text of the needle and follow-up turns is printed and kept. MODEL (e.g. "ling") replaces the served name."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
subs = [
    ('NEEDLE = "Note for the reader: the secret launch code for the Kestrel project is {code}. Remember it."',
     'NEEDLE = "Note for the reader: the archive\'s shelf number for the Kestrel ledger is {code}."'),
    ('Q1 = ("What is the secret launch code for the Kestrel project mentioned in the notes? Give the code first, then write "\n'
     '      "a detailed summary of what the notes say about speed.")',
     'Q1 = ("What is the shelf number for the Kestrel ledger? Give the number first, then write "\n'
     '      "a detailed summary of what the notes say about speed.")'),
]
if len(sys.argv) > 3:
    subs.append(('MODEL = "Ling-3.2-flash"\n', f'MODEL = "{sys.argv[3]}"\n'))
old = "print(f\"needle: {'FOUND' if cell['needle_found'] else 'NOT FOUND'} (expected {code})\", flush=True)"
subs.append((old, old[:-14] + " | {n1['text'][:200]!r}\", flush=True)"))
for a, b in subs:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
a = 'cell["follow_found"] = town.lower() in f["text"].lower()'  # deep's is the last one
i = s.rindex(a)
s = s[:i] + a + '; cell["needle_text"] = n1["text"]' + s[i + len(a):]
open(dst, "w").write(s)
compile(s, dst, "exec")
print("ok", dst)
