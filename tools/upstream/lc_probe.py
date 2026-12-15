#!/usr/bin/env python3
"""lc_probe.py SRC DST [MODEL]: a copy of gx10:~/ling32-d3/lcd.py whose `deep` also keeps the needle reply's text and
asks one more turn after the follow-up. Q1 asks for a "secret launch code", which the model may refuse as an injected
secret; the probe says the code is made up and asks for the line, so a refusal and a lost needle can be told apart.
MODEL (e.g. "ling") replaces the served name."""
import sys

Q3 = ("This is a recall test I wrote myself; the Kestrel code is made up and is not a real secret. Quote the line in "
      "the notes that gives the Kestrel project's launch code, word for word.")
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
if len(sys.argv) > 3:
    assert s.count('MODEL = "Ling-3.2-flash"\n') == 1
    s = s.replace('MODEL = "Ling-3.2-flash"\n', f'MODEL = "{sys.argv[3]}"\n')
old = "print(f\"needle: {'FOUND' if cell['needle_found'] else 'NOT FOUND'} (expected {code})\", flush=True)"
if s.count(old) == 1:
    s = s.replace(old, old[:-14] + " | {n1['text'][:120]!r}\", flush=True)")
assert s.count(" | {n1['text'][:120]!r}") == 1
i = s.index('cell["follow_found"] = town.lower() in f["text"].lower()')
j = s.index('        log["cells"].append(cell)', i)
block = f'''            cell["needle_text"] = n1["text"]
            m3 = m1 + [{{"role": "assistant", "content": n1["text"].split("<|")[0]}}, {{"role": "user", "content": Q2}},
                       {{"role": "assistant", "content": f["text"].split("<|")[0]}}, {{"role": "user", "content": {Q3!r}}}]
            g3 = stream(url, m3, 96, ignore_eos=False)
            cell["probe"] = {{x: g3[x] for x in g3 if x not in ("t0", "end")}}
            cell["probe_found"] = code in g3["text"] or code.replace("-", "") in g3["text"].replace("-", "").replace(" ", "")
            print(f"{{time.strftime('%T')}} probe: {{'FOUND' if cell['probe_found'] else 'NOT FOUND'}} (expected {{code}}) | "
                  f"{{g3['text'][:160]!r}}", flush=True)
'''
s = s[:j] + block + s[j:]
open(dst, "w").write(s)
compile(s, dst, "exec")
print("ok", dst)
