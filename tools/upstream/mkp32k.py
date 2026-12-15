#!/usr/bin/env python3
"""mkp32k.py URL SRC_DIR OUT N: the first N token ids of TensorFold's own docs (public, Apache-2.0) through /tokenize."""
import json, pathlib, sys, urllib.request

url, src, out, n = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(src.glob("docs/**/*.md")))
body = {"messages": [{"role": "user", "content": "Read these notes.\n\n" + text[: n * 6]}], "add_generation_prompt": True}
req = urllib.request.Request(url + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"})
ids = json.load(urllib.request.urlopen(req, timeout=600))["tokens"]
assert len(ids) >= n, f"only {len(ids)} tokens"
json.dump(ids[:n], open(out, "w"))
print(f"{out}: {n} ids of {len(ids)}")
