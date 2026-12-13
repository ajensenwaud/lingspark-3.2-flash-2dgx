#!/usr/bin/env python3
"""collect_code.py: source files from local repositories as code.jsonl ({"path", "text"}) for make_data.py.

  python3 collect_code.py OUT.jsonl ~/code/TensorFold-ahead ~/code/exllamav3 ~/code/TFQ ...
Files of 400-24,000 characters with a source suffix; .git, build and vendored dirs skipped; one copy per content.
"""
import hashlib, json, os, sys

SUFFIX = (".zig", ".py", ".cu", ".cuh", ".h", ".cpp", ".c", ".rs", ".ts", ".go", ".sh", ".md", ".metal")
SKIP = {".git", "zig-out", ".zig-cache", "node_modules", "build", "dist", "vendor", "third_party", "__pycache__"}

seen, n = set(), 0
with open(sys.argv[1], "w") as out:
    for root in sys.argv[2:]:
        root = os.path.expanduser(root)
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP and not x.startswith(".")]
            for f in files:
                if not f.endswith(SUFFIX):
                    continue
                p = os.path.join(d, f)
                try:
                    t = open(p, encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                h = hashlib.sha1(t.encode()).hexdigest()
                if not 400 <= len(t) <= 24000 or h in seen:
                    continue
                seen.add(h)
                out.write(json.dumps({"path": os.path.relpath(p, os.path.dirname(root)), "text": t}) + "\n")
                n += 1
print(n, "files")
