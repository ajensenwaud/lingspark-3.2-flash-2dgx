#!/usr/bin/env python3
"""List comment lines a branch range adds that read like measurements or history (CONTRIBUTING's lean rules)."""
import re, subprocess, sys

PAT = re.compile(r"tok/s|\bms\b|\bus\b|µs|%|faster|slower|speed|\b20\d\d\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\b"
                 r"|\bwas\b|\bwere\b|used to|before|\bmain'?s?\b|\brelease\b|recipe|branch|commit|#\d+|\b[0-9a-f]{7,}\b"
                 r"|measured|GB10|nv01|gx1\d|earlier|previous|no longer|anymore|now\b", re.I)
COMMENT = re.compile(r"^\s*(//|#(?!include|define|undef|if|endif|else|pragma)|\*)|\s//[ /!]")


def main():
    for rng in sys.argv[1:]:
        out = subprocess.run(["git", "diff", "-U0", rng, "--", "zig", "tools", "packaging"], capture_output=True,
                             text=True, check=True).stdout
        f = None
        for ln in out.splitlines():
            if ln.startswith("+++ "):
                f = ln[6:]
            elif ln.startswith("+") and not ln.startswith("+++"):
                body = ln[1:]
                m = COMMENT.search(body)
                if not m:
                    continue
                text = body[m.start():]
                long = len(body) > 120 and m.start() == len(body) - len(body.lstrip())
                if PAT.search(text) or long:
                    print(f"{rng}\t{f}\t{'LONG ' if long else ''}{text.strip()[:200]}")


if __name__ == "__main__":
    main()
