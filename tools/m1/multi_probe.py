#!/usr/bin/env python3
"""multi_probe.py URL OUT.json [--streams 1,2,4,8] [--arms plain,mtp] [--tokens 512]

Eight fixed prompts, greedy, thinking off, ignore_eos (mtp_probe.py's request). For each stream count N the eight
prompts run in groups of N at once (N=1: each alone). Prints each group's aggregate tok/s (all tokens over the span
from the first stream's first token to the last stream's last) and the mean per-stream decode tok/s, then two gates:
every reply equals its prompt's solo plain reply (concurrent == solo, drafted == plain).
"""
import argparse, json, os, sys, threading

sys.path.insert(0, os.path.expanduser("~/ling32-exact"))
import mtp_probe as mp  # noqa: E402

EXTRA = {
    "sql": "Design a PostgreSQL schema for a library lending system with members, books, copies, loans and holds. "
           "Write the CREATE TABLE statements with constraints and indexes, then five useful queries with comments.",
    "story": "Write a long short story about a lighthouse keeper on a remote island who receives a letter that was "
             "posted forty years ago. Develop the characters, the setting and the twist slowly.",
}
NAMES = ["chat", "code", "agent", "report", "rust", "zh", "sql", "story"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--arms", default="plain,mtp")
    ap.add_argument("--tokens", type=int, default=512)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    texts = dict(mp.SHORT, **EXTRA)
    mp.stream(url, "Say hi.", 8, True, False, 0)  # warm
    rows, solo = [], {}
    for n in [int(x) for x in a.streams.split(",")]:
        for arm in a.arms.split(","):
            draft = arm != "plain"
            aggs, per = [], []
            for g in range(0, len(NAMES), n):
                names = NAMES[g:g + n]
                got = [None] * len(names)

                def go(k, p):
                    got[k] = mp.stream(url, texts[p], a.tokens, draft, False, 1234)
                    got[k].update(prompt=p, arm=arm, streams=n)
                th = [threading.Thread(target=go, args=(k, p)) for k, p in enumerate(names)]
                [t.start() for t in th]
                [t.join() for t in th]
                agg = sum(r["tokens"] for r in got) / max(1e-9, max(r["t2"] for r in got) - min(r["t1"] for r in got))
                aggs.append(agg)
                for r in got:
                    r["aggregate_tps"] = round(agg, 2)
                    per.append(r["decode_tps"])
                    if n == 1 and arm == "plain":
                        solo[r["prompt"]] = r["sha"]
                rows.extend(got)
            spec = [r.get("spec") for r in rows if r["streams"] == n and r["arm"] == arm]
            print(f"x{n} {arm:5s}: aggregate {sum(aggs) / len(aggs):6.2f} tok/s (groups {[round(x, 1) for x in aggs]}),"
                  f" per stream {sum(per) / len(per):5.2f}; spec {spec}", flush=True)
    bad_c = [(r["prompt"], r["streams"], r["arm"]) for r in rows if r["arm"] == "plain" and solo.get(r["prompt"]) != r["sha"]]
    bad_d = [(r["prompt"], r["streams"], r["arm"]) for r in rows if r["arm"] != "plain" and solo.get(r["prompt"]) != r["sha"]]
    print(f"GATE concurrent == solo (plain): {'PASS' if not bad_c else 'FAIL ' + str(bad_c)}")
    print(f"GATE drafted == plain solo: {'PASS' if not bad_d else 'FAIL ' + str(bad_d)}")
    json.dump(rows, open(a.out, "w"), indent=1)
    sys.exit(1 if bad_c or bad_d else 0)


if __name__ == "__main__":
    main()
