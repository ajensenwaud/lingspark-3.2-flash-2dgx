#!/usr/bin/env python3
"""lc.py: G4 client for the Ling-3.2 serve (stdlib only). Greedy, thinking off, streamed.

  lc.py short URL OUT.json            4 fixed short prompts, 256 tokens plain and drafted (texts kept: YaRN sanity)
  lc.py multi URL OUT.json --streams 8   8 distinct short prompts at once, 256 tokens each, aggregate tok/s
  lc.py ladder URL OUT.json --sizes 131072,262144,524288,921600 [--max-hours 3]
      cold prompts cut from one document (each cell's text extends the last; a fresh nonce leads each so nothing
      is cached), 256 tokens plain after each; the first cell is repeated drafted (prompt cached) and compared; the
      last cell carries the needle question, then a follow-up turn in the same conversation asks a second fact.
      A cell projected over --max-hours from the last cell's rate is skipped.
"""
import argparse, glob, hashlib, json, os, random, sys, threading, time, urllib.request

MODEL = "ling"
SHORT = {
    "chat": "Explain to a curious teenager how a heat pump moves heat from a cold place to a warm one. Use an everyday analogy and keep going until you have covered efficiency and why it drops in very cold weather.",
    "code": "Write a complete Python module implementing an LRU cache with a time-to-live per entry, thread safety, hit/miss statistics and a decorator for memoising functions. Include docstrings and a small self-test under __main__.",
    "agent": "You are an operations agent with tools search_logs(query, since), restart_service(name), page_oncall(team, summary) and open_ticket(title, body, severity). A checkout service is returning 502 errors for 20% of requests. Produce your full plan as a JSON array of tool calls with arguments and a one-line rationale for each, then explain how you would verify the fix.",
    "report": "Write a structured technical report on running large language models on local hardware: memory bandwidth limits, quantisation trade-offs, batching, speculative decoding and how to benchmark fairly. Use headings and keep writing in depth.",
    "math": "A train leaves a station at 09:40 travelling at 84 km/h. A second train leaves the same station at 10:05 on the same track at 112 km/h. At what time does the second train catch the first, and how far from the station? Show each step.",
    "zh": "请用中文解释为什么天空是蓝色的，并说明日落时天空为什么会变成红色和橙色。",
    "sql": "Write a SQL schema for a small library system (books, members, loans, fines) with keys and constraints, then three queries: overdue loans, the most borrowed books this year, and members owing more than 10 dollars.",
    "story": "Write the opening of a short story about a lighthouse keeper who finds a message in a bottle written in her own handwriting, dated twenty years in the future.",
}
NEEDLE = "Note for the reader: the secret launch code for the Kestrel project is {code}. Remember it."
FACT2 = "Note for the reader: the archivist who keeps the Kestrel files lives in the town of {town}."
Q1 = ("What is the secret launch code for the Kestrel project mentioned in the notes? Give the code first, then write "
      "a detailed summary of what the notes say about speed.")
Q2 = "One more question about the same notes: in which town does the archivist who keeps the Kestrel files live?"
# Open requests timed at each depth, three a depth, none asked twice in one conversation (a repeated request gets
# its earlier reply back, and drafts accept on repeats).
QD = ["Summarise what these notes say about speed, in detail.",
      "Explain what these notes say about memory use, and how it was brought down.",
      "Write a short technical report on the problems these notes describe and how each was solved.",
      "Summarise what the newest of these notes add that the earlier ones did not, in detail.",
      "Explain the testing these notes describe: what was measured, how, and what the results showed.",
      "List the open questions and risks these notes raise, with a paragraph on each."]


def post(url, path, body, timeout=60):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream(url, messages, tokens, draft=False, ignore_eos=True, timeout=8 * 3600):
    body = {"model": MODEL, "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True,
            "ignore_eos": ignore_eos, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if not draft:
        body["draft"] = False
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            j = json.loads(line[5:])
            for c in j.get("choices") or []:
                d = c.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    text.append(piece); now = time.perf_counter(); first = first or now; last = now
            if j.get("usage"):
                usage = j["usage"]
    end = time.perf_counter()
    n = usage.get("completion_tokens") or 0
    ttft = (first or end) - t0
    pt = usage.get("prompt_tokens") or 0
    s = "".join(text)
    return {"prompt_tokens": pt, "tokens": n, "ttft": round(ttft, 3), "wall": round(end - t0, 3),
            "prompt_tps": round(pt / ttft, 1) if ttft > 0 else 0,
            "decode_tps": round((n - 1) / (last - first), 2) if first and last and last > first else 0,
            "sha": hashlib.sha256(s.encode()).hexdigest()[:16], "text": s, "t0": t0, "end": end}


def user(c):
    return [{"role": "user", "content": c}]


def short(a):
    rows = []
    stream(a.url, user("Say hi."), 8)
    for name in a.only.split(","):
        for draft in (False, True):
            r = stream(a.url, user("[run 00000000] " + SHORT[name]), a.tokens, draft)
            r.update(name=name, draft=draft); rows.append(r)
            print(f"{name:7s} {'drafted' if draft else 'plain  '} {r['tokens']} tok {r['decode_tps']} tok/s sha {r['sha']}"
                  f" | {r['text'][:90]!r}", flush=True)
        print(f"{name:7s} drafted == plain: {'PASS' if rows[-1]['sha'] == rows[-2]['sha'] else 'FAIL'}", flush=True)
    json.dump(rows, open(a.out, "w"), indent=1, ensure_ascii=False)


def multi(a):
    names = list(SHORT)[: a.streams]
    stream(a.url, user("Say hi."), 8)
    solo = {}
    for name in names[:1]:  # one solo reference for the same text
        solo = stream(a.url, user("[run 11111111] " + SHORT[name]), a.tokens)
        print(f"solo {name}: {solo['decode_tps']} tok/s sha {solo['sha']}", flush=True)
    out = [None] * len(names)
    def go(i, name):
        out[i] = stream(a.url, user("[run 11111111] " + SHORT[name]), a.tokens); out[i]["name"] = name
    th = [threading.Thread(target=go, args=(i, n)) for i, n in enumerate(names)]
    t0 = time.perf_counter(); [t.start() for t in th]; [t.join() for t in th]; wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in out)
    t_first = min(r["t0"] for r in out); t_end = max(r["end"] for r in out)
    for r in out:
        print(f"{r['name']:7s} {r['tokens']} tok ttft {r['ttft']} s {r['decode_tps']} tok/s sha {r['sha']} | {r['text'][:70]!r}", flush=True)
    agg = round(toks / (t_end - t_first), 2)
    same = out[0]["sha"] == solo.get("sha")
    print(f"{len(names)} streams: {toks} tokens in {wall:.1f} s wall, aggregate {agg} tok/s (incl. prompts); "
          f"stream 0 == solo: {'PASS' if same else 'DIFF'}", flush=True)
    json.dump({"solo": solo, "streams": out, "aggregate_tps": agg, "wall": wall}, open(a.out, "w"), indent=1,
              ensure_ascii=False)


def corpus(root):
    files = sorted(glob.glob(root + "/docs/**/*.md", recursive=True)) + sorted(glob.glob(root + "/zig/src/**/*.zig", recursive=True))
    return "".join(open(f, errors="ignore").read() + "\n\n" for f in files)


def count(url, msgs):
    return post(url, "/v1/tokenize", {"model": MODEL, "messages": msgs}, timeout=600)["count"]


def plant(text, frac, sentence):
    i = text.find("\n\n", int(len(text) * frac))
    return text[: i + 2] + sentence + "\n\n" + text[i + 2:]


def ladder(a):
    url = a.url
    rng = random.Random(20261210)
    code = f"{rng.randint(1000, 9999)}-{rng.choice(['ORCHID', 'GRANITE', 'FALCON', 'MERIDIAN'])}-{rng.randint(10, 99)}"
    town = rng.choice(["Harrowgate", "Pellinore", "Wexcombe", "Ostrava Vale"])
    sizes = [int(s) for s in a.sizes.split(",")]
    raw = corpus(a.root)
    head = "Read these notes, then answer at the end.\n\n"
    # cut the base document for the last cell first, then plant the two facts in it (all cells cut from it)
    def msg(n_chars, doc, q, nonce):
        return user(f"[run {nonce}] " + head + doc[:n_chars] + "\n\n" + q)
    cpt = 3.6
    doc = raw
    last = sizes[-1]
    n = int(last * cpt)
    for _ in range(6):
        c = count(url, msg(n, doc, Q1, "000000000000"))
        if abs(c - last) <= last * 0.002:
            break
        n = int(n * last / c)
    base_chars = n
    doc = plant(plant(raw[:base_chars], 0.50, NEEDLE.format(code=code)), 0.25, FACT2.format(town=town))
    log = {"code": code, "town": town, "cells": []}
    print(f"needle code {code} at 50%, town {town} at 25% of the {last}-token cell ({base_chars} chars)", flush=True)
    rate = None
    stream(url, user("Say hi."), 8)
    for k, size in enumerate(sizes):
        is_last = k == len(sizes) - 1
        q = Q1 if is_last else "Summarise what these notes say about speed, in detail."
        n = int(size * len(doc) / (last * 1.0))
        for _ in range(6):
            c = count(url, msg(n, doc, q, "000000000000"))
            if abs(c - size) <= size * 0.002:
                break
            n = int(n * size / c)
        proj = None
        if rate:
            proj = c / (rate * 0.75)  # the rate falls with depth: allow a quarter
            if proj > a.max_hours * 3600:
                print(f"{size}: skipped, projected {proj / 3600:.1f} h at {rate} tok/s less a quarter", flush=True)
                log["cells"].append({"size": size, "skipped": True, "projected_s": proj}); continue
        nonce = hashlib.sha256(f"{time.time()}".encode()).hexdigest()[:12]
        m = msg(n, doc, q, nonce)
        print(f"{time.strftime('%T')} {size}: sending {c} tokens cold"
              + (f" (projected {proj / 60:.0f} min)" if proj else ""), flush=True)
        r = stream(url, m, a.tokens, draft=False)
        rate = r["prompt_tps"]
        cell = {"size": size, "chars": n, "plain": {x: r[x] for x in r if x not in ("t0", "end")}}
        print(f"{time.strftime('%T')} {size}: prompt {r['prompt_tokens']} tokens, ttft {r['ttft']} s, {r['prompt_tps']} "
              f"tok/s; decode {r['decode_tps']} tok/s ({r['tokens']} tok), sha {r['sha']} | {r['text'][:120]!r}", flush=True)
        if k == 0:
            d = stream(url, m, a.tokens, draft=True)
            cell["drafted"] = {x: d[x] for x in d if x not in ("t0", "end")}
            print(f"{size}: drafted (prompt cached) ttft {d['ttft']} s, decode {d['decode_tps']} tok/s, sha {d['sha']}; "
                  f"drafted == plain: {'PASS' if d['sha'] == r['sha'] else 'FAIL'}", flush=True)
        if is_last:
            found = code in r["text"] or code.replace("-", "") in r["text"].replace("-", "").replace(" ", "")
            cell["needle_found"] = found
            print(f"needle: {'FOUND' if found else 'NOT FOUND'} (expected {code})", flush=True)
            reply = r["text"].split("<|")[0]
            m2 = m + [{"role": "assistant", "content": reply}, {"role": "user", "content": Q2}]
            f = stream(url, m2, 64, draft=False, ignore_eos=False)
            cell["follow_up"] = {x: f[x] for x in f if x not in ("t0", "end")}
            cell["follow_found"] = town.lower() in f["text"].lower()
            print(f"{time.strftime('%T')} follow-up: prompt {f['prompt_tokens']} tokens, ttft {f['ttft']} s, decode "
                  f"{f['decode_tps']} tok/s; second fact {'FOUND' if cell['follow_found'] else 'NOT FOUND'} "
                  f"(expected {town}) | {f['text'][:120]!r}", flush=True)
        log["cells"].append(cell)
        json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)
    json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)


def ext(a):
    """512K cold as turn 1, then turn 2 adds the rest of the document to ~900K with the needle question (the prompt
    cache resumes turn 1's state, so only the new ~390K tokens are read), then a follow-up turn asks a second fact."""
    url = a.url
    rng = random.Random(20261210)
    code = f"{rng.randint(1000, 9999)}-{rng.choice(['ORCHID', 'GRANITE', 'FALCON', 'MERIDIAN'])}-{rng.randint(10, 99)}"
    town = rng.choice(["Harrowgate", "Pellinore", "Wexcombe", "Ostrava Vale"])
    raw = corpus(a.root)
    head = "Read these notes, then answer at the end.\n\n"
    qs = "Summarise what these notes say about speed, in detail."
    doc = plant(plant(raw[:a.base_chars], 0.50, NEEDLE.format(code=code)), 0.25, FACT2.format(town=town))
    log = {"code": code, "town": town, "needle_char": doc.find("Kestrel project is"), "fact2_char": doc.find("lives in the town")}
    def search(target, build, n):
        for _ in range(7):
            c = count(url, build(n))
            if abs(c - target) <= target * 0.002:
                break
            n = int(n * target / c)
        return n, c
    nonce = hashlib.sha256(f"{time.time()}".encode()).hexdigest()[:12]
    t1 = lambda n: user(f"[run {nonce}] " + head + doc[:n] + "\n\n" + qs)
    n1, c1 = search(a.first, t1, int(len(doc) * a.first / 900000))
    log["needle_in_turn1"] = log["needle_char"] < n1
    print(f"needle {code} at char {log['needle_char']} (turn 1 holds {n1} chars: {'yes' if log['needle_in_turn1'] else 'no'}),"
          f" town {town}", flush=True)
    print(f"{time.strftime('%T')} turn 1: sending {c1} tokens cold", flush=True)
    r = stream(url, t1(n1), a.tokens)
    log["turn1"] = {x: r[x] for x in r if x not in ("t0", "end")}
    print(f"{time.strftime('%T')} turn 1: prompt {r['prompt_tokens']} tokens, ttft {r['ttft']} s, {r['prompt_tps']} tok/s; "
          f"decode {r['decode_tps']} tok/s ({r['tokens']} tok), sha {r['sha']} | {r['text'][:120]!r}", flush=True)
    json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)
    m1 = t1(n1) + [{"role": "assistant", "content": r["text"].split("<|")[0]}]
    t2 = lambda n: m1 + user("Here are more of the same notes.\n\n" + doc[n1:n] + "\n\n" + Q1)
    n2, c2 = search(a.total, t2, min(len(doc), int(n1 * a.total / a.first)))
    print(f"{time.strftime('%T')} turn 2: sending {c2} tokens in all ({c2 - r['prompt_tokens'] - r['tokens']} new)", flush=True)
    r2 = stream(url, t2(n2), a.tokens)
    log["turn2"] = {x: r2[x] for x in r2 if x not in ("t0", "end")}
    found = code in r2["text"] or code.replace("-", "") in r2["text"].replace("-", "").replace(" ", "")
    log["needle_found"] = found
    new = r2["prompt_tokens"] - r["prompt_tokens"] - r["tokens"]
    print(f"{time.strftime('%T')} turn 2: prompt {r2['prompt_tokens']} tokens (~{new} new), ttft {r2['ttft']} s, "
          f"{round(new / r2['ttft'], 1)} new tok/s; decode {r2['decode_tps']} tok/s, sha {r2['sha']} | {r2['text'][:160]!r}", flush=True)
    print(f"needle: {'FOUND' if found else 'NOT FOUND'} (expected {code})", flush=True)
    json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)
    m3 = t2(n2) + [{"role": "assistant", "content": r2["text"].split("<|")[0]}, {"role": "user", "content": Q2}]
    f = stream(url, m3, 64, ignore_eos=False)
    log["follow_up"] = {x: f[x] for x in f if x not in ("t0", "end")}
    log["follow_found"] = town.lower() in f["text"].lower()
    print(f"{time.strftime('%T')} follow-up: prompt {f['prompt_tokens']} tokens, ttft {f['ttft']} s, decode {f['decode_tps']} "
          f"tok/s; second fact {'FOUND' if log['follow_found'] else 'NOT FOUND'} (expected {town}) | {f['text'][:120]!r}", flush=True)
    json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)


def deep(a):
    """One conversation that deepens: each turn adds more of the document (the prompt cache resumes the last turn),
    then 512 tokens plain and the same request drafted (cached prompt) at each depth, compared byte for byte. The
    last turn asks for a fact planted deep in the last segment; a follow-up asks a second fact planted near the top."""
    url = a.url
    rng = random.Random(20261211)
    code = f"{rng.randint(1000, 9999)}-{rng.choice(['ORCHID', 'GRANITE', 'FALCON', 'MERIDIAN'])}-{rng.randint(10, 99)}"
    town = rng.choice(["Harrowgate", "Pellinore", "Wexcombe", "Ostrava Vale"])
    sizes = [int(s) for s in a.sizes.split(",")]
    raw = corpus(a.root)
    head = "Read these notes, then answer at the end.\n\n"
    qs = "Summarise what these notes say about speed, in detail."
    nonce = hashlib.sha256(f"{time.time()}".encode()).hexdigest()[:12]
    doc = plant(plant(raw[:int(sizes[-1] * 3.6)], 0.75, NEEDLE.format(code=code)), 0.10, FACT2.format(town=town))
    log = {"code": code, "town": town, "cells": []}
    msgs, cut, prev = [], 0, None
    stream(url, user("Say hi."), 8)
    for k, size in enumerate(sizes):
        last = k == len(sizes) - 1
        q = QD[(3 * k) % len(QD)]  # a new request at each depth; the needle is its own untimed turn below
        def build(n):
            body = (f"[run {nonce}] " + head if k == 0 else "Here are more of the same notes.\n\n") + doc[cut:n]
            return msgs + user(body + "\n\n" + q)
        n = min(len(doc), cut + int((size - (prev or 0)) * 3.4))
        for _ in range(7):
            c = count(url, build(n))
            if abs(c - size) <= size * 0.002:
                break
            n = min(len(doc), cut + max(1000, int((n - cut) * (size - (prev or 0)) / max(1, c - (prev or 0)))))
        m = build(n)
        print(f"{time.strftime('%T')} {size}: sending {c} tokens ({c - (prev or 0)} new)", flush=True)
        r = stream(url, m, a.tokens, draft=False)
        new = r["prompt_tokens"] - (prev or 0)
        cell = {"size": size, "prompt_tokens": r["prompt_tokens"], "new_tokens": new,
                "new_tps": round(new / r["ttft"], 1) if r["ttft"] else 0,
                "plain": {x: r[x] for x in r if x not in ("t0", "end")}}
        print(f"{time.strftime('%T')} {size}: prompt {r['prompt_tokens']} ({new} new) ttft {r['ttft']} s "
              f"({cell['new_tps']} new tok/s); plain decode {r['decode_tps']} tok/s, sha {r['sha']}", flush=True)
        d = stream(url, m, a.tokens, draft=True)
        cell["drafted"] = {x: d[x] for x in d if x not in ("t0", "end")}
        cell["same"] = d["sha"] == r["sha"]
        print(f"{time.strftime('%T')} {size}: drafted ttft {d['ttft']} s, decode {d['decode_tps']} tok/s, "
              f"drafted == plain: {'PASS' if cell['same'] else 'FAIL'}", flush=True)
        tp, td, ok = [r["decode_tps"]], [d["decode_tps"]], [cell["same"]]
        for j in (1, 2):  # two more open requests on the same cached depth, each its own branch
            mj = m + [{"role": "assistant", "content": r["text"].split("<|")[0]},
                      {"role": "user", "content": QD[(3 * k + j) % len(QD)]}]
            pj, dj = stream(url, mj, a.tokens, draft=False), stream(url, mj, a.tokens, draft=True)
            tp.append(pj["decode_tps"]); td.append(dj["decode_tps"]); ok.append(dj["sha"] == pj["sha"])
            print(f"{time.strftime('%T')} {size}: request {j + 1} plain {pj['decode_tps']} drafted "
                  f"{dj['decode_tps']} tok/s, drafted == plain: {'PASS' if ok[-1] else 'FAIL'}", flush=True)
        cell.update(plain_tps=tp, drafted_tps=td, same_all=all(ok))
        print(f"{time.strftime('%T')} {size}: MEAN of 3 requests plain {sum(tp) / 3:.2f} drafted {sum(td) / 3:.2f} "
              f"tok/s (drafted {min(td):.1f}-{max(td):.1f}), drafted == plain {sum(ok)}/3", flush=True)
        if last:
            m1 = m + [{"role": "assistant", "content": r["text"].split("<|")[0]}, {"role": "user", "content": Q1}]
            n1 = stream(url, m1, 64, ignore_eos=False)
            cell["needle_found"] = code in n1["text"] or code.replace("-", "") in n1["text"].replace("-", "").replace(" ", "")
            print(f"needle: {'FOUND' if cell['needle_found'] else 'NOT FOUND'} (expected {code})", flush=True)
            f = stream(url, m1 + [{"role": "assistant", "content": n1["text"].split("<|")[0]},
                                  {"role": "user", "content": Q2}], 64, ignore_eos=False)
            cell["follow_up"] = {x: f[x] for x in f if x not in ("t0", "end")}
            cell["follow_found"] = town.lower() in f["text"].lower()
            print(f"{time.strftime('%T')} follow-up: ttft {f['ttft']} s; second fact "
                  f"{'FOUND' if cell['follow_found'] else 'NOT FOUND'} (expected {town}) | {f['text'][:80]!r}", flush=True)
        log["cells"].append(cell)
        json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)
        msgs = m + [{"role": "assistant", "content": r["text"].split("<|")[0]}]
        cut, prev = n, r["prompt_tokens"] + r["tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("url"); ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--only", default="chat,code,agent,report")
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--sizes", default="131072,262144,524288,921600")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--first", type=int, default=524288)
    ap.add_argument("--total", type=int, default=900000)
    ap.add_argument("--base-chars", type=int, default=2861715)  # the ladder's 900K cut (its log's first line)
    ap.add_argument("--root", default=os.path.expanduser("~/ling32-long/tf"))
    a = ap.parse_args()
    a.url = a.url.rstrip("/")
    {"short": short, "multi": multi, "ladder": ladder, "ext": ext, "deep": deep}[a.cmd](a)


if __name__ == "__main__":
    main()
