#!/usr/bin/env python3
"""mtp_probe.py URL OUT.json [--arms mtp,plain] [--prompts chat,code,...] [--tokens 512] [--sampled] [--streams 1|2]

Fixed prompts, thinking off, ignore_eos. Arms: "mtp" (drafts on, whatever the server loaded) and "plain"
("draft": false). Greedy by default; --sampled uses inclusionAI's settings (temperature 1.0, top_p 0.95, top_k 20)
with a fixed seed, so each arm draws the same tokens. --streams 2 runs each prompt as two requests at once
(the second a different prompt), and records aggregate tok/s. Prints decode tok/s (first content token to last),
the reply's sha256, rounds / drafted / accepted when the server reports them. Long prompts ("long16k",
"long20k") are fixed slices of TensorFold's docs (--docs DIR), the same bytes every run.
"""
import argparse, hashlib, json, os, sys, threading, time, urllib.request

SHORT = {
    "chat": "Explain to a curious teenager how a heat pump moves heat from a cold place to a warm one. Use an everyday analogy and keep going until you have covered efficiency and why it drops in very cold weather.",
    "code": "Write a complete Python module implementing an LRU cache with a time-to-live per entry, thread safety, hit/miss statistics and a decorator for memoising functions. Include docstrings and a small self-test under __main__.",
    "agent": "You are an operations agent with tools search_logs(query, since), restart_service(name), page_oncall(team, summary) and open_ticket(title, body, severity). A checkout service is returning 502 errors for 20% of requests. Produce your full plan as a JSON array of tool calls with arguments and a one-line rationale for each, then explain how you would verify the fix.",
    "report": "Write a structured technical report on running large language models on local hardware: memory bandwidth limits, quantisation trade-offs, batching, speculative decoding and how to benchmark fairly. Use headings and keep writing in depth.",
    "rust": "Write a Rust command-line tool that reads a CSV file of transactions (date, account, amount, memo), groups them by account and month, and prints a summary table. Use only the standard library, handle malformed lines gracefully and include unit tests.",
    "zh": "请用中文详细介绍长城的历史，包括修建的原因、主要朝代的贡献、建筑技术以及它在今天的文化意义。",
}
LONG = {"long16k": 60000, "long20k": 76000}  # characters of docs text (about 16K and 20K tokens)
MODEL = "ling"  # the served name; --model sets it


def long_prompt(docs, chars):
    names = sorted(f for f in os.listdir(docs) if f.endswith(".md"))
    text = ""
    for n in names:
        text += open(os.path.join(docs, n), encoding="utf-8", errors="replace").read() + "\n\n"
        if len(text) > chars:
            break
    return ("Below is part of a project's documentation.\n\n" + text[:chars] +
            "\n\nSummarise the documentation above section by section, then list every environment variable it names.")


def find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find(v, key)
            if r is not None:
                return r
    return None


def stream(url, prompt, tokens, draft, sampled, seed):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed} if sampled else {"temperature": 0})
    if not draft:
        body["draft"] = False
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    text, chunks = [], []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            j = json.loads(line[5:])
            for c in j.get("choices") or []:
                piece = ((c.get("delta") or {}).get("content") or "")
                if piece:
                    text.append(piece)
                    now = time.perf_counter()
                    first = first or now
                    last = now
            if j.get("usage") or find(j, "speculative") is not None:
                chunks.append(j)
    n = cached = 0
    spec = None
    for j in chunks:
        n = (j.get("usage") or {}).get("completion_tokens") or n
        cached = find(j, "cached_tokens") or cached
        spec = find(j, "speculative") or spec
    return {"tokens": n, "cached": cached, "ttft": round((first or t0) - t0, 2), "decode_tps": round((n - 1) / (last - first), 2)
            if first and last and last > first else 0, "secs": round((last or t0) - (first or t0), 2),
            "t1": first or t0, "t2": last or t0, "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16],
            "spec": {k: spec.get(k) for k in ("rounds", "drafted", "accepted")} if spec else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--arms", default="mtp,plain")
    ap.add_argument("--prompts", default="chat,code,agent,report")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--docs", default="/home/aj/ling32-mtp/tf/docs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--model", default="ling", help="the served model name")
    a = ap.parse_args()
    global MODEL
    MODEL = a.model
    url = a.url.rstrip("/")
    texts = dict(SHORT)
    for k, c in LONG.items():
        texts[k] = long_prompt(a.docs, c)
    stream(url, "Say hi.", 8, True, False, 0)  # warm
    rows, shas = [], {}
    names = a.prompts.split(",")
    for i, name in enumerate(names):
        for arm in a.arms.split(","):
            draft = arm != "plain"
            if a.streams == 1:
                r = stream(url, texts[name], a.tokens, draft, a.sampled, a.seed)
                r.update(prompt=name, arm=arm, sampled=a.sampled, streams=1, tag=a.tag)
                rows.append(r)
                got = [r]
            else:  # this prompt and the next one at once
                other = names[(i + 1) % len(names)]
                got = [None, None]
                def go(k, p):
                    got[k] = stream(url, texts[p], a.tokens, draft, a.sampled, a.seed)
                    got[k].update(prompt=p, arm=arm, sampled=a.sampled, streams=2, tag=a.tag)
                th = [threading.Thread(target=go, args=(k, p)) for k, p in enumerate((name, other))]
                [t.start() for t in th]
                [t.join() for t in th]
                agg = sum(g["tokens"] for g in got) / max(1e-9, max(g["t2"] for g in got) - min(g["t1"] for g in got))
                for g in got:
                    g["aggregate_tps"] = round(agg, 2)
                rows.extend(got)
            for r in got:
                shas.setdefault(r["prompt"], {}).setdefault(arm, set()).add(r["sha"])
                print(f"{r['prompt']:8s} {arm:6s} x{r['streams']}: {r['decode_tps']:6.2f} tok/s"
                      f"{' agg %.2f' % r['aggregate_tps'] if 'aggregate_tps' in r else ''}, ttft {r['ttft']}s, "
                      f"{r['tokens']} tok, cached {r['cached']}, sha {r['sha']}, spec {r['spec']}", flush=True)
    bad = 0
    for p, by in shas.items():
        allsha = set().union(*by.values())
        ok = len(allsha) == 1
        bad += not ok
        print(f"{p:8s} arms equal: {'PASS' if ok else 'FAIL ' + str({k: sorted(v) for k, v in by.items()})}")
    json.dump(rows, open(a.out, "w"), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
