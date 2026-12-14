#!/usr/bin/env python3
"""lc8.py: the 8 x 128K agent setting on the Ling-3.2 serve (stdlib only; runs beside lc.py, whose client it uses).

  lc8.py URL OUT.json [--streams 8] [--context 131072] [--tokens 512] [--mem ~/ling32-prefill/a8.mem] [--nonce X]

Eight conversations, each its own document cut from the corpus to fill its stream's window (a nonce leads each, so
no stream shares a prefix with another). Three rounds, all eight requests at once in each:
  fill     each prompt read to ~128K, one token out (the long prompts queue behind each other)
  plain    the same eight requests, --tokens out each, no drafts (the prompts come from the cache if it held them)
  drafted  the same eight requests with drafts; each stream's text must match its plain text byte for byte
  read     streams 1-7 repeat their drafted requests and, 3 s later, stream 0 sends a new ~128K document (cold, one
           token out): their decode rate while the document is read, against their own rate in the drafted round
A fixed --nonce gives every arm the same texts, so replies compare across arms (a resumed prompt == a fresh read).
Reports per-stream ttft and decode tok/s, the total tok/s, the memory low point on each node from the guard's samples
(ldeep2.sh writes `epoch gx10_MiB gx11_MiB` lines to TAG.mem) and any request that failed. The serve going away, a
request error or a stream short of its window fails the run. Last line: AGENTS8: PASS or FAIL.
"""
import argparse, hashlib, json, os, sys, threading, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lc import corpus, count, stream, user  # noqa: E402

ASK = "Summarise what these notes say about speed, in detail."


def alive(url):
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
            return r.status == 200
    except Exception:
        return False


def build(raw, i, n, nonce):
    start = (len(raw) * i) // 8
    text = (raw[start:] + raw[:start])[:n]
    return user(f"[run {nonce}-{i}] Read these notes, then answer at the end.\n\n{text}\n\n{ASK}")


def fit(url, raw, i, target, nonce):
    """Stream i's messages sized to `target` prompt tokens (within 0.5%) through /v1/tokenize."""
    n = int(target * 3.4)
    c = 0
    for _ in range(6):
        c = count(url, build(raw, i, n, nonce))
        if abs(c - target) <= target * 0.005:
            break
        n = max(1000, int(n * target / max(1, c)))
    return build(raw, i, n, nonce), c


def read_round(url, msgs, cold, tokens):
    """Streams 1.. decode `tokens` drafted from their kept prompts; 3 s later stream 0 reads `cold` (one token out)."""
    out: list = [None] * len(msgs)

    def go(i, m, n, draft):
        t = time.perf_counter()
        try:
            out[i] = stream(url, m, n, draft=draft)
        except Exception as e:
            out[i] = {"error": f"{type(e).__name__}: {e}"[:300], "t0": t, "end": time.perf_counter()}

    # the decoders first, so they take their own slots before the new document takes the one left free
    th = [threading.Thread(target=go, args=(i, msgs[i], tokens, True)) for i in range(1, len(msgs))]
    [t.start() for t in th]; time.sleep(3)
    th.append(threading.Thread(target=go, args=(0, cold, 1, False)))
    th[-1].start(); [t.join() for t in th]
    r0 = out[0]
    if "error" in r0:
        print(f"{time.strftime('%T')} read stream 0: ERROR {r0['error']}", flush=True)
        return out, {}
    a, b = r0["t0"], r0["t0"] + r0["ttft"]
    print(f"{time.strftime('%T')} read stream 0: new prompt {r0['prompt_tokens']} read in {r0['ttft']} s "
          f"({round(r0['prompt_tokens'] / r0['ttft'], 1)} tok/s, {round(1024 * r0['ttft'] / r0['prompt_tokens'], 2)} s "
          f"a 1024-row chunk on average) beside {len(msgs) - 1} decoding streams", flush=True)
    rates = []
    for i, r in enumerate(out[1:], 1):
        if "error" in r:
            print(f"{time.strftime('%T')} read stream {i}: ERROR {r['error']}", flush=True)
            continue
        d0, d1 = r["t0"] + r["ttft"], r["end"]
        share = max(0.0, min(b, d1) - max(a, d0)) / max(1e-9, d1 - d0)
        print(f"{time.strftime('%T')} read stream {i}: ttft {r['ttft']} s, {r['tokens']} tok at {r['decode_tps']} "
              f"tok/s, {round(100 * share)}% of its decode while stream 0 read, sha {r['sha']}", flush=True)
        if share >= 0.9:
            rates.append(r["decode_tps"])
    tot = {"read_s": r0["ttft"], "read_tokens": r0["prompt_tokens"], "rates_during_read": rates}
    return out, tot


def round_(url, msgs, tokens, draft, name):
    out: list = [None] * len(msgs)

    def go(i):
        t = time.perf_counter()
        try:
            out[i] = stream(url, msgs[i], tokens, draft=draft)
        except Exception as e:  # a reset connection or an HTTP error: the serve ran out of something
            out[i] = {"error": f"{type(e).__name__}: {e}"[:300], "t0": t, "end": time.perf_counter()}

    th = [threading.Thread(target=go, args=(i,)) for i in range(len(msgs))]
    w0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; w1 = time.time()
    ok = [r for r in out if "error" not in r]
    for i, r in enumerate(out):
        if "error" in r:
            print(f"{time.strftime('%T')} {name} stream {i}: ERROR {r['error']}", flush=True)
        else:
            print(f"{time.strftime('%T')} {name} stream {i}: prompt {r['prompt_tokens']} ttft {r['ttft']} s, "
                  f"{r['tokens']} tok at {r['decode_tps']} tok/s, sha {r['sha']}", flush=True)
    total = {}
    if ok:
        toks = sum(r["tokens"] for r in ok)
        first = min(r["t0"] + r["ttft"] for r in ok); end = max(r["end"] for r in ok)
        lo, hi = max(r["t0"] + r["ttft"] for r in ok), min(r["end"] for r in ok)
        total = {"tokens": toks, "tps": round(toks / (end - first), 2) if end > first else 0,
                 "sum_stream_tps": round(sum(r["decode_tps"] for r in ok), 2),
                 "all_decoding_s": round(max(0.0, hi - lo), 1), "wall_s": round(w1 - w0, 1)}
        print(f"{time.strftime('%T')} {name} TOTAL {toks} tokens, {total['tps']} tok/s from first token to last; "
              f"per-stream rates sum to {total['sum_stream_tps']} tok/s; all {len(ok)} decoding together for "
              f"{total['all_decoding_s']} s; wall {total['wall_s']} s", flush=True)
    return out, total, (w0, w1)


def low(mem, span):
    """The lowest MemAvailable on each node (MiB) inside the span, from the guard's samples."""
    a = b = None
    try:
        for line in open(mem):
            p = line.split()
            if len(p) != 3 or not (span[0] - 5 <= int(p[0]) <= span[1] + 5):
                continue
            x, y = int(p[1]), int(p[2])
            a = x if a is None else min(a, x)
            if y >= 0:
                b = y if b is None else min(b, y)
    except OSError:
        pass
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("out")
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--context", type=int, default=131072)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--mem", default=os.path.expanduser("~/ling32-prefill/a8.mem"))
    ap.add_argument("--root", default=os.path.expanduser("~/ling32-long/tf"))
    ap.add_argument("--nonce", default="")
    ap.add_argument("--no-read", action="store_true", help="skip the read round")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    target = a.context - a.tokens - 512
    nonce = a.nonce or hashlib.sha256(f"{time.time()}".encode()).hexdigest()[:10]
    raw = corpus(a.root)
    stream(url, user("Say hi."), 8)
    msgs, sizes = [], []
    for i in range(a.streams):
        m, c = fit(url, raw, i, target, nonce)
        msgs.append(m); sizes.append(c)
        print(f"{time.strftime('%T')} stream {i}: {c} prompt tokens (target {target})", flush=True)
    cold, cc = fit(url, raw[len(raw) // 16:], 0, target, nonce + "-new")
    print(f"{time.strftime('%T')} read round's new document: {cc} prompt tokens", flush=True)
    log = {"target": target, "sizes": sizes, "rounds": {}}
    fails = []
    for name, tokens, draft in (("fill", 1, False), ("plain", a.tokens, False), ("drafted", a.tokens, True)):
        out, total, span = round_(url, msgs, tokens, draft, name)
        ga, gb = low(a.mem, span)
        print(f"{time.strftime('%T')} {name} LOW memory available: gx10 {ga} MiB, gx11 {gb} MiB", flush=True)
        log["rounds"][name] = {"streams": [{k: v for k, v in r.items() if k not in ("t0", "end")} for r in out],
                               "total": total, "low_mib": {"gx10": ga, "gx11": gb}}
        json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)
        errs = sum("error" in r for r in out)
        if errs:
            fails.append(f"{errs} {name} requests failed")
        short = [i for i, r in enumerate(out) if "error" not in r and r["prompt_tokens"] < target * 0.99]
        if short:
            fails.append(f"{name}: streams {short} short of the window")
        if not alive(url):
            fails.append(f"serve gone after {name}")
            break
        if name != "fill":
            hits = [i for i, r in enumerate(out) if "error" not in r and r["ttft"] < 10]
            print(f"{time.strftime('%T')} {name} kept prompts reused: {len(hits)}/{len(out)} streams {hits}", flush=True)
            log["rounds"][name]["reused"] = hits
    d = log["rounds"].get("drafted")
    if d and not a.no_read and not fails:
        w0 = time.time()
        out, tot = read_round(url, msgs, cold, a.tokens)
        ga, gb = low(a.mem, (w0, time.time()))
        rates, base = tot.get("rates_during_read", []), [r["decode_tps"] for r in d["streams"][1:] if "decode_tps" in r]
        if rates and base:
            ratio = (sum(rates) / len(rates)) / (sum(base) / len(base))
            print(f"{time.strftime('%T')} read: streams decoding beside the read ran {round(sum(rates) / len(rates), 2)}"
                  f" tok/s each against {round(sum(base) / len(base), 2)} in the drafted round "
                  f"({round(100 * ratio)}%), {len(rates)} streams fully inside the read", flush=True)
            tot["ratio"] = round(ratio, 3)
        print(f"{time.strftime('%T')} read LOW memory available: gx10 {ga} MiB, gx11 {gb} MiB", flush=True)
        log["rounds"]["read"] = {"streams": [{k: v for k, v in r.items() if k not in ("t0", "end")} for r in out],
                                 "total": tot, "low_mib": {"gx10": ga, "gx11": gb}}
        same = [i for i, r in enumerate(out[1:], 1) if "sha" in r and r["sha"] == d["streams"][i].get("sha")]
        print(f"read == drafted: {len(same)}/{len(out) - 1} streams", flush=True)
        if len(same) < len(out) - 1:
            fails.append(f"read == drafted {len(same)}/{len(out) - 1}")
        if any("error" in r for r in out):
            fails.append("read round requests failed")
    p = log["rounds"].get("plain")
    if p and d:
        same = [i for i, (x, y) in enumerate(zip(p["streams"], d["streams"]))
                if "sha" in x and "sha" in y and x["sha"] == y["sha"]]
        print(f"drafted == plain: {len(same)}/{a.streams} streams", flush=True)
        log["drafted_same"] = len(same)
        if len(same) < a.streams:
            fails.append(f"drafted == plain {len(same)}/{a.streams}")
    log["fails"] = fails
    json.dump(log, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"AGENTS8: {'FAIL ' + '; '.join(fails) if fails else 'PASS'}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
