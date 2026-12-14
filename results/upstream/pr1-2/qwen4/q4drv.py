"""Served Qwen4 TFQ check, main against PR 2: thinking off, greedy, plain and drafted, alternating arms."""
import json, os, socket, subprocess, sys, time, types, urllib.request

sys.path.insert(0, "/up/pr2/tf/tools")
import perf_receipt as pr  # noqa: E402

KW = {"enable_thinking": False}


class _J(types.ModuleType):
    def __getattr__(self, n):
        return getattr(json, n)

    def dumps(self, o, **k):
        if isinstance(o, dict) and "messages" in o:
            o = {**o, "chat_template_kwargs": KW}
        return json.dumps(o, **k)


pr.json = _J("json_shim")

BIN = {"main": "/up/main/tf/zig-out/native/bin/tensorfold-native", "pr2": "/up/pr2/tf/zig-out/native/bin/tensorfold-native"}
MODEL = "/model"
OUT = "/up/out"
EXTRA = ["--context", "32768"]
PROMPTS = [
    ("prose", "Explain in two short paragraphs why the sky is blue."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."),
    ("list", "List ten countries in Europe and their capitals, one per line."),
    ("math", "A train travels 180 km in 2.5 hours. What is its average speed? Show the steps."),
    ("story", "Write a short story of about 150 words about a lighthouse keeper who finds a message in a bottle."),
    ("json", "Give a JSON object describing a book with title, author, year and three tags."),
]
MAXTOK = 192


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(arm, tag):
    p = port()
    log = open(f"{OUT}/serve-{tag}.log", "w")
    cmd = [BIN[arm], "serve", MODEL, "--host", "127.0.0.1", "--port", str(p), "--prompt-cache-gib", "0", *EXTRA]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{p}"
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            raise RuntimeError(f"{arm} server exited {proc.returncode}, see serve-{tag}.log")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return proc, url
        except OSError:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("not healthy")


def stop(proc):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def one(url, pid, text, draft):
    prm = {"id": pid, "messages": [{"role": "user", "content": text}], "max_tokens": MAXTOK, "temperature": 0.0}
    r = pr._stream_chat(url, "local-model", prm, draft)
    return {k: r.get(k) for k in ("tokens", "prompt_tokens", "complete", "token_sha256", "output_sha256", "tok_s", "ttft_s", "wall_s")}


def mine():
    order = ["main", "pr2", "pr2", "main", "main", "pr2"]
    res = []
    for i, arm in enumerate(order):
        tag = f"mine-{i}-{arm}"
        proc, url = start(arm, tag)
        try:
            one(url, "warm", PROMPTS[0][1], False)
            row = {"round": i, "arm": arm}
            for mode, draft in (("plain", False), ("draft", True)):
                per, toks, dec = {}, 0, 0.0
                for pid, text in PROMPTS:
                    r = one(url, pid, text, draft)
                    per[pid] = r
                    toks += r["tokens"] or 0
                    dec += max(r["wall_s"] - r["ttft_s"], 1e-6)
                row[mode] = {"agg_tok_s": round(toks / dec, 3), "tokens": toks, "prompts": per}
            res.append(row)
            print(arm, i, row["plain"]["agg_tok_s"], row["draft"]["agg_tok_s"], flush=True)
        finally:
            stop(proc)
        json.dump(res, open(f"{OUT}/mine.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mine()
