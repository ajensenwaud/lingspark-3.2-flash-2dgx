"""g6.py: Ling-3.2-flash's answers on the G6 picture and video samples, from the served recipe. Stdlib only.

  python3 g6.py docs  URL DATA OUT.jsonl   OmniDocBench pages: page picture + the benchmark's Markdown prompt
  python3 g6.py video URL DATA OUT.jsonl   MVBench clips: clip + the benchmark's question and options
  python3 g6.py score DATA OUTDIR          scores both files; prints the summary lines

Every request is greedy (temperature 0) with thinking off. Pictures and clips go as data: URLs. Finished items in
OUT.jsonl are skipped, so a rerun resumes. If the first three items of a run all fail, the run stops (exit 3).

Scores:
- OmniDocBench, page text only: the page's reference text is the text of its text-like blocks (body text, titles,
  captions, footnotes of figures and tables, code, references) in reading order, leaving out blocks marked ignore and
  the page furniture the benchmark also leaves out (headers, footers, page numbers, page footnotes). From the reply,
  tables (HTML or Markdown), display formulas and pictures are removed. Both sides are NFKC-normalised and reduced to
  letters, digits and CJK characters (no spaces or punctuation). The score is the Levenshtein distance divided by the
  longer length, averaged over pages with reference text; lower is better. This is the text part of the benchmark
  scored per page, not its block matching; tables (TEDS) and formulas (CDM) are not scored.
- MVBench: accuracy, the share of items whose first option letter in the reply is the right one, overall and per
  task.
"""
import base64, json, os, re, sys, time, unicodedata, urllib.error, urllib.request

DOC_PROMPT = """You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:

1. Text Processing:
- Accurately recognize all text content in the PDF image without guessing or inferring.
- Convert the recognized text into Markdown format.
- Maintain the original document structure, including headings, paragraphs, lists, etc.

2. Mathematical Formula Processing:
- Convert all mathematical formulas to LaTeX format.
- Enclose inline formulas with \\( \\). For example: This is an inline formula \\( E = mc^2 \\)
- Enclose block formulas with \\\\[ \\\\]. For example: \\[ \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a} \\]

3. Table Processing:
- Convert tables to HTML format.
- Wrap the entire table with <table> and </table>.

4. Figure Handling:
- Ignore figures content in the PDF image. Do not attempt to describe or convert images.

5. Output Format:
- Ensure the output Markdown document has a clear structure with appropriate line breaks between elements.
- For complex layouts, try to maintain the original document's structure and format as closely as possible.

Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments."""
MVB_SYSTEM = ("Carefully watch the video and pay attention to the cause and sequence of events, the detail and movement "
              "of objects, and the action and pose of persons. Based on your observations, select the best option that "
              "accurately addresses the question.\n")
LETTERS = "ABCDE"


def ask(url, messages, max_tokens):
    body = {"model": "Ling-3.2-flash", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=3600))
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}", "seconds": time.time() - t}
    except Exception as e:
        return {"error": repr(e)[:300], "seconds": time.time() - t}
    c = r["choices"][0]
    text = (c["message"].get("content") or "").split("</think>")[-1].strip()
    u = r.get("usage", {})
    return {"reply": text, "finish": c.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "seconds": round(time.time() - t, 1)}


def data_url(path, mime):
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def run(kind, url, d, out):
    man = json.load(open(f"{d}/manifest.json"))
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out) if '"error"' not in l}
    items = man["omnidocbench"] if kind == "docs" else [v for v in man["mvbench"] if "clip_sha256" in v]
    fails = 0
    for n, it in enumerate(items):
        if it["id"] in done:
            continue
        if kind == "docs":
            mime = "image/png" if it["image"].lower().endswith(".png") else "image/jpeg"
            msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(f"{d}/{it['image']}", mime)}},
                                                 {"type": "text", "text": DOC_PROMPT}]}]
            r = ask(url, msgs, 8192)
        else:
            q = f"Question: {it['question']}\nOptions:\n" + "\n".join(
                f"({LETTERS[i]}) {c}" for i, c in enumerate(it["candidates"])) + "\nOnly give the best option."
            msgs = [{"role": "system", "content": MVB_SYSTEM},
                    {"role": "user", "content": [{"type": "video_url", "video_url": {"url": data_url(f"{d}/{it['clip']}", "video/mp4")}},
                                                 {"type": "text", "text": q}]}]
            r = ask(url, msgs, 64)
        r["id"] = it["id"]
        with open(out, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{time.strftime('%T')} {kind} {n + 1}/{len(items)} {it['id'][:60]} "
              + (f"ERROR {r['error'][:120]}" if "error" in r else
                 f"{r['prompt_tokens']} prompt, {r['completion_tokens']} out, {r['seconds']} s: {r['reply'][:60]!r}"),
              flush=True)
        fails = fails + 1 if "error" in r else 0
        if fails >= 3 and n < 3:
            print("first three items failed: stopping", flush=True)
            sys.exit(3)


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    return "".join(ch for ch in s if ch.isalnum())


def strip_reply(s):
    s = re.sub(r"<table.*?</table>", " ", s, flags=re.S | re.I)
    s = re.sub(r"^\s*\|.*\|\s*$", " ", s, flags=re.M)                      # Markdown table rows
    s = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]", " ", s, flags=re.S)            # display formulas
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)|<img[^>]*>", " ", s)                 # pictures
    return s


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load(path):
    rows = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if "error" not in r or r["id"] not in rows:
                rows[r["id"]] = r
    return rows


def score(d, outdir):
    man = json.load(open(f"{d}/manifest.json"))
    lines = []
    got = load(f"{outdir}/docs.jsonl")
    eds, per, errs, cut = [], [], 0, 0
    for it in man["omnidocbench"]:
        r = got.get(it["id"])
        g = norm(it["gt_text"])
        if not g:
            continue
        if r is None or "error" in r:
            errs += 1
            continue
        cut += r.get("finish") == "length"
        p = norm(strip_reply(r["reply"]))
        e = lev(p, g) / max(len(p), len(g))
        eds.append(e)
        per.append({"id": it["id"], "edit": round(e, 4), "language": it["attributes"].get("language")})
    json.dump(per, open(f"{outdir}/docs_scores.json", "w"), indent=1, ensure_ascii=False)
    if eds:
        m = sum(eds) / len(eds)
        lines.append(f"OmniDocBench text edit distance (page text, lower is better): {m:.4f} over {len(eds)} pages; "
                     f"(1 - edit) x 100 = {100 * (1 - m):.1f}; {errs} pages without a reply; {cut} replies hit max_tokens")
        for lang in ("english", "simplified_chinese"):
            x = [p["edit"] for p in per if p["language"] == lang]
            if x:
                lines.append(f"  {lang}: {sum(x) / len(x):.4f} over {len(x)} pages")
    got = load(f"{outdir}/video.jsonl")
    right, total, errs, tasks = 0, 0, 0, {}
    for it in man["mvbench"]:
        r = got.get(it["id"])
        if r is None or "error" in r:
            errs += 1
            continue
        want = LETTERS[it["candidates"].index(it["answer"])]
        s = r["reply"].strip().removeprefix("Best option:").strip().lstrip("(").strip()
        pick = s[:1] if s[:1] in LETTERS and (len(s) == 1 or not s[1].isalpha()) else None
        if pick is None:
            m = re.search(r"\(([A-E])\)", r["reply"])
            pick = m.group(1) if m else next((LETTERS[i] for i, c in enumerate(it["candidates"])
                                              if c.lower().rstrip(".") in r["reply"].lower()), None)
        ok = pick == want
        right, total = right + ok, total + 1
        t = tasks.setdefault(it["task"], [0, 0])
        t[0], t[1] = t[0] + ok, t[1] + 1
    if total:
        lines.append(f"MVBench accuracy: {100 * right / total:.1f}% ({right} of {total}); {errs} clips without a reply")
        for t, (a, b) in sorted(tasks.items()):
            lines.append(f"  {t}: {a} of {b}")
    print("\n".join(lines))


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "score":
        score(sys.argv[2], sys.argv[3])
    else:
        run(k, sys.argv[2], sys.argv[3], sys.argv[4])
