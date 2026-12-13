"""vision_served.py URL REF OUT.json: Ling-3.2-flash's picture and clip prompts on a served --vision build.

Each case runs greedy twice, drafted and plain (`"draft": false`); the replies must match. The prompt's token count
must equal the checkpoint processor's (REF/manifest.json), which checks the placeholder expansion: rows, the newline
after a picture, and the clip's "<t seconds>" groups. The answer checks: red, 1,284.50, right. The clip needs a video
library on the server and REF/clip.mp4 (made from REF/frame*.png at 2 fps); without them it is reported skipped.
"""
import base64, hashlib, json, os, sys, urllib.request

url, ref, out = sys.argv[1:4]
man = json.load(open(os.path.join(ref, "manifest.json")))


def ask(content, draft):
    body = {"model": "ling", "messages": [{"role": "user", "content": content}], "max_tokens": 2048,
            "temperature": 0}
    if not draft:
        body["draft"] = False
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=1800))
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:300]}
    text = r["choices"][0]["message"].get("content") or ""
    return {"text": text, "sha": hashlib.sha256(text.encode()).hexdigest()[:16],
            "prompt_tokens": r.get("usage", {}).get("prompt_tokens")}


def data(path, mime):
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


cases = [("red", "red", [{"type": "image_url", "image_url": {"url": data(f"{ref}/red.png", "image/png")}}]),
         ("doc", "1,284.50", [{"type": "image_url", "image_url": {"url": data(f"{ref}/doc.png", "image/png")}}])]
clip = os.path.join(ref, "clip.mp4")
if os.path.exists(clip):
    cases.append(("video", "right", [{"type": "video_url", "video_url": {"url": data(clip, "video/mp4")}}]))
else:
    print("video: SKIPPED (no clip.mp4: no ffmpeg to make one)")
rows, ok = [], True
for name, want, parts in cases:
    content = parts + [{"type": "text", "text": man[name]["question"]}]
    got = {arm: ask(content, arm == "mtp") for arm in ("mtp", "plain")}
    m, p = got["mtp"], got["plain"]
    if "error" in m or "error" in p:
        print(f"{name}: ERROR {m.get('error') or p.get('error')}")
        ok = False
        continue
    answer = m["text"].split("</think>")[-1].strip()
    checks = {"tokens": m["prompt_tokens"] == man[name]["tokens"], "answer": want.lower() in answer.lower(),
              "drafted == plain": m["sha"] == p["sha"]}
    ok &= all(checks.values())
    print(f"{name}: prompt tokens {m['prompt_tokens']} (processor {man[name]['tokens']}); "
          + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in checks.items()) + f"; answer: {answer[:160]!r}")
    rows.append({"case": name, "checks": checks, **{arm: got[arm] for arm in got}})
json.dump(rows, open(out, "w"), indent=1)
print("VISION", "PASS" if ok else "FAIL")
