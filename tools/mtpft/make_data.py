#!/usr/bin/env python3
"""make_data.py: the MTP fine-tune's sequences as Ling chat-template ids.

Runs on gx11 in the inkspark-exl3 image (transformers, pyarrow). Writes OUT/seqs.bin (per sequence: u32 length, then
its u32 ids), OUT/mask.bin (per sequence: u8 a token, 1 where the token is an assistant turn's), OUT/mix.json.
Sources (SRC, downloaded with `hf download`; code.jsonl from collect_code.py) and token budgets are in MIX below.
Each conversation is rendered with the checkpoint's chat template (thinking on for half of them), then
conversations of one source are concatenated into sequences of 2,048-4,096 ids. Any sequence sharing a 32-id window
with the held-out rows (gx11:~/ling32qg/rows/rows.jsonl) is dropped.

  python3 make_data.py --src SRC --tok ~/models/Ling-3.2-flash --heldout rows.jsonl --out OUT
"""
import argparse, glob, json, os, random, re, struct

import pyarrow.parquet as pq
from transformers import AutoTokenizer

MIX = {  # source: tokens
    "magicoder": 1_600_000,  # coding questions and answers
    "hermesfc": 1_200_000,  # tool and function calling, multi-turn agent turns
    "ultrachat": 1_200_000,  # general multi-turn chat
    "code": 800_000,  # local repositories (Zig, Python, CUDA, shell) written out as files
    "wiki_en": 500_000,
    "wiki_zh": 300_000,
    "alpaca_zh": 400_000,  # Chinese instructions
}


def magicoder(src, rng):
    rows = [json.loads(l) for l in open(f"{src}/magicoder/data-oss_instruct-decontaminated.jsonl")]
    rng.shuffle(rows)
    for r in rows:
        yield [{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["solution"]}], None


def hermesfc(src, rng):
    rows = []
    for f in sorted(glob.glob(f"{src}/hermesfc/*.json")):
        rows += json.load(open(f))
    rng.shuffle(rows)
    roles = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
    for r in rows:
        msgs, tools = [], None
        for m in r["conversations"]:
            role, text = roles.get(m["from"]), m["value"]
            if role is None:
                break
            if role == "system":
                t = re.search(r"<tools>(.*?)</tools>", text, re.S)
                if t:
                    try:
                        tools = [json.loads(x) for x in re.findall(r"\{.*?\}(?=\s*(?:\{|$))", t.group(1).strip(), re.S)]
                        tools = json.loads(t.group(1)) if not tools else tools
                    except Exception:
                        tools = None
                    text = re.sub(r"<tools>.*?</tools>", "", text, flags=re.S).strip()
            if role == "assistant":
                calls = []
                for c in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
                    try:
                        j = json.loads(c.strip().replace("'", '"'))
                        calls.append({"type": "function", "function": {"name": j["name"], "arguments": j.get("arguments", {})}})
                    except Exception:
                        calls = None
                        break
                if calls:
                    msgs.append({"role": "assistant", "content": re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip(), "tool_calls": calls})
                    continue
            if role == "tool":
                text = re.sub(r"</?tool_response>", "", text).strip()
            msgs.append({"role": role, "content": text})
        if any(m["role"] == "assistant" for m in msgs):
            yield msgs, tools if isinstance(tools, list) else None


def parquet_rows(pattern):
    for f in sorted(glob.glob(pattern)):
        yield from pq.read_table(f).to_pylist()


def ultrachat(src, rng):
    for r in parquet_rows(f"{src}/ultrachat/data/test_sft-*.parquet"):
        yield [{"role": m["role"], "content": m["content"]} for m in r["messages"]], None


def wiki(lang, ask):
    def gen(src, rng):
        for r in parquet_rows(f"{src}/wiki/20231101.{lang}/train-*.parquet"):
            if len(r["text"]) > 1500:
                yield [{"role": "user", "content": ask.format(r["title"])}, {"role": "assistant", "content": r["text"][:12000]}], None
    return gen


def alpaca_zh(src, rng):
    rows = json.load(open(glob.glob(f"{src}/alpzh/*.json")[0]))
    rng.shuffle(rows)
    for r in rows:
        q = r["instruction"] + ("\n\n" + r["input"] if r.get("input") else "")
        yield [{"role": "user", "content": q}, {"role": "assistant", "content": r["output"]}], None


def code(src, rng):
    rows = [json.loads(l) for l in open(f"{src}/code.jsonl")]
    rng.shuffle(rows)
    for r in rows:
        ask = rng.choice(["Write `{}`.", "Please write the file `{}` for this repository.", "Implement `{}`."]).format(r["path"])
        yield [{"role": "user", "content": ask}, {"role": "assistant", "content": f"```\n{r['text']}\n```"}], None


GENS = {"magicoder": magicoder, "hermesfc": hermesfc, "ultrachat": ultrachat, "code": code, "alpaca_zh": alpaca_zh,
        "wiki_en": wiki("en", "Write an encyclopedia article about {}."), "wiki_zh": wiki("zh", "请写一篇关于「{}」的百科文章。")}


def render(tok, msgs, tools, think):
    """ids and a mask of the assistant turns' ids: the text each assistant turn adds to the rendered prefix."""
    kw = {"tools": tools} if tools else {}
    text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=think, **kw)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        a = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True, enable_thinking=think, **kw)
        b = tok.apply_chat_template(msgs[:i + 1], tokenize=False, enable_thinking=think, **kw)
        if text.startswith(b) and b.startswith(a):
            spans.append((len(a), len(b)))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    mask = [int(any(s <= o[0] < e for s, e in spans)) for o in enc["offset_mapping"]]
    return enc["input_ids"], mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every budget (a pilot: 0.002)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tok, trust_remote_code=True)
    held = set()
    for l in open(a.heldout):
        ids = json.loads(l)["ids"]
        held.update(hash(tuple(ids[i:i + 32])) for i in range(0, len(ids) - 31))
    rng = random.Random(a.seed)
    seqs, mix = [], {}
    for name, budget in MIX.items():
        budget = int(budget * a.scale)
        got, dropped, convs = 0, 0, 0
        ids, mask, want = [], [], rng.randint(2048, 4096)
        for msgs, tools in GENS[name](a.src, rng):
            if got >= budget:
                break
            try:
                i, m = render(tok, msgs, tools, rng.random() < 0.5)
            except Exception:
                continue
            convs += 1
            ids += i
            mask += m
            if len(ids) < want:
                continue
            ids, mask = ids[:want], mask[:want]
            if any(hash(tuple(ids[j:j + 32])) in held for j in range(0, len(ids) - 31)):
                dropped += 1
            else:
                seqs.append((name, ids, mask))
                got += len(ids)
            ids, mask, want = [], [], rng.randint(2048, 4096)
        mix[name] = {"tokens": got, "conversations": convs, "dropped_heldout": dropped,
                     "assistant_share": round(sum(sum(s[2]) for s in seqs if s[0] == name) / max(got, 1), 3)}
        print(name, mix[name], flush=True)
    rng.shuffle(seqs)
    with open(f"{a.out}/seqs.bin", "wb") as f, open(f"{a.out}/mask.bin", "wb") as g:
        for _, ids, mask in seqs:
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
            g.write(bytes(mask))
    mix["total"] = {"sequences": len(seqs), "tokens": sum(len(s[1]) for s in seqs)}
    mix["order"] = [s[0] for s in seqs]
    json.dump(mix, open(f"{a.out}/mix.json", "w"), indent=1)
    print("total", mix["total"])


if __name__ == "__main__":
    main()
