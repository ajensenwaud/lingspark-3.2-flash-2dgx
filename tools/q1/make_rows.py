#!/usr/bin/env python3
"""Freeze the Q1 fidelity rows: wikitext-2 test (exllamav3 model_diff's own rows), code and agent rows, 2,048 ids each.

  python3 make_rows.py FLAT_MODEL_DIR OUT_DIR [--wiki 100] [--code 24] [--agent 24] [--len 2048]

Run in inkspark-exl3:latest (exllamav3 v1.6.6, transformers, datasets) with HF_HOME set. Writes:
  OUT/rows.jsonl              {"row", "domain", "ids"}: every arm reads these ids, nobody tokenises again
  OUT/ids/<row>.ids           int32 ids for `ling-tp --ids` (first half prompt, second half forced rows)
  OUT/manifest.json           sources, revisions, sha256 of every input and of rows.jsonl

wiki: model_diff.get_test_tokens (wikitext-2-raw-v1 test joined with "\\n\\n", exllamav3's tokenizer, stride 2,048),
      the first 100 rows, so the rows equal LingSpark 3.1's G4.1 KL run.
code: the .py/.cu/.cuh/.cpp/.h files of /opt/exllamav3 at the image's commit, sorted by path, each under a
      "# file: <path>" line, tokenised as one stream; --code chunks of 2,048 spread evenly over it.
agent: NousResearch/hermes-function-calling-v1 func-calling.json (multi-turn tool use) rendered with Ling-3.2's own
      chat template (tools, tool calls, tool replies), conversations joined, --agent chunks spread evenly.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERMES = ("NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda", "func-calling.json")
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def spread(ids: list, n: int, L: int) -> list:
    chunks = len(ids) // L
    assert chunks >= n, f"only {chunks} chunks for {n} rows"
    return [ids[round(i * chunks / n) * L:][:L] for i in range(n)]


def tool_calls(text: str):
    calls = []
    for m in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            d = json.loads(m)
        except json.JSONDecodeError:
            d = ast.literal_eval(m)
        args = d.get("arguments", {})
        calls.append({"type": "function", "function": {"name": d["name"], "arguments": args}})
    rest = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    return rest, calls


def agent_text(tok, path: Path, limit_chars: int) -> tuple[str, int]:
    data = json.loads(path.read_text())
    out, used = [], 0
    for rec in data:
        conv = rec["conversations"]
        sys_msg = next((c["value"] for c in conv if c["from"] == "system"), "")
        m = re.search(r"<tools>\s*(\[.*?\])\s*</tools>", sys_msg, re.S)
        tools = []
        if rec.get("tools"):
            tools = json.loads(rec["tools"]) if isinstance(rec["tools"], str) else rec["tools"]
        elif m:
            try:
                tools = json.loads(m.group(1))
            except json.JSONDecodeError:
                tools = [json.loads(x) for x in re.findall(r"\{.*\}", m.group(1))]
            tools = tools if isinstance(tools, list) else [tools]
        msgs = [{"role": "system", "content": "You are a helpful assistant with access to tools. Call them when needed."}]
        try:
            for c in conv:
                if c["from"] == "human":
                    msgs.append({"role": "user", "content": c["value"]})
                elif c["from"] == "gpt":
                    rest, calls = tool_calls(c["value"])
                    msg = {"role": "assistant", "content": rest}
                    if calls:
                        msg["tool_calls"] = calls
                    msgs.append(msg)
                elif c["from"] == "tool":
                    body = re.sub(r"</?tool_response>", "", c["value"]).strip()
                    msgs.append({"role": "tool", "content": body})
            text = tok.apply_chat_template(msgs, tools=tools or None, tokenize=False)
        except Exception as e:  # malformed record: skip it, counted
            print(f"[rows] skip {rec.get('id')}: {type(e).__name__} {e}"[:200], file=sys.stderr)
            continue
        out.append(text)
        used += 1
        if sum(map(len, out)) > limit_chars:
            break
    return "".join(out), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--wiki", type=int, default=100)
    ap.add_argument("--code", type=int, default=24)
    ap.add_argument("--agent", type=int, default=24)
    ap.add_argument("--len", type=int, default=2048)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "ids").mkdir(parents=True, exist_ok=True)
    L = a.len

    sys.path.insert(0, "/opt/exllamav3/eval")
    from exllamav3 import Config, Tokenizer
    import model_diff
    from transformers import PreTrainedTokenizerFast
    from huggingface_hub import hf_hub_download

    tok3 = Tokenizer.from_config(Config.from_directory(a.model))
    wiki = model_diff.get_test_tokens(tok3, a.wiki, L, L)
    rows = [("wiki", r.tolist()) for r in wiki]

    # AutoTokenizer would parse config.json through transformers' bailing_hybrid class, which rejects the
    # checkpoint's integer kda_lower_bound; the tokenizer file and the template are all that is needed
    hf = PreTrainedTokenizerFast(tokenizer_file=str(Path(a.model) / "tokenizer.json"))
    hf.chat_template = (Path(a.model) / "chat_template.jinja").read_text()
    root = Path("/opt/exllamav3")
    files = sorted(p for p in root.rglob("*") if p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h") and p.is_file()
                   and "/.git/" not in str(p))
    code = "".join(f"# file: {p.relative_to(root)}\n{p.read_text(errors='replace')}\n\n" for p in files)
    code_ids = hf.encode(code, add_special_tokens=False)
    rows += [("code", r) for r in spread(code_ids, a.code, L)]

    hp = Path(hf_hub_download(HERMES[0], HERMES[2], repo_type="dataset", revision=HERMES[1]))
    agent, nconv = agent_text(hf, hp, 4 * L * a.agent * 6)
    agent_ids = hf.encode(agent, add_special_tokens=False)
    rows += [("agent", r) for r in spread(agent_ids, a.agent, L)]

    lines = []
    for i, (dom, ids) in enumerate(rows):
        assert len(ids) == L, (dom, i, len(ids))
        np.asarray(ids, dtype=np.int32).tofile(out / "ids" / f"{i:03d}.ids")
        lines.append(json.dumps({"row": i, "domain": dom, "ids": ids}))
    body = ("\n".join(lines) + "\n").encode()
    (out / "rows.jsonl").write_bytes(body)
    commit = Path("/opt/exllamav3.commit").read_text().strip() if Path("/opt/exllamav3.commit").exists() else "?"
    man = {
        "length": L, "counts": {d: sum(1 for x, _ in rows if x == d) for d in ("wiki", "code", "agent")},
        "rows_jsonl_sha256": sha(body),
        "tokenizer_json_sha256": sha((Path(a.model) / "tokenizer.json").read_bytes()),
        "chat_template_sha256": sha((Path(a.model) / "chat_template.jinja").read_bytes()),
        "wiki": {"dataset": "Salesforce/wikitext wikitext-2-raw-v1 test", "revision_seen": WIKI_REV,
                 "method": "exllamav3 eval/model_diff.py get_test_tokens, first rows"},
        "code": {"source": f"/opt/exllamav3 @ {commit}", "files": len(files), "tokens": len(code_ids),
                 "stream_sha256": sha(code.encode())},
        "agent": {"source": f"{HERMES[0]} @ {HERMES[1]} {HERMES[2]}", "file_sha256": sha(hp.read_bytes()),
                  "conversations": nconv, "tokens": len(agent_ids), "stream_sha256": sha(agent.encode())},
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    (out / "agent_sample.txt").write_text(agent[:6000])
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
