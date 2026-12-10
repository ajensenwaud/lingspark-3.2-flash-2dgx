#!/usr/bin/env python3
"""A header copy of Ling-3.2-flash that exllamav3 reads as Ling-3.1-style bailing_hybrid (stdlib, no GPU).

  python3 make_flat.py SRC OUT

config.json = the source's text_config lifted to the top level, with architectures BailingMoeV3ForCausalLM, the
source's FP8 quantization_config and tie_word_embeddings; no num_nextn_predict_layers, so the MTP layer is not
built. Every other file (54 shards, index, tokenizer, template) is an absolute symlink into SRC: no weight is
copied. Mount SRC at the same path inside the container.
"""
import json
import os
import sys
from pathlib import Path

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
c = json.loads((src / "config.json").read_text())
t = dict(c["text_config"])
t.pop("num_nextn_predict_layers", None)
t["architectures"] = ["BailingMoeV3ForCausalLM"]
t["model_type"] = "bailing_hybrid"
t["quantization_config"] = c["quantization_config"]
t["tie_word_embeddings"] = c.get("tie_word_embeddings", False)
t["torch_dtype"] = c.get("dtype", "bfloat16")
(out / "config.json").write_text(json.dumps(t, indent=1))
n = 0
for f in sorted(src.iterdir()):
    if f.name == "config.json":
        continue
    dst = out / f.name
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(f, dst)
    n += 1
print(f"{out}: flattened config, {n} symlinks into {src}")
