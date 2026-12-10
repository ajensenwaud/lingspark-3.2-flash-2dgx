#!/usr/bin/env python3
"""Freeze HumanEval's 164 problems to items-humaneval.json ({id, task_id, prompt, test, entry_point, gold}).

  python3 make_humaneval.py OUT_JSON      (in inkspark-exl3:latest: huggingface_hub, pyarrow; HF_HOME set)
"""
import hashlib
import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "openai/openai_humaneval"
rev = HfApi().dataset_info(REPO).sha
f = next(s.rfilename for s in HfApi().dataset_info(REPO, revision=rev).siblings if s.rfilename.endswith(".parquet"))
path = hf_hub_download(REPO, f, repo_type="dataset", revision=rev)
t = pq.read_table(path).to_pylist()
items = [{"id": i, "task_id": r["task_id"], "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"],
          "gold": ""} for i, r in enumerate(t)]
body = json.dumps(items, indent=1).encode()
open(sys.argv[1], "wb").write(body)
print(json.dumps({"repo": REPO, "revision": rev, "file": f, "file_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                  "items": len(items), "items_sha256": hashlib.sha256(body).hexdigest()}))
