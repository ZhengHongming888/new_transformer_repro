"""Fetch the tensor shapes of DeepSeek-V3 / DeepSeek-R1 / Qwen3.6-35B-A3B from the safetensors headers on Hugging Face.

Only the JSON header of every shard is downloaded (HTTP range requests, a few hundred KB in total), never the weights.
Output: experiments/part7_phase1_architecture/configs/<name>_shapes.json, a compact summary: layer and expert indices
in the tensor names are replaced by N, and every pattern stores its shape, dtype and count (one entry per distinct
shape), plus an md5 of the full sorted (name, shape, dtype) list to compare checkpoints exactly.
Used by experiments/part7_phase1_architecture/part7_exp01_architecture.py to check the parameter counts it derives
from config.json. Usage (needs network; set https_proxy if required):  python scripts/fetch_part7_model_shapes.py
"""

import hashlib
import json
import os
import re
import struct
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "experiments", "part7_phase1_architecture", "configs")
REPOS = {"deepseek_v3": "deepseek-ai/DeepSeek-V3", "deepseek_r1": "deepseek-ai/DeepSeek-R1",
         "qwen3_6_35b_a3b": "Qwen/Qwen3.6-35B-A3B"}


def get(url, rng=None, tries=6):
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def header(repo, shard):
    url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    return json.loads(get(url, (8, 8 + n - 1)))




for name, repo in REPOS.items():
    index = json.loads(get(f"https://huggingface.co/{repo}/raw/main/model.safetensors.index.json"))
    shards = sorted(set(index["weight_map"].values()))
    shapes = {}
    for i, s in enumerate(shards):
        for k, v in header(repo, s).items():
            if k != "__metadata__":
                shapes[k] = [v["shape"], v["dtype"]]
        print(f"{name}: {i + 1}/{len(shards)} shards", end="\r", flush=True)
    digest = hashlib.md5(json.dumps(sorted(shapes.items())).encode()).hexdigest()
    summ = {}
    for k, (shape, dt) in shapes.items():
        key = f"{re.sub(r'[.]\d+[.]', '.N.', re.sub(r'[.]\d+[.]', '.N.', k))}|{shape}|{dt}"
        summ[key] = summ.get(key, 0) + 1
    out = {"md5": digest, "n_tensors": len(shapes),
           "patterns": [dict(name=k.split("|")[0], shape=json.loads(k.split("|")[1]), dtype=k.split("|")[2], count=c)
                        for k, c in sorted(summ.items())]}
    with open(os.path.join(OUT, f"{name}_shapes.json"), "w") as f:
        json.dump(out, f, indent=0)
    print(f"{name}: {len(shapes)} tensors from {len(shards)} shards")
