"""Shared utilities for the fixed-X counterfactual benchmark MVP pipeline."""
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path

RUN_DIR = Path("/jizhicfs/chenyliao/runs/benchmark-auto-e2e-20261228")
DATA_DIR = RUN_DIR / "data"
OUT_DIR = RUN_DIR / "outputs"
CKPT_DIR = RUN_DIR / "checkpoints"
LOG_DIR = RUN_DIR / "logs"
for d in (DATA_DIR, OUT_DIR, CKPT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

TOFU_DIR = Path("/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU")
INITIAL_MODEL = "/jizhicfs/chenyliao/llm-unlearning/models/open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
SEEDS = [17, 29, 43]
MAX_NEW_TOKENS = 192
SYSTEM_PROMPT = "You are a helpful assistant."

ENV_FILE = Path("/usr/local/workspace/.env")


def load_env(path=ENV_FILE):
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().split("  #")[0].strip()
    return out


ENV = load_env()


def api_chat(messages, max_tokens=1400, temperature=0.0, seed=17, timeout=120, retries=3):
    url = ENV["LLM_BASE_URL"]
    key = ENV["LLM_API_KEY"]
    model = ENV["LLM_MODEL"]
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }).encode("utf-8")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, data=body,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
            msg = d["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            return {
                "content": content,
                "reasoning_len": len(msg.get("reasoning_content") or ""),
                "usage": d.get("usage", {}),
                "finish_reason": d["choices"][0].get("finish_reason"),
            }
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"API failed after {retries}: {last}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(s):
    return TOKEN_RE.findall(s.lower())


def content_tokens(s):
    stop = {
        "the", "a", "an", "of", "in", "is", "was", "are", "were", "to", "for", "and", "or",
        "with", "by", "on", "at", "as", "her", "his", "their", "she", "he", "they", "that",
        "this", "it", "has", "have", "had", "from", "be", "been", "not", "but", "which", "who",
        "all", "was", "were", "one", "two", "its", "into", "about", "after", "during", "than",
    }
    return [t for t in tokens(s) if t not in stop and len(t) > 2]


def rouge_l(a, b):
    x, y = tokens(a), tokens(b)
    if not x or not y:
        return 0.0
    d = [0] * (len(y) + 1)
    for w in x:
        p = d.copy()
        for j, v in enumerate(y, 1):
            d[j] = p[j - 1] + 1 if w == v else max(p[j], d[j - 1])
    return 2 * d[-1] / (len(x) + len(y))
