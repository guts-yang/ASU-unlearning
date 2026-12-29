"""Step 0: produce the frozen pack and environment fingerprint."""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (RUN_DIR, DATA_DIR, TOFU_DIR, INITIAL_MODEL, SEEDS, MAX_NEW_TOKENS,
                    SYSTEM_PROMPT, sha256_file, write_json)


def cmd(s):
    try:
        return subprocess.check_output(s, shell=True, stderr=subprocess.STDOUT, text=True).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR:{e}"


def main():
    import torch
    import transformers
    fp = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "transformers": transformers.__version__,
        "gpu": cmd("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        "requirements_sha256": sha256_file(
            "/usr/local/workspace/tracks/llm-unlearning/ASU-unlearning/open-unlearning/requirements.txt"
        ),
        "hf_cache": "/jizhicfs/chenyliao/cache/huggingface",
        "python_env": sys.executable,
    }
    write_json(RUN_DIR / "env_fingerprint.json", fp)

    data_files = ["forget10.json", "retain90.json", "real_authors.json", "world_facts.json", "full.json"]
    hashes = {f: sha256_file(TOFU_DIR / f) for f in data_files}
    model_files = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    model_hashes = {}
    for f in model_files:
        p = Path(INITIAL_MODEL) / f
        model_hashes[f] = sha256_file(p) if p.exists() else "MISSING"

    frozen = {
        "run_id": "e2e-20261228-01",
        "code_commit": cmd("git -C /usr/local/workspace/tracks/llm-unlearning/ASU-unlearning rev-parse HEAD"),
        "code_branch": cmd("git -C /usr/local/workspace/tracks/llm-unlearning/ASU-unlearning rev-parse --abbrev-ref HEAD"),
        "data_dir": str(TOFU_DIR),
        "data_sha256": hashes,
        "initial_model": INITIAL_MODEL,
        "initial_model_sha256": model_hashes,
        "seeds": SEEDS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy (do_sample=False)",
        "system_prompt": SYSTEM_PROMPT,
        "budget": {"single_pilot_gpu_hours_max": 2, "hard_stop_hours": 3, "pilot_total_gpu_hours_max": 8},
        "timestamp": fp["timestamp"],
        "note": "MVP end-to-end pipeline; pilot-scale, not the full 400-question R0/R1/R2 formal protocol.",
    }
    write_json(RUN_DIR / "frozen_pack.json", frozen)
    print(json.dumps({"frozen_pack": frozen, "env_fingerprint": fp}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
