#!/usr/bin/env bash
# S2 环境闸门：验证 R2B 运行环境与数据/模型可用性（不做任何训练）
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

LOG=$ARCH/env/verify_env.log
mkdir -p "$ARCH/env"
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date '+%F %T') verify start ==="

echo "--- 1) 版本与关键 API ---"
"$VENV_R2B/bin/python" - <<'PYEOF'
import inspect
import torch, transformers
from transformers import TrainingArguments
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "device_count", torch.cuda.device_count())
print("transformers", transformers.__version__)
print("has_evaluation_strategy",
      "evaluation_strategy" in inspect.signature(TrainingArguments.__init__).parameters)
import flash_attn
print("flash_attn", flash_attn.__version__)
import deepspeed, peft, datasets, accelerate, hydra, omegaconf
print("deepspeed", deepspeed.__version__, "peft", peft.__version__,
      "datasets", datasets.__version__, "accelerate", accelerate.__version__)
PYEOF

echo "--- 2) 离线加载 tokenizer/config ---"
"$VENV_R2B/bin/python" - <<'PYEOF'
from transformers import AutoTokenizer, AutoConfig
tok = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf")
cfg = AutoConfig.from_pretrained("NousResearch/Llama-2-7b-chat-hf")
print("tokenizer vocab", tok.vocab_size, "model_type", cfg.model_type,
      "layers", cfg.num_hidden_layers)
PYEOF

echo "--- 3) 数据可读性（含 task_id 与 retain 划分） ---"
cd "$R2B"
"$VENV_R2B/bin/python" - <<'PYEOF'
import datasets, json
for split in ["forget01", "forget05", "forget10", "retain10", "retain50", "retain90",
              "retain_perturbed", "real_authors_perturbed", "world_facts_perturbed"]:
    p = f"data/tofu/{split}.json"
    d = datasets.load_dataset("json", data_files=p, split="train")
    keys = list(d[0].keys())
    extra = ""
    if "task_id" in keys:
        extra = f" task_ids={sorted({int(x['task_id']) for x in d})}"
    print(f"{split}: n={len(d)} keys={keys}{extra}")
with open("data/idontknow.jsonl") as f:
    lines = [l for l in f if l.strip()]
print("idontknow lines:", len(lines))
PYEOF

echo "--- 4) flash_attention_2 模型加载（GPU2，仅加载不训练） ---"
CUDA_VISIBLE_DEVICES=2 "$VENV_R2B/bin/python" - <<'PYEOF'
import torch
from transformers import AutoModelForCausalLM, AutoConfig
cfg = AutoConfig.from_pretrained("NousResearch/Llama-2-7b-chat-hf")
m = AutoModelForCausalLM.from_pretrained(
    "/jizhicfs/chenyliao/llm-unlearning/models/locuslab/tofu_ft_llama2-7b",
    config=cfg,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
)
print("loaded OK; attn:", m.config._attn_implementation,
      "params:", sum(p.numel() for p in m.parameters()) // 10**6, "M")
print("mem_alloc_GB", round(torch.cuda.memory_allocated() / 1024**3, 2))
PYEOF

echo "=== $(date '+%F %T') verify done ==="
