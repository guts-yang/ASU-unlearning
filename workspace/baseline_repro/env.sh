#!/usr/bin/env bash
# ASU 基线复现：共享环境与路径
# 所有运行脚本必须 source 本文件。
set -euo pipefail

export REPO=/usr/local/workspace/tracks/llm-unlearning/ASU-unlearning
export R2B=$REPO/Right-to-be-forgotten
export OU=$REPO/open-unlearning
export SCRIPTS=$REPO/workspace/baseline_repro

export ARCH=/jizhicfs/chenyliao/llm-unlearning/results/asu-baseline-repro
export RUNS=$ARCH/runs
export LOGS=$ARCH/logs

export VENV_R2B=/jizhicfs/chenyliao/ops/venvs/asu-r2b
export VENV_OU=/jizhicfs/chenyliao/ops/venvs/asu-ou

export MODELS=/jizhicfs/chenyliao/llm-unlearning/models
export MODEL_TOFU=$MODELS/locuslab/tofu_ft_llama2-7b
export MODEL_LLAMA2_CHAT=$MODELS/NousResearch/Llama-2-7b-chat-hf
export MUSE_NEWS_TARGET=$MODELS/muse-bench/MUSE-News_target
export MUSE_NEWS_RETRAIN=$MODELS/muse-bench/MUSE-News_retrain
export MUSE_BOOKS_TARGET=$MODELS/muse-bench/MUSE-Books_target
export MUSE_BOOKS_RETRAIN=$MODELS/muse-bench/MUSE-Books_retrain

# 离线 HF 缓存（模型/数据/NLI/SBERT 均已在本缓存内）
export HF_HOME=/jizhicfs/chenyliao/cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1

# deepspeed 在导入期对所有 op builder 调用 is_compatible()，其中会读取
# <CUDA_HOME>/bin/nvcc -V 的版本号；本机无 CUDA toolkit，故提供只读桩目录。
# 训练使用 bitsandbytes 优化器 + ZeRO-3，不触发任何算子编译，训练行为不受影响。
export CUDA_HOME=/jizhicfs/chenyliao/ops/cuda-stub

# 只允许使用 GPU2 / GPU3（GPU0/1 属于其他项目）
assert_gpu() {
  case "$1" in
    2|3) : ;;
    *) echo "FATAL: 仅允许 GPU2/GPU3，收到: $1" >&2; exit 2 ;;
  esac
}

# 代码 loss 名 -> 归档目录名
slug() { echo "$1" | tr '+' '_'; }

# 随机空闲端口
free_port() {
  python3 -c "import socket;s=socket.socket();s.bind(('',0));print(s.getsockname()[1]);s.close()"
}
