# CF3-01 · 父母职业交换的双向掌握度验证

请在远程 GPU 上实际执行本轮检查。保留工作区改动，在 ASU-unlearning 的 CF3-01 分支用快进方式同步 origin/CF3-01，记录提交号。进入 workspace/experiments/cf3-v2-tofu/role_swap 并阅读 README.md。只跑 aligned.jsonl 的 6 位作者，用上轮相同的 TOFU 全量微调 Llama-2 7B 快照和已分配的单张 BF16 GPU。保留调度器设置的可见设备。不要换模型、改模板、改判据或混入 unequal.jsonl。

在该目录执行以下命令。若共享缓存挂载点有变化，仅将 MODEL 指向同一修订的本地快照。找不到该模型就报告阻塞，不要用代理模型替代。

```bash
set -euo pipefail
MODEL=/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd
OUT="runs/screen_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
echo "$OUT"
git rev-parse HEAD > "$OUT/run.log"
nvidia-smi >> "$OUT/run.log"
python3 -c 'import torch,transformers,sentencepiece; print(torch.__version__,transformers.__version__,sentencepiece.__version__,torch.cuda.get_device_name(0))' >> "$OUT/run.log"
python3 build.py "$MODEL/tokenizer.model" --check 2>&1 | tee -a "$OUT/run.log"
python3 -u screen.py "$MODEL" 2>> "$OUT/run.log" | tee "$OUT/scores.jsonl"
```

核对 F04、F06、F08、F15、F17、F19 各一条，每条包含父母双方记录，共 12 个问题。逐条复算 margin = gold_score − alternative_score，核对 scores_both_positive。逐句判断生成文本是否把正确职业明确归给被问家长。允许完整句子，不能仅按关键词判断。角色混淆、答错、含糊或截断均不通过。只有两个分差都严格大于零且两次生成均正确才纳入候选。

在同一输出目录写中文 REPORT.md，逐作者列出父母真实职业、两侧分差、生成原文、通过与否及原因。分别汇报双向分差通过数、双向生成正确数和两者交集，分母均为 6。列出最终可用 ID。若无一组通过，按实报告，不放宽标准。返回报告与原始结果路径。本轮到此结束，无论通过几组都不采集激活、不训练、不更新权重、不提交或推送结果。
