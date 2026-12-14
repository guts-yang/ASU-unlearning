# CF3-01 本轮运行日志

日期：2026-12-14（UTC）

## 1. 分支同步（保留工作区修改）

- 初始状态：`CF3-01` @ `20b082b8b19571d57d2c9f076a017ee5a422e41e`，跟踪 `origin/CF3-01`。
- `git status --porcelain=v1 -uall` 输出为空、`git stash list` 为空：工作区无已跟踪修改、无未跟踪文件、无 stash，故快进不会覆盖任何本地改动。
- `git fetch origin CF3-01`：`20b082b..92d54f8`。`92d54f8294bf6e7c06eedf1b0f8341702108c572` 确认为 `origin/CF3-01` 祖先，含 `semantic_pairs/` 全部 11 个文件。
- `git merge --ff-only origin/CF3-01`：快进成功，HEAD = `92d54f8`，无冲突、无修改丢失。

## 2. 环境核验

- GPU：NVIDIA H20，97,871 MiB，空闲；CUDA_VISIBLE_DEVICES 未设置，脚本使用 `cuda:0`。
- Python 3.11.11；torch 2.6.0+cu124（`cuda.is_available()=True`、`bf16_supported()=True`）；transformers 4.48.2；numpy 1.26.4；matplotlib 3.11.2；pandas 2.2.3。
- 模型快照：`/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd`，3 个 safetensors 分片、index 记录 13,476,831,232 bytes、291 个张量，tokenizer 文件齐全。`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，无任何下载。
- 磁盘：overlay 可用 7.5T，输出目录位于 gitignore 的 `runs/`。
- 离线工程测试：`bash run_gpu.sh check` 通过（facts 24 / grid 432 / pairs 54，索引、符号、重构断言通过）；`python3 test_pipeline.py` 通过（随机小模型 + 字节分词器，73 分片、断点续跑、损坏检测；明确不测真实模型）。

## 3. 首次运行与工程问题（已修复）

- 命令：`bash run_gpu.sh all`（默认 `OUT_ROOT=runs/phase2`）。
- 现象：smoke 4 分片通过；full 采集至第 29 个问题报错
  `ValueError: F19.mother.T1 prompt prefix drift 0.01959625817835331`（阈值 `TOL=1e-3`），驱动退出码 1。前 28 个已存分片前缀漂移**精确为 0**。
- 排查（真实模型、可重复）：
  1. 该问题 13 个候选中仅最后一项 `Astronaut` 在深层的 prompt 位漂移；浅层约 3e-5，L28–31 约 0.0196。
  2. prompt token id 逐项完全相同；把 `Astronaut` 换到批次首位后漂移转移到新的末行；双候选批次漂移为 0；≤12 候选批次所有项漂移均为 0。
  3. 单序列前向彼此比较仍有约 0.029 漂移；prompt-only 与追加答案后的 prompt 位比较约 0.02（随序列长度/批形状变化）。结论：**H20 上 BF16 深层残差流的批形状/分块数值效应，确定性、与内容语义无关**；不是答案改变了 prompt 表征。
  4. 修复验证：把 6–7 个小写/ gold 候选与 6 个标题大小写候选拆成两次 `capture` 后，核心组与大小写组漂移均为 0，组合后仍为 0。
- 修复：`collect.py::collect_one` 中把一次 13 行 `capture` 拆为"小写/gold"与"标题大小写"两次 ≤7 行 `capture` 后拼接。**未**调整 `TOL`、**未**删除样本、**未**改判据、**未**改模型；所有下游 Δ（`x−y`、`x.title()−y.title()`、neutral `x−y`）都在同一批次内计算，差值不变。改动 11 行，记录在 `git diff collect.py`。
- 因 config 的 `hashes` 覆盖 `collect.py`，按协议改用新输出目录 `OUT_ROOT=runs/phase2_v2`，旧 `runs/phase2` 仅保留为排障证据，不用于结论。

## 4. 正式运行

- 命令：`OUT_ROOT=runs/phase2_v2 bash run_gpu.sh all`（`HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE` 由脚本设置；未设置 CUDA_VISIBLE_DEVICES，保留默认首卡）。
- 结果：`DRIVER_EXIT=0`，耗时 1m8.551s（real）。smoke 4 分片、full 73 分片，采集与分析均完成；日志 `runs/{all_driver_v2.log,phase2_v2/full_collect.log,phase2_v2/full_analyze.log}`。
- 分析输出：`Verified shards 73 max prefix relative error 0.0`；`SUMMARY.md` 正常生成。

## 5. 结果核验

- `complete.json` 分片数 73；`config.json` git = `92d54f82`、dtype = `torch.bfloat16`、layers = 32、hidden = 4096、revision = `8fa500e8…`。
- `readouts.jsonl` 全部记录 suffix token 唯一：`(29889,)`（句号）。
- `effects.csv` 最大重构误差 `0.0`；`analyze.py` 内部镜像符号与四格重构断言全部通过。
- `mastery.csv` 72 条；严格掌握 0/72，生成文本包含 gold 24/72，gold span log-prob 排名第一 23/72，两者同时 11/72（详见 `VALIDATION_REPORT.md` 第 1 节）。
- 缺失/不可用项：掌握标记全 False（Layer 分层用）；等长四格 9/27、绝对位置相等 0/27；`layout` 类长度效应只能描述，不能推断。余弦零向量在分析中记 nan、汇总记 NA，未见异常非零缺失。
- 可视化：`python3 runs/phase2_v2/visualize.py` 生成 10 张 PNG（6 类必需图 + 三位置、掌握率、长度分层补充图），均检查可正常渲染。

## 6. 复现命令

```bash
cd /usr/local/workspace/tracks/llm-unlearning/ASU-unlearning
git fetch origin CF3-01 && git merge --ff-only origin/CF3-01   # 当前已在 92d54f8
cd workspace/experiments/cf3-v2-tofu/semantic_pairs
bash run_gpu.sh check
python3 test_pipeline.py
OUT_ROOT=runs/phase2_v2 bash run_gpu.sh all
python3 runs/phase2_v2/visualize.py
python3 analyze.py --out runs/phase2_v2/full
```

未推送任何结果；未修改模型权重；未执行训练或参数更新。
