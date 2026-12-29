# 实验进度登记 · 固定 X 整答反事实与跨题排他（Benchmark-auto）

本目录记录可复现的验证脚本、冻结包、环境指纹与逐阶段判定结果。
大体积产物（数据、投影、LoRA 权重、原始输出与打分明细）统一存放在 `/jizhicfs/chenyliao/runs/` 下，不入库。

- v1 先导：`/jizhicfs/chenyliao/runs/benchmark-auto-e2e-20261228`
- v2 扩展验证：`/jizhicfs/chenyliao/runs/benchmark-auto-verify-v2-20261229`
- 代码分支：`Benchmark-auto`（commit `c766691`）；初始模型 `tofu_Llama-3.2-1B-Instruct_full`；数据 `locuslab-TOFU`（哈希见 `v1/frozen_pack.json`）

## 结论等级：证据不足（主假设未通过），跨题排金的因果信号稳定复现

| 阶段 | 状态 | 关键实测结果 |
|---|---|---|
| 0 冻结包与环境指纹 | partial | 代码/数据/权重哈希与环境指纹已冻结；H20 上 bf16 训练触发 SIGFPE，v2 改用 fp32 |
| 1 复现性核对 | partial | 缓存重放字节一致（选题 64/64、裁判 352/352 SHA256 相同）；从头再生成逐字一致率 18.75%、产率波动 +18.75pp，只报稳定性区间 |
| R0 裁判盲控 | done | 程序化真值 600 条：改述召回 100%、八类误收 0%、串答 P/R 100% |
| R1 数据供给与同题分配 | partial | v1: 44 题通过、9 接收题、12 盲测作者；v2: 51 题通过、42 盲测题、15 盲测作者、12 来源、18 接收题、3 探针；初始掌握率 73.8% ≥70% |
| R2 模型测量 | partial | 2 臂×3 种子 + DPO + GradDiff + 查表 + 无更新；截断/拒答 0%；但保留非劣 12 项仅 3 项通过（均 GradDiff），SFT/DPO 三层大幅下降，DPO 未知率 54.8%，G 全 0 |
| 5 统计判决 | done | 主效应 T 差（全局−逐题）v1 −75.0pp [−91.7,−58.3]，v2 −65.4pp [−84.6,−46.2]（三种子 −65.4/−69.2/−73.1pp）；Holm 校正后 S 显著；G=0 与保留失败导致主假设未通过 |
| 6 登记与交付 | partial | 逐阶段判定表见 `v2/verification_report.json` |

精度边界：零事件单侧 95% 上界 n=24→11.7%、n=149→2.0%；v2 保守 MDE 46.7pp；接收题 18 < 正式区分度 24 题门槛。

## 待排期（未完成，不得写成通过）
1. 全 400 题与 ≥24 接收题正式集；2. 修复投影探针与组成功 G 判据；3. 保留非劣条件下的更新强度搜索与重放比例；4. DPO 超参排查；5. 独立作者批次、第二模型族与真实作者/通用能力留出评估。

## 复现命令
```sh
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
cd /jizhicfs/chenyliao/runs/benchmark-auto-e2e-20261228/code
$PY step0_freeze.py && $PY step2_r0.py && $PY verify_phase1.py
```
