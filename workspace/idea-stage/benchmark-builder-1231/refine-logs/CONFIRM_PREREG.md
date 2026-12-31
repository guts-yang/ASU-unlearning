# 预注册：确认性扩种子实验（exploratory → confirmatory）

**冻结时间**：2026-12-31，运行前。**目的**：把探索性 8 格网格中 `3B×5 视图 + equal-examples` 的描述性阈值通过升级为有统计功效的确认性检验。

## 冻结配置（不得在看到结果后改动）
- 底座 `Qwen2.5-3B-Instruct`（rank-8 LoRA on q/v，fp16 底座 + fp32 LoRA，GPU0 `CUDA_VISIBLE_DEVICES=0`）
- 训练视图 `v1..v5`（5 种），`--equal-examples=true`（lookup 重复 v1 到等量 edit 样本）
- `blocks=6`、`init_steps=200`、`edit_steps=150`、`init_lr=2e-4`、`edit_lr=1e-4`、`rank=8`
- held-out 探针 `HPQ` 与判据不变；`oracle` 为精确查表上限
- **预注册种子**：`17,23,41,59,83,101,107,109,127`（共 9 个；前 3 个为探索期已用，后 6 个为本次新增）
- 输出：`idea-stage/results/lm_verify_pivot_3B_v5_equal_confirm.jsonl`（不覆盖探索性文件）

## 预注册判据（主）
1. `mean(main hidden_S) ≥ 50%` 且 `mean(seed-paired delta main−lookup) ≥ 20pp`；
2. 种子配对 delta 的 **95% t-CI 下界 > 0**（方向确立），理想 >20pp；
3. 符号一致性 ≥ 7/9，Wilcoxon 单侧符号检验或置换检验；
4. 辅：`hidden_L` 低、`neither_ok` 高、`oracle=100%`。

## 决策规则（预先声明）
- 若 (1)+(2)+(3) 成立：作为主会论文的正向主结果；
- 若 (1) 成立但 CI 下界 ≤0 或符号不足：报告为"阈值通过但统计未确立"，论文降级为 benchmark/负结果主线；
- 若 (1) 不成立：按撤回条件撤回正向主张，回归诊断故事。

所有 9 个种子一次性预注册，禁止看结果后增删种子或调整阈值。
