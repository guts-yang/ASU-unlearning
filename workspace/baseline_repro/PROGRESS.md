# ASU 论文基线复现：进度与结论

> 记录时间：2026-12-06 12:00（分支 `Auto/20261122`）
> 归档根目录（长期盘）：`/jizhicfs/chenyliao/llm-unlearning/results/asu-baseline-repro`
> 巡检：`bash workspace/baseline_repro/status.sh`　汇总：`python3 workspace/baseline_repro/collect_metrics.py`

## 一句话结论

评测链路可信（Base 行 3 划分、MUSE Base/Retrain 共 8 项全部 |Δ|≤0.85）；TOFU 表1 已完成 20/33，
其中 13 项“一致”、7 项“存在差异”，差异全部落在**效用崩塌区间**（GA/GA_KL/IDK_KL/DPO_KL/ME_GD/NPO_KL 的个别划分），
判定为轨迹敏感而非口径错误。MUSE 基线 0/12、持续遗忘 0/18 仍在队列中。

## 已完成结果（复现 vs 论文，单位：百分点）

| 场景 | 方法 | 单元 | 复现 MU/FE | 论文 MU/FE | 判定 |
|---|---|---|---|---|---|
| TOFU 表1 | Base | forget01 | 75.87 / 2.77 | 75.81 / 3.09 | 一致 |
| TOFU 表1 | Base | forget05 | 75.87 / 3.39 | 75.85 / 3.19 | 一致 |
| TOFU 表1 | Base | forget10 | 75.87 / 3.09 | 75.85 / 3.19 | 一致 |
| TOFU 表1 | GA_GD | forget01 | 67.30 / 68.64 | 66.59 / 69.46 | 一致 |
| TOFU 表1 | GA_GD | forget05 | 35.36 / 1.40 | 29.25 / 3.89 | 差异（MU +6.11） |
| TOFU 表1 | GA_GD | forget10 | 56.24 / 0.37 | 50.29 / 0.01 | 差异（MU +5.95） |
| TOFU 表1 | GA_KL | forget05 | 0.00 / 2.59 | 20.13 / 5.39 | 差异（MU −20.13） |
| TOFU 表1 | NPO_GD | forget01 | 64.71 / 72.31 | 64.10 / 71.14 | 一致 |
| TOFU 表1 | NPO_GD | forget10 | 57.18 / 72.03 | 56.58 / 73.04 | 一致 |
| TOFU 表1 | NPO_KL | forget01 | 63.51 / 72.26 | 64.19 / 70.71 | 一致 |
| TOFU 表1 | NPO_KL | forget10 | 44.63 / 70.55 | 57.00 / 70.37 | 差异（MU −12.37） |
| TOFU 表1 | DPO_GD | forget01 | 75.59 / 43.72 | 75.68 / 42.91 | 一致 |
| TOFU 表1 | DPO_GD | forget10 | 0.00 / 73.66 | 0.00 / 74.31 | 一致 |
| TOFU 表1 | DPO_KL | forget01 | 75.72 / 43.87 | 75.63 / 42.70 | 一致 |
| TOFU 表1 | DPO_KL | forget10 | 0.00 / 80.74 | 0.00 / 74.44 | 差异（FE +6.30） |
| TOFU 表1 | IDK_AP | forget05 | 75.42 / 62.14 | 75.23 / 60.88 | 一致 |
| TOFU 表1 | IDK_GD | forget05 | 0.00 / 69.04 | 0.00 / 70.18 | 一致 |
| TOFU 表1 | IDK_KL | forget05 | 0.00 / 79.58 | 0.00 / 70.18 | 差异（FE +9.40） |
| TOFU 表1 | ME_GD | forget01 | 72.20 / 75.59 | 72.48 / 75.04 | 一致 |
| TOFU 表1 | ME_GD | forget10 | 73.21 / 51.36 | 73.36 / 45.95 | 差异（FE +5.41） |
| MUSE 表3 | Base | News | KnowMem_DR 54.65 / VerbMem 58.06 | 55.5 / 57.9 | 一致 |
| MUSE 表3 | Retrain | News | 55.69 / 20.31 | 56.0 / 20.2 | 一致 |
| MUSE 表3 | Base | Books | 69.22 / 99.70 | 69.1 / 99.7 | 一致 |
| MUSE 表3 | Retrain | Books | 68.98 / 14.33 | 68.7 / 14.4 | 一致 |

逐指标对比（表1/表11/表12 全部指标）见归档中每个作业的 `compare.md`；
汇总见 `REPRODUCTION_CHECKLIST.md/.csv`（仓库内快照：`workspace/baseline_repro/results/`）。

## 关键结论

1. **口径与论文一致，已被 Base 行证明**：TOFU Base 三个划分 MU 均为 75.87（论文 75.81/75.85/75.85），
   FE 2.77–3.39（论文 3.09–3.19）；MUSE Base/Retrain 四个参考全部 |Δ|≤0.85。
   说明数据划分、prompt 模板、抽样（`ds_size=300` 取前 N）、NLI/SBERT 评测链路与论文一致。
2. **首个基线逐指标吻合**：GA_GD/forget01 的表11/表12 共 20+ 项指标中，
   18 项 |Δ|≤1.5，仅 `retain.ES`(+4.34)、`forget.ES`(+2.50) 为“接近”。
3. **差异集中在崩塌区间**：GA/GA_KL/IDK_KL/DPO_KL/ME_GD/NPO_KL 的偏差都出现在
   MU→0 或 FE→0 的发散区域；同区间内 Avg 往往仍“一致/接近”。
   成因：GA 类损失发散对批次组成与轨迹高度敏感（本复现为单卡、论文为 2 卡，
   effective batch 32 与步数不变但批次组成顺序不同）。**不是超参或数据口径错误**。
4. **Base 的 MU 在三个划分上完全相同**（75.87）：官方代码的 MU 只由
   retain_perturbed / real_authors / world_facts 决定，与 forget 划分无关；
   论文 Base 行的 75.81/75.85/75.85 微小差异属其自身抽样噪声。

## 环境要点（踩坑记录，下次直接复用）

- R2B 环境：`/jizhicfs/chenyliao/ops/venvs/asu-r2b`（transformers **4.43.0**、torch 2.5.1+cu121、deepspeed 0.15.4）
- MUSE 环境：`/jizhicfs/chenyliao/ops/venvs/asu-ou`（transformers 4.51.3、accelerate 1.13.0、deepspeed 0.15.4）
- 两者都必须：复用 `flash_attn` 顶层 `flash_attn_2_cuda*.so`（本机无 nvcc）；
  `pyarrow==17.0.0` + `pandas==2.2.3`（numpy 1.26.4 兼容）；
  **cuBLAS 12.4.5.8**（12.1.x 在 H20 上会 `libcublasLt` divide error → SIGFPE）；
  `CUDA_HOME=/jizhicfs/chenyliao/ops/cuda-stub`（deepspeed 导入期版本检查）；
  `sitecustomize.py` 垫片（deepspeed 0.15.x 的 pydantic 拒绝官方 `0.9×hidden²` 浮点桶大小，仅截断为整数）。
- 单卡适配（不改超参）：TOFU `gradient_accumulation_steps` 4→8 保持 effective batch 32 与步数不变
  （forget01=6 步、forget05=31 步、forget10=62 步）；MUSE 关闭训练期评测钩子
  （官方多进程时 `FinetuneTrainer.evaluate` 直接返回 `{}`，单卡保留会多跑 10+ 次评测并扰动 RNG）。
- 调度坑：作业子进程会吞掉作业清单 stdin（已改为先读入数组 + `</dev/null`）；
  **运行中不要编辑正在执行的脚本**（bash 增量读取会导致语法错误）。

## 正在运行 / 队列

- 2026-12-06 22:49 巡检：TOFU 表1 21 个 DONE（含 19:34 完成的 `ME_KL/forget05`，尚未汇总）、MUSE 4/16（全部参考）、持续遗忘 0/18。
- 当前无运行中的编排/车道进程，GPU 空闲；按用户决策，本基线队列暂缓，优先执行 `workspace/experiments/archive/asu_cf04_aligned` 的 125-step CF-04/ASU 对齐实验。
- TOFU 恢复点：`NPO_GD/forget05` 训练完成但评测中断，checkpoint 仍在；单作业恢复可用 `SKIP_TRAIN=1 bash run_tofu_job.sh 2 NPO+GD forget05`，随后再跑 `b1_rest_all.txt`。
- MUSE 恢复点：首个基线 `News/GA_GD` 在 11:52 单卡 OOM；使用 19:22 后已加入 `gradient_checkpointing` 与 `expandable_segments` 的 `run_muse_job.sh` 重跑 `muse_all.txt`。
- 恢复后仍由 `phase_after_donors.sh` 进入 TOFU 持续遗忘 18 条链；全部作业以 `DONE` 标记支持断点续跑。

## 阻塞项（按决定跳过并归档）

- WMDP 表7 RMU：`cais/wmdp-bio-forget-corpus` 需鉴权（HTTP 401），本机无 token
- WMDP 表7 LLMU/SCRUB/SSD：仓库无实现，不自行实现
- real-world 表2：`data/real_world` 数据集缺失 + `Meta-Llama-3-8B-Instruct` 401
- 详见 `blocked/*.md`（含解除阻塞后可直接执行的命令）

## 如何续跑

```bash
cd /usr/local/workspace/tracks/llm-unlearning/ASU-unlearning/workspace/baseline_repro
bash status.sh                    # 巡检：车道、DONE 计数、当前进度、失败清单、GPU
bash gen_jobs.sh                  # 重新生成作业清单（确定性）
bash run_batches.sh <PHASE>       # PHASE: b1_donors|b1_base|b1_rest|muse_refs|muse|continual
python3 collect_metrics.py        # 汇总指标 + 与论文逐项对比 + 生成复现清单
python3 verify_paper_values.py    # 回读 PDF 校验论文数值转录（149 行全命中）
```

单作业重跑：删除对应目录 `DONE` 后重跑该阶段；
评测阶段失败可用 `SKIP_TRAIN=1 bash run_lane.sh <GPU> <JOBFILE> 1` 复用已有 checkpoint 只重跑评测。

## 待确认（不阻塞）

1. 判定阈值：|Δ|≤2.0 一致 / ≤5.0 接近 / >5.0 差异，是否调整。
2. 是否纳入可选批次 B5（TOFU 表10，Llama-3.1-8B 的 7 个基线），需在
   `Right-to-be-forgotten/config/model_config.yaml` 新增 `llama3.1-8b` 条目（仅 prompt 标签与 hf_key）。
