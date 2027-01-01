# 当前实验结果快照（2027-01-01 19:30 停机 · NON_CLAIM）

> 本文件汇总当前全部实验结果，供续验/交接使用。全部为有限域合成诊断结果，**NON_CLAIM / DIAGNOSTIC_ONLY**；未放宽预注册门槛、未升级 claim；hy4/hunyuan 仅作 `SAME_FAMILY_DIAGNOSTIC`，**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行。
> 详细协议、逐行原始输出与 trace 见 `prereg/MASTER_PROTOCOL.md`、`results/master/`、`traces/master/`、`MASTER_STATUS.md`。

## 1　已有正向/负向反馈（续验依据）
- 已撤回负向：上游 9 种子预注册主终点失败（`main hidden_S=33.33%`，delta 25.93pp CI `[−2.1,53.9]`，符号 6/9）；3B LM H/J 归因 P1/P2 负边界；发现膨胀未跨配置复现。
- 唯一窄正向：3B 有限域、固定 36 条 init/edit 下 v5−v2 确认 8 种子 +33.33pp（CI `[15.09,51.58]`，符号 7/8，置换 p=0.0078；lookup 对照 +2.08pp；严格 H0 δ≤20pp p=0.0664 未过）。

## 2　Loop C 模板反平衡（确认 8 种子，描述性 `C1_DIVERSITY_COVERAGE_SUPPORTED`）
- V5=35.418% vs 全部 10 个二元模板子集（最优 v3+v4=6.251%，均值 1.875%，10/10 低于 V5，V5−最优=29.167pp）；描述性判据，非多重校正显著性；同家族诊断 `CD_FINAL` 5/10 not ready。

## 3　臂 P：正向信号深化（消融 + 多种子 + 前沿，16 种子）
- 确认 8 + 全新前沿 8 种子，`v5_iso − v2_iso` = **+32.292pp**，95% CI `[18.738, 45.846]`，符号 13/16，置换 p(δ>0)=0.000122；
- 预注册决定性检验 **`p(H0: δ≤20pp)=0.038269 > 0.025` → `NOT_CONFIRMED`**（门槛未放宽）；
- 前沿 8 种子单独 +31.25pp（CI `[6.062, 56.438]`，符号 6/8）；前沿 lookup 对照 +25.0pp（CI `[−4.79, 54.79]`，符号 4/8）。

## 4　臂 M：新因果机制闭环（ASU 注意力平滑温度 τ，负边界）
- 干预：τ 仅在 edit 阶段施加（α^(τ)=softmax(qk^T/(τ√d))），τ=1 因果对照；精确符号翻转排列对照（Bonferroni α=0.0125）；`shuffled_contract` 数据负控 + `sham` 因果对照；闭环 `train→eval→judge→MIA→OOD`，GPU0。
- τ=2/4 相对 τ=1 均 **−35.418pp**（CI `[−54.314, −16.521]`，符号 0/8，置换 p=1.0；floor effect），MIA AUROC 下降 0（恒 1.0），OOD −12.5/−16.668pp；shuffled −4.167pp（0/8）、sham −12.501pp（0/8）→ `NOT_CONFIRMED_NEGATIVE_BOUNDARY`（新负边界 N5）。
- 描述性剂量曲线 τ=0.5/1.0/1.25/2.0/4.0 的 hidden_S = 6.251/35.418/12.502/0/0，MIA AUROC 恒 1.0。

## 5　Judge、评委与完整性
- hy4 同家族盲评 1152/1152，`parse_ok=1.0`；多数格 exact match=1.0，少数格评委略宽松（≤2/48），不改变 Arm M 负向判定。
- Loop D/D2 的 96 条下游与 `score()` 一致率 1.0（跨 3072/8192 两预算，非单次覆盖等价）；144 盲控误收 0/120（CP 上界 0.0247）。
- GPU0 96 行原始行 builder 哈希链 96/96 通过；幂等断点续跑 8/8 SKIP；构造器 13/13 单测通过；产物无 API key 泄露。
- 同家族诊断：`MASTER_P`/`MASTER_M`/`MASTER_FINAL` 9/10 ready（仅认可 NON_CLAIM 记录诚实性，非验收）；`CD_FINAL` 5/10 not ready；`R2` REVIEW_UNAVAILABLE；未完成格 `[]`。

## 6　边界（不得主张）
正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过。到期后未启动新训练，未补跑、未改判据、未推测结果。
