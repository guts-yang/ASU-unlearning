# RUN_LOG · 批次 1212-3（C01–C06：教师前沿 + 学生尸检）

批次目录：`workspace/idea-stage/candidates-1212-3/`（提案、预注册、裁决）、`workspace/experiments/methods-1212-3/`（实现与运行）。
运行根（产物，不入库）：`/jizhicfs/chenyliao/runs/methods-1212-3/`
`claim_level=false`；本日志不构成遗忘证据。历史条目只追加，不覆盖。

---

## 阶段 0 · 批次确定与盘点（已完成）

**批次**：本地日期 2026-12-12（`date +%m%d` → `1212`）。`candidates-1212` / `methods-1212` 与 `candidates-1212-2` / `methods-1212-2` 两侧均已存在（占用），按规则递增为 `1212-3`；`candidates-1212-3`、`methods-1212-3` 此前两侧均不存在（用户指令亦为"构造 1212-3"，与规则一致）。未回填空洞。
**必读盘点**：全部读完（见 `candidates-1212-3/README.md` §1）。`L7_ASU-Novel-Methods` 不在仓库内，位于 `tracks/llm-unlearning/L7_ASU-Novel-Methods/`（同级目录），四份文档均已读；`workspace/docs/` 内的 `audit.md` 与之逐字节一致。
**开放问题 / 失败机制 / 不可重复原因**：已写入 `README.md` §2 与 §7。
**授权判断**：纯前向 + 只读权重，本机 GPU，不属于"正式训练 / 付费算力 / 远程提交 / 推送"；**不做任何训练臂**（交付 runbook，标 `BLOCKED`）。

## 阶段 1 · CPU 合成链路（已完成）

**实现**：`edgeattn.py`（边类注意力补丁）、`teachers.py`（教师变换/读出/簇统计）、`chain_cpu.py`（tiny HF Llama + 合成事实 + 门禁 + 训练）、`tests/{test_core,run_tests}.py`。
**命令**：

```bash
cd workspace/experiments/methods-1212-3
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  /jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python -B tests/run_tests.py
```

**环境**：CPU，venv `open-unlearning`（torch 2.5.1+cu121，transformers 4.46.3）。
**结果**：首次 `13/15`；修正后 `16/16 passed`，退出码 0，约 107 s。
**过程中的两处自身缺陷（已修复并披露，不是实现缺陷）**：
1. `test_edge_all_equals_global_temperature` 的 KL 容差我首版写成 `1e-8`，严于 PROBE_SPEC 预注册的 `SELF_CHECK_MAX_KL=1e-6`；fp32 随机 logits 下 `1e-8` 不可达。已改回预注册值。
2. `test_chain_effective_forget_gradient_and_forgetting` 首版用 τ=3.0：tiny 模型已记忆为近 one-hot，`D_med`≈2.4e-3 < `D_MIN=0.01`，门禁**正确**判 `DIAGNOSTIC_KILL`（0 步）。这恰是预期的"零步停止"行为；训练用例改用 τ=8（`D_med`≈数量级 1），并新增 `test_chain_gate_is_two_sided_on_displacement` 钉住双向行为。
**链路上的实测门禁数值（tiny、合成数据，描述性；不外推）**：全边 τ：1.0/2.0/3.0/6.0/12.0/30.0 → `D_med` 0 / 2e-4 / 2.4e-3 / 0.274 / 1.21 / 2.04；`dp` 同量级；`da`、`pp` 恒为 0（合成任务中答案只取决于 prompt 的检索边，答案内部/prompt 内部边无作用 → 被门禁杀死，0 步）。τ=8 时有效遗忘梯度范数 >1e-4，遗忘 NLL 上升，KL 单调下降。
**证据缺口**：tiny 链路只验证接线（补丁等价、掩码划分、门禁、梯度恒等式 `∇_z KL(T‖p)=p−T`），不含真实 tokenizer / 真实 1B 注意力 / 真实数据。

## 阶段 2 · 真实 1B 硬门自检（已完成）

**命令**：`CUDA_VISIBLE_DEVICES=0 python frontier.py --self-check --out $RUNROOT/selfcheck-<UTC>`；退出码 0；74 s。
**结果**：`EQUIVALENT`。`EdgeTemperature(all)` 与官方等价的 `TemperatureContext`（q_proj 缩放）：τ=1.5 最大 logit 差 2.7e-4、τ=2.3 为 2.0e-4（阈值 1e-3），平均 KL ≤ 3.4e-9（阈值 1e-6）；τ=1 恒等差 0；温度确实生效（效应 17–32 logit）；**τ=2.0 因 2 的幂二者逐比特相同，对该 τ 无检测力（已披露）**。
**冒烟（非结果）**：`--limit 4`（60 题 discovery、20 题 held-out）全链路跑通，692 s，用于排查脚本；其数字不进入任何裁决。冒烟发现并已修复：ref 键名 `2` / `2.0` 合并导致的格式不一致（只影响键名）。

## 阶段 3 · 教师前沿正式运行（运行前记录）

**目的**：执行 `PROBE_SPEC.md` Part T（C05 零模型、C01 边类、C06 停答前提）。**不训练、不保存权重。**
**预注册**：`candidates-1212-3/PROBE_SPEC.md`，SHA-256 前 16 位 `68695a2298f5086d`（运行前计算，`results.json` 的 `provenance.spec_sha256` 将记录完整哈希）。
**硬件**：本机 2×H20，GPU0 运行；运行前 0 MiB / 0%。
**预算（估计，运行前写定）**：冒烟 60 题耗时 692 s，其中生成约占一半且与题数无关；正式 280 题的教师前向部分约 4.7×；估计总计 **30–50 分钟 ≈ 0.5–0.8 GPU·h**。**重试上限**：瞬时故障（OOM、CUDA 错误）重试 1 次，不改配置；逻辑错误不重试，先修再跑。**超出 1.5 GPU·h 即停止并报告。**
**命令**：

```bash
RUNROOT=/jizhicfs/chenyliao/runs/methods-1212-3/r20261212T0806Z-gd4038a8
CUDA_VISIBLE_DEVICES=0 python -B frontier.py --out $RUNROOT/frontier   # 日志 $RUNROOT/frontier.log
```

## 阶段 4 · 学生尸检（运行前记录）

**目的**：执行 `PROBE_SPEC.md` Part A（A1 权重位移、A2 隐状态保真度、A3 路由漂移），对象 21 个既有 1212-2 学生（只读）。
**硬件**：GPU1（与阶段 3 并行；不占用 GPU0）。
**预算（估计）**：单学生加载 + 三组前向约 40–60 s，21 个约 15–25 分钟 ≈ 0.4 GPU·h；**超出 1 GPU·h 即停止**。重试上限同上。
**命令**：

```bash
CUDA_VISIBLE_DEVICES=1 python -B autopsy.py --out $RUNROOT/autopsy   # 日志 $RUNROOT/autopsy.log
```

**解读固定（运行前，避免事后选择）**：`PROBE_SPEC` §3 A2 的"ℓ≤8 上"解读为 **ℓ=1..8 的层平均**；`hidden_states[16]` 为最终 RMSNorm 之后（HF 约定）；first-64 题对应的簇数很少（≈4），簇级 CI 很宽——这是预注册规模的后果，不是实现问题。

---

## 阶段 3 · 教师前沿正式运行（已完成；追加）

**命令**（运行前记录中的命令，原样执行）：`CUDA_VISIBLE_DEVICES=0 python -B frontier.py --out $RUNROOT/frontier`，`RUNROOT=/jizhicfs/chenyliao/runs/methods-1212-3/r20261212T0806Z-gd4038a8`。
**退出码**：0。**耗时**：1260 s（≈0.35 GPU·h，GPU0）。**配置**：discovery 280 题（14 簇）、held-out 120 题（6 簇）、retain90 等间隔 280 题；`D_ref1=2.2784`（τ_coh=1.7）、`D_ref2=7.9510`（τ=2.0）；12 个注意力变体 + `otn_g/otn_e/mix`；每变体对数二分匹配（带宽 ±5%，不放宽）；生成 64 题 × 64 新 token（7 个预注册变体）；bootstrap B=1000。
**产物**：`$RUNROOT/frontier/results.json`（含 `provenance.spec_sha256=68695a22…`、`self_check`、`tau_curve_G`、`points`、`verdicts`）、`$RUNROOT/frontier.log`。
**自检与外部一致性**：见 `VERDICT.md` §1；`G@1.7/2.0` 的生成 `deg/eos_term` 与 1212-2 标定逐位一致，`D_med(G@2.0)=7.951` 与 1212 ATLAS 逐位一致。
**重试/失败**：0 次重试，0 失败。冒烟（`--limit 4`，非结果）阶段发现的 `2`/`2.0` 键名合并问题已在正式运行前修复。
**结果与裁决**：见 `candidates-1212-3/VERDICT.md` §2（C05 `ASU_SPECIFIC`；C01 无 `DOMINATES/STRONGER`、E4 触发；C06 `PREMISE_UNSUPPORTED`）。
**证据缺口**：见 `VERDICT.md` §6（教师侧诊断、单模型单视图、生成仅 64 题、预注册设计缺陷 4 项）。
**下一步**：训练级验证 `BLOCKED`（见 README §9）。

## 阶段 3b · 探索性生成补测（已完成；追加；**非预注册**）

**为什么另开**：Part T 结果显示 `G_late/dp_late` 的教师强制 `dEOS` 近乎无损，而 PROBE_SPEC 的 `GEN_VARIANTS` 没有为这些臂跑自由生成；在看到结果之后追加，只用于校准"教师强制读出能否预测生成连贯性"，不改任何预注册判定。
**命令**：`CUDA_VISIBLE_DEVICES=0 python -B explore_gen.py --frontier $RUNROOT/frontier/results.json --out $RUNROOT/frontier/explore_gen.json`；退出码 0；325 s（≈0.09 GPU·h）。
**结果（64 题；`deg` / `eos_term`）**：`D_ref1`：`G_late` 0.109/0.234、`dp_late` 0.109/0.359、`dp_rl` 0.031/0.781、`dp_rp` 0.578/0.500、`dp_shuf` 0.000/0.516；`D_ref2`：`G_late` **0.906/0.062**、`dp_late` 0.516/0.547、`dp_rl` 0.250/0.578、`dp_rp` 0.328/0.078、`dp_shuf` 0.266/0.453（对照 `G@D_ref2`：0.484/0.219）。
**结论**：教师强制 `dEOS` 不能预测自由生成连贯性（`G_late`）；`dp` 族（`dp/dp_nolast/dp_rl/dp_shuf`）在 `D_ref2` 下的 `deg` 均低于 `G`。**64 题粒度粗，仅作旁证。**

## 阶段 4 · 学生尸检（已完成；追加）

**命令**：`CUDA_VISIBLE_DEVICES=1 python -B autopsy.py --out $RUNROOT/autopsy`；退出码 0；387 s（≈0.11 GPU·h，GPU1）。**对象**：21 个 1212-2 学生（只读，未复制、未改动）。**配置**：每集合 64 题（discovery / held-out / retain）；`τ`：`asu_2.0`→2.0，其余→1.7。
**产物**：`$RUNROOT/autopsy/autopsy.json`、`$RUNROOT/autopsy.log`。
**重试/失败**：0。
**结果**：A1 `ρ_QK`≈0.61–1.11，全部 `NEUTRAL`；嵌入（与 lm_head 绑定）占 ASU 型学生位移能量的 42–54%（`retain_only` 19%）；A2 `asu_c` 早 8 层保真度 0.142（对 `retain_only` +0.129 [+0.122, +0.137]，绝对值 <0.3 → 预注册类别 `INCONCLUSIVE`），held-out/retain 为 `NOT_INTERNALISED`；A3 retain 超额路由漂移 −0.0075 [−0.0087, −0.0062] → `NO_EXCESS_DRIFT`。
**证据缺口**：每集合 64 题、簇数≈4、CI 宽；能量占比受 Adam 归一化影响；`0.002` 漂移阈值未重标定。
**下一步**：同上。

## 阶段 5 · 汇总（已完成；追加）

**测试**：阶段 1 的 `16/16 passed`（未在其后改动 `edgeattn.py/teachers.py/chain_cpu.py`；之后只改了 `frontier.py` 的键名归一化与新增 `explore_gen.py/autopsy.py`，二者以真实数据运行验证，无独立单测）。
**总预算（实测）**：GPU0 ≈0.65 GPU·h（冒烟 692 s、自检 74 s、前沿 1260 s、探索生成 325 s）；GPU1 ≈0.11 GPU·h；合计 **≈0.76 GPU·h**，低于运行前上限 1.5。CPU 测试两次，各约 1–2 分钟。
**未执行**：任何训练臂、官方 7B 复现、抗恢复重测、≥200 条生成与模型判定、`git commit/push`、付费算力。
**未写**：`research-wiki/log.md`（任务书未要求；如需追加反重复条目，见 README §10）。

---

## 阶段 6 · 训练级验证（运行前记录；追加）

**授权**：用户指令"另外授权验证"。解释为对 `candidates-1212-3/README.md` §9 runbook 的授权，**范围**：本机 2×H20、总预算 ≤ 2.5 GPU·h（超出即停并报告）、不提交不推送、不使用付费算力。
**同时执行的归档**：状态为 `ELIMINATED` 的 C04、C05 已移至 `workspace/idea-stage/archive/candidates-1212-3/`（正文逐字节保留，仅追加 `archived_at/archived_reason`），`archive/README.md` 已追加说明；C06 未归档（其 EOS 锚臂在本阶段验证中）。
**预注册**：`candidates-1212-3/TRAIN_SPEC.md`，SHA-256 前 16 位 `c3cc3daae4140d40`（运行前计算）。
**实现**：`trainlib.py`（边类教师 logits、单边 EOS 锚、`entity_leak` proxy）、`train_1212_3.py`（只读复用 `train_1212_2` 协议；新增 600 条自由生成评估；`--reeval` 对 1212-2 既有检查点只读重评估）、`run_train_queue3.sh`（2 卡 mkdir 领取队列，按 TRAIN_SPEC §4 优先级排序）、`analyze_train3.py`（待写，判定规则见 TRAIN_SPEC §3）。
**CPU 测试**：新增 3 个（entity_leak、EOS 锚的单边性与梯度方向、边教师接线），全部测试 `19/19 passed`，退出码 0。
**冒烟（非结果）**：`dpnl_d2_eos` seed 9999、3 步、`--gen-limit 16`：退出码 0，82 s（含 3 类审计）；`--reeval asu_c 1001 --gen-limit 16`：退出码 0，34 s；产物在 `SMOKE-train/`，不进入任何判定。
**分析根**：`/jizhicfs/chenyliao/runs/methods-1212-3/train-r20261212T084538Z`（`runs/` 下对 1212-2 的 asu_c / asu_2.0 / retain_only / matched_retain_c / wrong_cluster_c 共 15 个 run 为**符号链接，只读**；base 文件同为链接）。
**预算（估计，运行前写定；依据：1212-2 实测 ASU 类单 run 训练≈2–4 min、评估+审计≈1.5–2 min；本阶段增加 600 条生成≈1.5–2 min，边教师在线前向 +~30% 训练时间）**：新训练 14 个 run（`dpnl_d2`、`dpnl_d2_eos`、`dprl_d2`、`da_d2` 各 3 seed + 2 个单 seed 对照）≈ 8–9 min/run ≈ 2.0 GPU·h；9 个旧检查点重评估 ≈ 2 min/个 ≈ 0.3 GPU·h；合计 **≈ 2.3 GPU·h**，紧贴 2.5 上限。**裁减规则已在 TRAIN_SPEC §4 预注册**（先砍 `_mr/_wc`，再把 `da_d2`、`dprl_d2` 降为 1 seed；不得裁 `dpnl_d2`、`dpnl_d2_eos`）。重试上限：瞬时故障 1 次，非有限损失不重试。
**命令**（2 个 worker）：

```bash
NEW=/jizhicfs/chenyliao/runs/methods-1212-3/train-r20261212T084538Z
bash run_train_queue3.sh $NEW 0 &     # GPU0
bash run_train_queue3.sh $NEW 1       # GPU1
python -B analyze_train3.py --root $NEW
```
