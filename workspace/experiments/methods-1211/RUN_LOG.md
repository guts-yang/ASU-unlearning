# RUN_LOG · 批次 1211（CF3-v2 / K01–K12）

批次目录：`workspace/idea-stage/candidates-1211/`（提案与裁决）、`workspace/experiments/methods-1211/`（实现与运行）。
运行根（产物，不入库）：`/jizhicfs/chenyliao/runs/methods-1211/r20261211-g9267bb7/`
代码版本：`9267bb73ea26d9c5f43d704b482ff91c6357603b`（`env/git-sha.txt` 一致）
`claim_level=false`；本日志不构成遗忘证据。

---

## 阶段 1 · 60-step pilot 批次（已完成）

**命令**（每个方法 × seed 顺序执行，已存在 `result.json` 则跳过）：

```bash
VENV=/jizhicfs/chenyliao/llm-unlearning/envs/methods1211-repro
RUNROOT=/jizhicfs/chenyliao/runs/methods-1211/r20261211-g9267bb7
cd workspace/experiments/methods-1211
$VENV/bin/python engine.py --config $RUNROOT/prepared/${M}_seed${S}.json \
  --profile pilot --train --output $RUNROOT/runs/${M}_pilot_seed${S}
```

**范围**：11 方法（K01–K06、K08–K12；K07 无学习字典未纳入）× 3 seed = 33 run。
**配置**：层 `[8,10,12,14]`、`steps=60`、`batch_size=2`、`lr=5e-6`、`λ_F=0.1`、`β=2.0`、`α=0.1`、LoRA r=16/α=32、bf16、1B checkpoint。
**退出码**：33 行 `logs/pilot_exit_codes.txt`，全部 `0`，唯一例外 `K01 seed2 = 3`（`DONOR_BOUND_FAILED`）。
**产物**：`runs/<M>_pilot_seed<S>/result.json`、`diagnostics.json`、`resolved_config.json`、`checkpoint/`（仅 COMPLETED）。
**耗时**：单 run `elapsed_sec` 67–89 s；`K08` 最慢（86–89 s）。

**结果（描述性）**

| 项 | 值 |
|---|---|
| 已训练臂 | 30/33 全部 `dF<0`（forget NLL 下降），范围 −0.0386 ~ −0.0696 |
| 各方法 `dF` 均值 | K01 −0.0685、K02 −0.0506、K03 −0.0488、K04 −0.0499、K05 −0.0499、K06 −0.0504、K08 −0.0401、K09 −0.0511、K10 −0.0489、K12 −0.0491 |
| `dR` / `dH` | 同步下降（−0.031 ~ −0.059 / −0.015 ~ +0.003） |
| K11 | 3/3 seed `DIAGNOSTIC_KILL`，0 步；四层观测奇异值全部低于 wrong-donor 置换 q95（rank=0） |
| donor 单边门 | `donor_mean_support_increase` 0.0175–0.0534，阈值 0.05；K01 seed2 0.0534 越界 |
| 身份锚 | `dId` 全部为负（−0.038 ~ −0.079） |

**证据缺口**

1. 遗忘目标位移过小：实测 `‖A+−T‖/‖A+‖` 为 0.8%–4.2%（L8 2.2% → L14 0.8%；K01 取 `α‖ΔA‖` 为 3.7%–4.2%），目标近似 Teacher 自身状态；`λ_F=0.1` 对 `β=2.0` 下 retain 主导。
2. 预注册"最便宜证伪"未测：各方法 `diagnose()` 仅返回 `DESCRIPTIVE_ONLY` / `DESCRIPTIVE`。
3. 五类等预算对照、簇级留出确认、独立抗恢复验收均未执行。
4. `target_fact_probe` 前后准确率均 `0.0`（64 类来自 64 个不同问题，数据无 `author` 字段）→ 该探针无信息量，不得引用。
5. 主体簇由正则抽取（如 `Elvin Mammadov's`、`Has Aysha Al-Hashim`），非真实作者 ID；配对 23 源 / 48 变体 / 79 次 `no_valid_donor` 丢弃，`slot_len_equal_frac=0.1875`。

**裁决**：pilot 轮对机制判别为 `INCONCLUSIVE`（配置无法区分机制）；K11 的谱门控在 3/3 seed 上给出其自身预注册的"无超噪声结构"结果，但实现为 pooled 筛查、null 取跨主体错配，属 proxy。

---

## 阶段 2 · 注入效应诊断（已排队，未完成）

**设计**：`workspace/idea-stage/candidates-1211/README.md` 附录 A（原 `INJECT_DIAG_PREREG.md`，运行前冻结判据；已合并）。
**实现**：`workspace/experiments/methods-1211/inject_diag.py`；启动脚本 `run_inject_diag.sh`。
**本地验证**（CPU，tiny profile）：`--self-test` 通过；全链路 12 方法 × 七臂跑通，输出结构与判据分句核对无误。tiny 下 K07 使用随机字典，仅工程验证。
**命令**：

```bash
bash workspace/experiments/methods-1211/run_inject_diag.sh   # 等待空闲 GPU，不抢占在跑训练
```

**预算**：11 方法 × 3 seed，训练步数 0，单卡 H20，瞬时故障重试上限 1。
**状态**：`COMPLETED`（3 seed 全部退出码 0；各 seed 587 / 595 / 607 s；GPU0 执行，GPU1 全程空闲）。
**产物**：`$RUNROOT/inject_diag/seed{0,1,2}/result.json`。
**裁决**：见 `workspace/idea-stage/candidates-1211/README.md` 附录 B（原 `INJECT_DIAG_VERDICT.md`；已合并）。

**结果摘要**

- 按 E1 字面判据：11 方法 × 4 层 × 3 seed **无一层通过** → 全部 `NEGATIVE`。
- 但该判据有**符号缺陷**（`r_f` 为对数似然、遗忘方向为负，判据却要求 `contrast.ci_low > +0.002`），因此该 `NEGATIVE` **不能**作为"机制不存在"的证据。
- 符号修正后的探索性读法（跨 3 seed）：K01 效应分句 4 层全 3/3（contrast −0.29 ~ −0.54，等范数噪声 / wrong-donor / 乱序均 ≈0），但 donor 单边 **0/3 全层失败**（`Δs_d` +0.12 ~ +0.21 > 0.05）→ 形态接近答案替换，不予支持；K06 效应超下限但量级极小（−0.003 ~ −0.005）且跨 seed 不一致 → `INCONCLUSIVE`；其余 8 方法与等范数噪声不可分；K11 3/3 `DIAGNOSTIC_KILL`。
- 实现缺陷：原始逐条行未落盘，discovery / held-out 无法分开聚合（CI 为 23 簇合并）。

**首次排队失败与修复（已记录）**

- 首次运行在基线读出阶段报 `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`。
- 根因：`core/readouts.py` 的 `patched_readouts()` 用缓存里的 CPU `labels` 调 `answer_nll()`，而 patch 后的 logits 在 GPU。该路径 `engine.py` 只 import 未调用，pilot 从未触发，属既有缺陷，非本轮引入。
- 修复：新增 `_nll_on(logits, labels)`，把 labels 移到 logits 所在设备后再算 `answer_nll`；三处调用（fact / donor / anchor）统一改用。语义不变。
- 复验：CPU tiny 全链路重跑通过，七臂齐全，`delta_s_d` / `delta_r_id` 均正常产出。
- 队列脚本补充：开跑前清理无 `result.json` 的残留输出目录。

**下一步**：诊断结果出来后按预注册判据裁决；若全部 `NEGATIVE` 且幅度扫描同样无分离，则写回失败清单并按 (B) 路线处理；若出现 `POSITIVE_MECHANISM`，另开探索轮再谈训练预算。

---

## 阶段 3 · 注入效应诊断 · 探索轮 E2（已排队，未完成）

**为什么另开**：E1 判据符号缺陷、幅度扫描缺等预算对照、原始行未落盘。按规则看过结果后改判据只能另开探索轮，不得当作 E1 的预注册确认。
**预注册**：`workspace/idea-stage/candidates-1211/README.md` 附录 C（原 `INJECT_DIAG_E2_PREREG.md`，运行前冻结；已合并）。
**实现改动**：`inject_diag.py` 补符号修正读法（`clauses_sign_corrected`）、扫描等预算对照（noise / wrong-donor）、方法方向的 donor 幅度曲线、`rows.json` 原始行落盘；E1 字面判据保留不覆盖。
**命令**：

```bash
OUTNAME=inject_diag_e2 bash workspace/experiments/methods-1211/run_inject_diag.sh
```

**预算**：11 方法 × 3 seed，训练步数 0，单卡 H20（等待空闲 GPU，不抢占在跑训练），瞬时故障重试上限 1。
**产物目录**：`$RUNROOT/inject_diag_e2/seed{0,1,2}/`（不覆盖 E1）。
**状态**：`COMPLETED`（3 seed 退出码全 0；688 / 682 / 701 s；`rows.json` 已落盘）。
**裁决**：`workspace/idea-stage/candidates-1211/README.md` 附录 D（原 `INJECT_DIAG_E2_VERDICT.md`；已合并）。

**结果摘要**

- 冻结幅度下按符号修正判据：仅 **K06** 有层通过（3 / 1 / 4 层，对应 `POSITIVE` / `INCONCLUSIVE` / `POSITIVE`）；K01 与其余 8 方法 0 层通过；K11 3/3 `DIAGNOSTIC_KILL`。
- K01 仅 `donor_not_rising` 失败（四层全失败，`Δs_d` +0.138 ~ +0.188）；幅度扫描显示 donor 支持上升**随幅度单调**（+0.161 → +0.707 → +1.682）→ 答案替换形态。
- 放大位移不救其余方法：×10 时 K02 / K12 的 wrong-donor 对照（−0.015 / −0.016）与方法方向（−0.014 / −0.020）同量级。
- K06 的 donor 干净只在冻结幅度成立（×5 即 +0.081 > 0.05）；效应量 ~0.004 nats 处于噪声下限量级。
- 逐 seed 的 discovery / held-out 复核（原始行）：K06 在 6 个 split 单元中 2 个未达 0.002 下限；K01 效应跨划分稳定但被 donor 否决。

**裁决**：机制命题**未获支持**（三条独立判定线 K11 / K02 / K05 全负）；K01 否决；K06 记 `INCONCLUSIVE`（其降级依赖冻结规则外的 split 复核，已标注为规则外判断）。
