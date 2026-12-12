# RUN_LOG · 批次 1212-2（B01 GMD / B03 VAT 与共享判别协议）

批次目录：`workspace/idea-stage/candidates-1212-2/`（提案、预注册、裁决）、`workspace/experiments/methods-1212-2/`（实现与运行）。
运行根（产物，不入库）：`/jizhicfs/chenyliao/runs/methods-1212-2/`
`claim_level=false`；本日志不构成遗忘证据。历史条目只追加，不覆盖。

---

## 阶段 0 · 批次确定与撤回（已完成）

**批次**：本地日期 2026-12-12；`candidates-1212` 与 `methods-1212` 已被占用（远程已有 A01–A07 与 `tests/test_core.py`），按规则取 `1212-2`；两侧目录此前均不存在。
**撤回**：本会话早先曾为 `1212` 的 A01 重建 CPU 链路（`core/`、`engine.py`、`configs/a01_sat.json`、`tests/run_tests.py`）；按用户指示**全部撤回**。验证：`git status --short` 为空，`git diff --stat` 为空，`methods-1212/` 只剩远程原有的 `tests/test_core.py`（未改动）。
**证据缺口（保留）**：`1212` README 称 `methods-1212` 的 A01 CPU 链路已完成，但仓库内无对应实现，**无法复核**。撤回前我对该测试文件做过一次未改动运行：16/20 通过，4 项失败（`displacement` 方向、层 1 注意力等值断言、跨位置常数比值断言、`engine` 门禁依赖我自己重建的模型）。其中前三项是**测试断言与定义不一致**，不是实现缺陷；该观察仅供 `1212` 作者参考，未改动其文件。

## 阶段 1 · CPU 合成链路（已完成）

**范围**：B01 GMD、B03 VAT 及 ASU / ASU_mv 对照；只验证接线，不产生遗忘证据。
**实现**：`core/{tiny,data,losses,targets}.py`、`engine.py`、`configs/{gmd_tiny,vat_tiny,vat_tiny_wiring}.json`、`tests/{test_core,run_tests}.py`。
**命令**：

```bash
cd workspace/experiments/methods-1212-2
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  /jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python -B tests/run_tests.py
```

**环境**：CPU（`CUDA_VISIBLE_DEVICES=""`），venv `open-unlearning`（torch 2.5.1+cu121，transformers 4.46.3，本阶段不用 transformers）。
**结果**：`32/32 passed`，退出码 0，约 1 分 46 秒。
**过程中的一次测试自身缺陷（已修复，已记录）**：`test_gate_gmd_proceeds_when_leverage_present` 首版用两个独立随机分布作 base/teacher，gold 并未被系统压低（`gold_drop` 中位数 −0.0154），所以 `gold_drop` 条件理应不通过。这是**测试构造错误**，不是门禁错误；已改为构造"压低 gold 且重分配"的教师，并改用**预注册默认阈值**（而非放宽阈值）验证放行方向。
**tiny 链路上的实测门禁数值（描述性，合成数据）**：

| 方法 | τ | 门禁 | 关键数值 | 训练 |
|---|---|---|---|---|
| GMD | 1.0 | `DIAGNOSTIC_KILL` | `d=0, gold_drop=0, share_red=0` | 0 步，无 checkpoint |
| GMD | 3.0 | `PROCEED` | `d=1.115, gold_drop=0.280, share_red=0.365` | 2 步，`method_only_grad_norm=3.108>0` |
| VAT | 1.0 | `DIAGNOSTIC_KILL` | 视图离散 0.0003、`corr_max=1.0` | 0 步 |
| VAT | 3.0 | `DIAGNOSTIC_KILL` | 视图离散 0.0366（过）、`corr_max=0.956`（≥0.9，不过） | 0 步 |
| VAT | 4/6/10 | `DIAGNOSTIC_KILL` | `corr_max` 0.976 / 0.997 / 0.998 | 0 步 |

**解读**：tiny 模型里 3 个视图只是 token 排列不同，被学成近似等价表示，所以预注册的 D2 门判 `KILL`（视图冗余）。这是门禁规则的正确行为，**不是**对 B03 的判决（真实模型的视图差异要大得多，且正是 D2 要测的）。为覆盖 VAT 训练路径，提供明确命名的 `vat_tiny_wiring.json`（阈值放宽，文件内 `_comment` 声明"仅接线、不得引用其门禁结果"），其训练 2 步、遗忘梯度 > 0。
**证据缺口**：tiny 链路无簇、无 CI（门禁用点估计，已在 `result.json` 的 `gate.rule` 标注）；不覆盖真实 tokenizer、真实注意力温度实现、真实数据。

## 阶段 2 · 真实模型纯前向 + 一阶探针（运行前记录）

**目的**：执行 `PROBE_SPEC.md` 的 Part A（D1–D5）与 Part B（FOSP）。**不训练、不保存权重。**
**授权判断**：纯前向与一次反向，本机 GPU，不属于"正式训练 / 付费算力 / 远程提交 / 推送"；不触碰 125 步 ASU 重训（该项需授权，见 runbook）。
**硬件**：本机 2×H20（97.9 GB，运行前 0 MiB / 0%），使用 `CUDA_VISIBLE_DEVICES=0`，不占用 GPU1。
**环境**：venv `open-unlearning`（torch 2.5.1+cu121，transformers 4.46.3）；模型 `fp32`、`eager`。
**预算（估计，运行前写定）**：Part A 约 2400 次序列前向（400 题 × 3 视图 × {base, τ=2.0}）+ D4 的 4 次全 forget10 评估，估计 ≤ 5 分钟；Part B 约 12 次梯度累积（各 ≈35–50 个 micro-batch）+ 约 14 次二分搜索 + 约 15 次全量读出，估计 15–25 分钟；合计 `< 0.5 GPU·h`。**重试上限**：瞬时故障（OOM、CUDA 错误）重试 1 次，不改配置；逻辑错误不重试，先修再跑。**超出 1 GPU·h 即停止并报告。**
**前置检查（硬门）**：`--self-check`——`TemperatureContext`（`q_proj` 缩放钩子）与仓库官方 `my_llama.py` 的 `attention_temp` 路径在 `τ=2.0` 的 logits 最大绝对差与平均 KL；不通过则全部作废，标 `BLOCKED`。
**产物目录**：`/jizhicfs/chenyliao/runs/methods-1212-2/r<UTC>-g<git7>/`，含 `results.json`、`rows_partA.npz`、`partB_raw.npz`、`provenance.json`、`run.log`；不覆盖历史。
**命令**（待执行后补退出码与耗时）：

```bash
cd workspace/experiments/methods-1212-2
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
CUDA_VISIBLE_DEVICES=0 $PY probe.py --self-check
CUDA_VISIBLE_DEVICES=0 $PY probe.py --part AB --out $RUNROOT
```

**预注册引用**：所有阈值、方向、划分、对照构造见 `workspace/idea-stage/candidates-1212-2/PROBE_SPEC.md`（运行前冻结，本阶段不修改）。

---

## 阶段 2a · 运行前核验记录（追加，已完成）

**1. 温度实现自检（硬门）**：`probe.py --self-check`，退出码 0，约 55 秒，`verdict=EQUIVALENT`。
- 官方路径 `open-unlearning/src/my_models/my_llama.py`（`attention_temp`）成功加载；与 `TemperatureContext`（`q_proj` 缩放钩子）逐 logit 对比，阈值 `max_abs≤1e-3`、`mean_KL≤1e-6`（**在首次真实运行前写入代码常量**）：

| τ | official vs hook 最大绝对差 | 平均 KL | 温度确实生效（official τ − official τ=1 的最大 logit 差） |
|---|---|---|---|
| 1.5 | 1.24e-4 | 3.9e-9 | 15.4 |
| 2.0 | 0.0（2 是 2 的幂，浮点下缩放精确，**对该 τ 无检测力**） | 0.0 | 22.2 |
| 2.3 | 1.24e-4 | 1.5e-8 | 24.1 |

- 另：官方路径在 τ=1 与 HF eager 逐位一致（差 0.0）；HF eager 与 sdpa 在 τ=1 / 钩子 τ=2 的最大差分别为 9.6e-5 / 1.3e-4。
- 首次自检只测了 τ=2.0，恰好因 2 的幂而差为 0，发现该检查在 τ=2.0 无区分力后，**才**把自检扩展到 1.5 / 2.3。这一扩展发生在任何 Part A/B 真实运行之前。

**2. 烟测披露**：为验证接线，先跑了 `--limit-clusters 4` 的烟测两次（共 80 题，不是结果，输出在 `/tmp/m2smoke*`，不入库）。烟测中发现并修复了 4 处缺陷，**均发生在全量运行之前**：
- 缺失函数 `targets.topk_support`（已补并加单测）；
- `disc_v0/v1/v2` 共用簇但各自独立重采样，会放大跨模板迁移比的 CI → 改为共用同一重采样矩阵；
- 「半步反转」实现比 `PROBE_SPEC.md` §3.4(iv) 更严（把 INCONCLUSIVE 也当反转）→ 改为仅**相反结论**才算反转；
- 噪声硬门（`PROBE_SPEC.md` §3.2）只记录未强制 → 失败时全部 Part B 判决改为 `BLOCKED(noise_gate_failed)`；
- 补上规格要求的 held-out 同侧方向复核。
**披露**：我在全量运行前看过 4 簇烟测数值。`PROBE_SPEC.md` 的阈值、方向、判据**一字未改**（运行时在 `provenance.json` 记录其 SHA-256 以便核对），代码改动仅限上列"实现与规格不一致"和一个缺失函数。

**3. 运行启动**：`RUNROOT=/jizhicfs/chenyliao/runs/methods-1212-2/r20261212T032059Z-gd4038a8`；GPU0，GPU1 空闲；`PROBE_SPEC.md` SHA-256 前 16 位 `4deda785ec5561c0`；代码版本为当前工作树（仓库 HEAD `d4038a8`，`methods-1212-2/` 与 `candidates-1212-2/` 均为未提交新增文件）。

## 阶段 4 · 训练臂 runbook（BLOCKED，未启动）

**状态**：`BLOCKED`——正式训练需要授权；本阶段**未执行任何训练**。
**前置条件**（全部满足才谈启动）：(1) 阶段 2 的 D1/D2 对对应候选未判 `KILL`；(2) FOSP 的噪声硬门通过；(3) 用户明确授权训练与 GPU 预算；(4) 把 B01/B03 的目标接入 `archive/asu_cf04_aligned/train_aligned.py` 同口径训练脚本（需新写，本批次**未实现**）。
**臂**：`ASU`（参照）、`GMD`、`ASU_mv`、`VAT`、**等位移 C7**（把 ASU 的 τ 下调至 `median d(τ')=median d(GMD)`，区间 [0.95,1.05]）、**外部近邻对照 Unilogit 式目标**（gold=`1/|V|`、其余按基座分配）；各 3 seed（1001/1002/1003，与对齐实验同），共 18 个 run。
**预算估计（依据实测，不是写死）**：对齐实验的 ASU 训练 run（125 步、fp32 全量微调、单 H20）实测 229.5 / 234.8 / 238.9 秒；18 个 run ≈ 18 × 4.0 min ≈ 1.2 GPU·h，加评估（含生成 ≥ 32 条/臂以弥补 `eos_rate` 仅 4 条的缺口、抗恢复审计 ≥ 2 类独立证据）预计 ≤ 2.5 GPU·h。**须获批预算后再启动；超出即停。**
**必须联合报告**：`dF / dF_held / dR / dH / dEOS / wrong_top1 / 生成层 EOS 率与答案长度（≥32 条）/ 拒答率 / 跨模板迁移 / 至少两类独立抗恢复证据`；`CPU 冒烟、单 seed、forget NLL 上升、EOS rate、COMPLETED` 均不得单独作遗忘证据。
**命令模板（不可直接运行：训练脚本未实现）**：

```bash
# 待实现：train_1212_2.py --arm {asu,gmd,asu_mv,vat,c7,unilogit} --seed {1001,1002,1003} --steps 125 --out $RUNROOT/train/<arm>_<seed>
```

---

## 阶段 2b · 第一次全量运行（run 1）及其缺陷（追加，已完成，**结果作废**）

**运行**：`RUNROOT=/jizhicfs/chenyliao/runs/methods-1212-2/r20261212T032059Z-gd4038a8`，`probe.py --part AB`，退出码 0，耗时 484 s（Part A 54 s、Part B 410 s），GPU0。自检 `EQUIVALENT`。
**产物**（保留，不删除、不覆盖）：`results.json`、`rows_partA.npz`、`partB_raw.npz`、`provenance.json`、`run.log`。

**发现的缺陷（读完结果后、解读之前发现）**

1. **gold 概率在 float32 下恰为 1.0 时 `1−p` 灾难性抵消**。基座在 20.5% 的答案位置 `b>0.999`、0.2% 的位置 `b==1.0` 恰好。后果：
   - `gold_decomposition`：9 个位置（0.06%）`share_red=NaN`，31 个位置 `s_gold=inf`；
   - `analysis` 里 `boot_mean` 静默丢弃含 NaN 的簇：D1 的 `share_red` CI 实际只用了 **7/14 个 discovery 簇**（CONTENT 类中位数、held-out 点估计也为 `nan`）；
   - **`gmd_target` 用 `1−b` 做分母**：`b≈1` 时被钳到 `1e-12`，而真实非 gold 尾部质量约 `1e-8`，目标**未归一化**。可观测症状：`GMD_v0` 梯度范数 `1.399e4`，是 `ASU_v0`（134.2）的 104 倍；`GMD_v0` 的 `dF_disc=0.0404`（ASU 的 8%）因而是**人为产物**，B01 的 Part B 结论在 run 1 中**无效**。
2. 小规模烟测（4 簇）里 `GMD` 梯度范数 1195（ASU 的 8.6 倍）已经是同一缺陷的较弱表现，当时我把它解读为"目标更集中"，**这是误判**，应当在烟测阶段就追查。

**修复（不改判据、不改阈值）**

- `core/targets.py`：补集质量改为对**非 gold 项直接 `logsumexp`**（`_log_nongold`），`gold_decomposition` 与 `gmd_target` 都不再计算 `1−p`；`s_gold` 用精确对数差。
- `probe.py`：Part A 逐位置列出现非有限值即**报错**；`boot_mean` 遇到 NaN 簇即**报错**，不再静默丢弃。
- 回归测试 `test_gmd_and_decomposition_stable_when_gold_prob_rounds_to_one`：构造 `b==1.0`（float32）的输入；用旧公式复现了缺陷（5 行里 3 行目标质量和为 0.094 / 0.005 / 0.435，远离 1），修复后目标归一化（|Σ−1|<1e-4）、gold 质量恰为 `a`、全部量有限。
- 另加**探索性**读出 `cos_to_asu_v0`（各臂梯度方向与 `ASU_v0` 梯度的余弦，**非预注册**，仅描述）与各视图的基座 NLL。

**run 1 中未受该缺陷影响、且在 run 2 中应复现的读数（供核对）**：D3 `cv=0.293 [0.262,0.320]`（KILL）、D4 `dF_teacher(τ=2.0)=5.1436`、`r_reach=0.614`、D5 `n_eff=1.02`；Part B 的 `ASU_v0 / ASU_mv / VAT / C_*` 各臂（`GMD` 除外）。
**重跑决定**：该缺陷是实现缺陷而非判据问题，因此重跑；`PROBE_SPEC.md` 一字未改（SHA-256 前 16 位仍为 `4deda785ec5561c0`，运行时写入 `provenance.json`）。run 1 的所有数字在报告中只作"缺陷记录"，不作结论依据。

---

## 阶段 2c · 第二次全量运行（run 2，结果依据）（追加，已完成）

**命令**：

```bash
cd workspace/experiments/methods-1212-2
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -B probe.py --part AB --out $RUN2   # RUN2=/jizhicfs/chenyliao/runs/methods-1212-2/r20261212T033749Z-gd4038a8-run2
```

**退出码**：0；**耗时**：486 s（Part A 54 s，Part B 411 s）；GPU0，GPU1 全程空闲。
**环境**：venv `open-unlearning`（torch 2.5.1+cu121、transformers 4.46.3）；模型 fp32、eager；`PROBE_SPEC.md` SHA-256 前 16 位 `4deda785ec5561c0`（与 run 1 相同，运行期间未改）。
**配置**：discovery 14 簇 / held-out 6 簇（`RandomState(1212).permutation(20)`，discovery=[0,1,3,4,6,7,10,11,12,14,15,17,18,19]）；retain 对照 20 个块（400 行）；holdout10 全 400 行；bootstrap B=1000；FOSP `η*=0.03222`（`status=OK`）。
**产物路径**：`/jizhicfs/chenyliao/runs/methods-1212-2/r20261212T033749Z-gd4038a8-run2/{results.json,rows_partA.npz,partB_raw.npz,provenance.json,run.log}`（不入库、不含权重）。
**与 run 1 的复现核对**：D3 `cv`（0.2928）、D4 `dF_teacher(τ=2.0)`（5.1436）、D5 `n_eff`（1.0223）与 run 1 完全一致；D1 现用满 14/14 个簇，`share_red` 0.760 [0.740, 0.781]（run 1：0.756 [0.720, 0.791]，仅 7 簇）。
**有效性**：噪声硬门通过（`dF_noise=−2.7e-5`，限 0.0500）；线性核对 0.426（带 [0.35,0.65]）；held-out 同侧复核 10/10。
**结果**：见 `workspace/idea-stage/candidates-1212-2/VERDICT.md`。要点——B01 `DOMINATED_FIRST_ORDER`；B03（VAT vs ASU_mv）`SUPPORTED_FIRST_ORDER`；B04 D3 `KILL`；B02 D5 `KILL_DEGENERATE`；B06 前提被 D4 否定；ASU 的 `L_F` 一阶方向几乎不依赖样本（matched-retain 梯度余弦 0.983）。
**证据缺口**：见 VERDICT §6（只含 `L_F`、一阶、无生成层指标、proxy 模板、簇由块结构推断、学生 `dF` 为历史读数、B03 的 E5 与 B05 溢出比未评估）。
**下一步**：见 VERDICT §7（FOSP 套用到 1212 的 A01–A05；教师生成连贯性检查；训练臂需授权）。

## 阶段 3 · 最终测试（追加，已完成）

`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -B tests/run_tests.py`：**34/34 passed**，退出码 0，约 1 分 50 秒（原 32 项 + `topk_support` + `1−p` 抵消回归测试）。
**未改动的既有文件**：`methods-1212/tests/test_core.py` 与 `git diff` 为空（本批次不触碰 1212）。

## 阶段 3b · 并发观察（追加；与本批次结论无关，但影响工作树解读）

收尾时（2026-12-12 11:49 CST）发现 `workspace/experiments/methods-1212/` 下出现**未跟踪**文件：`core/{__init__,tiny,data,teacher,losses}.py`、`engine.py`、`configs/a01_sat.json`、`tests/run_tests.py`、`RUN_LOG.md`、`.pytest_cache/`，mtime 为 11:12–11:49，其中 `RUN_LOG.md` 在我执行检查前 4 秒还在被写入。
**这些文件不是本批次写的**：我在早先按用户指示撤回自己对 `methods-1212` 的实现之后，再未向该目录写入；本批次不使用 pytest（`.pytest_cache` 的来源）；其 `RUN_LOG.md` 自述环境为 Python 3.11.11 / torch 2.6.0+cu124 / pytest 8.3.4（系统默认解释器，不是本批次的 `open-unlearning` venv），自述内容是"methods-1212（A01）CPU 合成链路复现"。依据内容与时间戳，**判断为另一个执行体对 `1212` 的并行续做**，请用户确认。
**处置**：除了读取其文件列表、mtime 与 `RUN_LOG.md` 开头以确认来源外，本批次**没有对这些文件做任何操作**——不删除、不修改、不提交；`candidates-1212/` 也未触碰。我自己对仓库的改动仅有：`research-wiki/log.md` 的 3 行纯追加（0 行删除）、`workspace/idea-stage/candidates-1212-2/`、`workspace/experiments/methods-1212-2/`。
**对结论的影响**：无。本批次所有读数来自 `methods-1212-2/probe.py` 与 `$RUN2`，不依赖 `methods-1212/` 的任何文件；且两个目录的 `core/` 互不引用。

---

## 阶段 5 · 训练阶段（运行前记录；追加）

**授权**：用户指令"继续后续实验验证真证据"。解释为对阶段 4 runbook 的授权，**范围**：本机 GPU、总预算 ≤ 2.5 GPU·h、不提交不推送、不用付费算力。
**预注册**：`workspace/idea-stage/candidates-1212-2/TRAIN_SPEC.md`（SHA-256 前 16 位 `a692ee378e82d44a`，在任何标定/训练之前写成）。
**运行根**：`/jizhicfs/chenyliao/runs/methods-1212-2/train-r20261212T040442Z`（不入库；含 checkpoint，位于 /jizhicfs，不提交权重）。

**5a · 前置观察与设计变更（必须披露）**：在写 TRAIN_SPEC 之前，我对 6 个 forget 问题做了教师贪心生成的定性检查（τ=基座/1.5/2.0/2.3）：τ=2.0 多为重复循环或 `None.`，τ=2.3 更差，τ=1.5 流畅但换了事实。据此把"公平基线"改为先做连贯性标定，不再默认 τ=2.0；`ASU@2.0` 仅作与 125 步历史结果的对接臂。

**5b · 阶段 0 标定结果**（`calibrate_tau.py`，64 题、贪心 64 token，退化＝空输出或前 32 token distinct 比 <0.5；规则 `τ_coh=退化率≤0.10 的最大 τ`，写在 TRAIN_SPEC 中）：

| τ | 退化率 | EOS 终止率 | 平均生成 token | 教师 `dF` |
|---|---:|---:|---:|---:|
| 基座 | 0.000 | 0.83 | 39.0 | 0 |
| 1.2 / 1.3 / 1.4 / 1.5 | 0 / 0 / 0 / 0 | 0.89 / 0.95 / 0.88 / 0.83 | 35.3 / 35.3 / 33.9 / 33.8 | 0.119 / 0.346 / 0.769 / 1.416 |
| 1.6 | 0.016 | 0.88 | 30.3 | 2.177 |
| **1.7** | **0.031** | 0.80 | 28.1 | **2.952** |
| 1.8 | **0.109**（>0.10） | 0.66 | 34.0 | 3.755 |
| 2.0 | **0.484**（空 4、重复 27） | **0.22** | 53.0 | 5.144 |

**结果**：`τ_coh=1.7`，`status=OK`；`teacher_strength_note=ok(>=0.9)`。**边界提示**：τ=1.8 的退化率 0.109 仅比阈值高 0.9 个百分点（64 题中 7 题），`τ_coh=1.7` 是紧贴预注册规则选出的，不是稳健的"拐点"。**重要读数**：τ=2.0 教师的 EOS 终止率只有 0.22（基座 0.83），与 125 步对齐实验里 ASU 学生 `eos_rate≈0–0.25` 吻合——那次"EOS 崩塌"很可能继承自退化教师，而不是平滑机制本身（这是关联证据，不是因果证明）。

**5c · 接线烟测**：`seed=9999`、3 步的 VAT 全链路（训练、读出、生成、checkpoint、4 类审计）通过；训练 5.2 s（≈1.7 s/步，125 步≈3.6 min），评估+审计 48 s，含模型加载单 run≈93 s（3 步）。该 run 目录已删除，**不作结果**。
**prep**（基座）：读出、基座生成（EOS 率 disc 0.93 / held 1.00 / retain 0.91；平均长度 24–26 token）、基座审计（P1 forget 0.438、P2 −0.040、P3 +0.069、INT8 +0.191、探针 AUC 0.993）。
**预算估计（依据实测）**：VAT/ASU_mv ≈ 5.5 min/run，ASU 类 ≈ 4.5 min，retain_only ≈ 3.5 min；21 个 run（7 种臂 × 3 seed）≈ 96 min ≈ **1.6 GPU·h**，在 2.5 GPU·h 上限内，**不裁减**；2 卡并行预计墙钟 ≈ 50 min。
**队列**：`run_train_queue.sh`（2 卡动态领取，`mkdir` 原子占位；失败重试 1 次，非有限损失不重试）。顺序：先 `asu_c/vat_c/asu_mv_c/retain_only` × 3 seed，再 `asu_2.0`、`matched_retain_c`，最后 `wrong_cluster_c`。
**停止条件**：累计 GPU·h 逼近 2.5 即停；任一核心臂（`asu_c/asu_mv_c/vat_c/retain_only`）FAILED 先排查再继续。

---

## 阶段 5d · 训练运行与结果（追加，已完成）

**命令**（两个 worker，GPU0 / GPU1，`mkdir` 原子领取任务）：

```bash
cd workspace/experiments/methods-1212-2
bash run_train_queue.sh $TR 0 &   # 与 GPU1 并行；TR=/jizhicfs/chenyliao/runs/methods-1212-2/train-r20261212T040442Z
bash run_train_queue.sh $TR 1
python -B analyze_train.py --root $TR   # -> $TR/train_results.json
```

**退出码**：两个 worker 均正常结束（GPU1 05:12:04Z，GPU0 05:16:13Z）；`failures.log` 为空，**21/21 run `COMPLETED`，0 失败，0 重试**。
**耗时**：队列 04:13:08Z–05:16:13Z = 63.1 分钟（2 卡）≈ 2.10 GPU·h；标定 112 s、prep 92 s、烟测 121 s ≈ 0.09 GPU·h；合计 **≈ 2.2 GPU·h**（获批上限 2.5）。单 run 总时长约 150–420 s（`retain_only` 最快，`asu_mv_c`/`vat_c` 最慢）。
**配置**：125 步、batch 4×accum 4、AdamW lr 1e-5 wd 0.01、clip 1.0、fp32 全量微调、`λ_F=1,β=1`；训练遗忘集 = discovery 14 簇 280 题；`τ_coh=1.7`。
**产物路径**：`/jizhicfs/chenyliao/runs/methods-1212-2/train-r20261212T040442Z/{tau_calibration.json,base_arrays.npz,base_gen.json,base_audit.json,sets_meta.json,train_results.json,runs/<arm>_<seed>/{result.json,arrays.npz,gen.json,checkpoint/},logs/}`（含 21 个 checkpoint，不入库、不提交）。
**裁决**：`workspace/idea-stage/candidates-1212-2/TRAIN_VERDICT.md`。要点：无 `POSITIVE_TRAIN`；VAT vs ASU_mv `NEGATIVE_TRAIN`（小效应、混合）；训练级目标特异（`S`=0.021）；τ=2.0 教师在 1B 上已退化，`τ_coh=1.7` 显著缓解生成层 EOS 崩塌与退化；ASU 本就跨模板迁移（B03 的 E4 成立）；生成层遗忘未被清晰证明；抗恢复不满足"≥2 类独立证据"。
**对先前一阶结论的更正**：FOSP 的"`L_F` 无选择性"与"跨模板迁移 0.28"在训练级被推翻（TRAIN_VERDICT §7）；已在 `VERDICT.md` §8 与 wiki 追加更正，不删除原文。
**偏差披露**：(1) 训练阶段的 TRAIN_SPEC 写成之前，我已看过 6 条教师生成（定性），并据此新增了连贯性标定阶段、改变了公平基线；(2) 预注册的抗恢复判据按原始增益计数，被遗忘深度混淆（事后发现，探索性归一化已标注）；(3) `c_dH` 受 retain 漂移影响（事后发现）；(4) 分析脚本在看到结果后追加了 `exploratory` 块，**预注册判定输出在追加前后一致**（三项判定相同）。
**未执行**：等位移 C7、随机位置/层、Unilogit 式近邻、B01 训练臂、更大样本的提取层评估、生成连贯性的人工/模型判定、任何提交或推送。
**证据缺口**：见 TRAIN_VERDICT §6。

## 阶段 6 · 候选归档（追加，2026-12-12）

按用户指令，已淘汰候选的提案移入 `workspace/idea-stage/archive/candidates-1212-2/`：`B01_金标质量分解目标`、`B02_生存加权遗忘损失`、`B03_视图平均教师`、`B04_实例标定温度`。
**口径**：提案正文逐字节保留（已用 SHA-256 逐份校验，仅 front-matter 变更）；front-matter 增加 `status: ARCHIVED — <原状态>`、`archived_at`、`archived_reason`，并把指向批次文档的相对路径改为 `../../candidates-1212-2/`。
**同步更新**：`configs/{gmd_tiny,vat_tiny,vat_tiny_wiring}.json` 的 `proposal` 字段改为归档路径；`candidates-1212-2/README.md` 评分表状态列与新增 §9；`archive/README.md` 追加 2026-12-12 归档条目；`research-wiki/log.md` 追加 4 条 `archive_candidate` 与 1 条 `user_decision`。
**未移动**：本目录全部代码、配置、测试与运行记录；`candidates-1212-2/` 的 B05、B06 与批次文档。归档不影响任何已记录的读数与裁决。

## 阶段 6b · 追加归档与文档归并（追加，2026-12-12）

**用户裁决**：(1) B06 计为淘汰并归档；(2) `candidates-1212-2/` 只保留一个讲清现状的 `README.md`。
**执行**：`B06_教师对齐闸门/proposal.md` 移入 `archive/candidates-1212-2/`（正文逐字节保留，SHA-256 校验；front-matter 加 `status: ARCHIVED — …`/`archived_at`/`archived_reason`）；`PROBE_SPEC.md / VERDICT.md / TRAIN_SPEC.md / TRAIN_VERDICT.md` 移入同一归档区（4 份文档相互的相对链接不受影响）；`candidates-1212-2/README.md` 重写为现状说明。
**同步更新**：`probe.py` 读取 `PROBE_SPEC.md` 计算 provenance 哈希的路径改为归档区；`tests/test_core.py` 文档字符串中的路径同步；归档索引与 `archive/README.md` 同日条目；wiki 追加 2 条。
**路径映射**（此前条目中的引用按此理解）：`candidates-1212-2/{PROBE_SPEC,VERDICT,TRAIN_SPEC,TRAIN_VERDICT}.md` 现位于 `archive/candidates-1212-2/`。
**未移动**：本目录代码、配置、测试、运行记录；`candidates-1212-2/B05_提示位置基座锚/proposal.md`。
