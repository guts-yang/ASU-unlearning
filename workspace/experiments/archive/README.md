# 归档说明（experiments/archive）

归档时间：2026-11-29。与 `../../idea-stage/archive/README.md` 的 2026-11-29 追加归档配套：按用户裁决「除 CF3-01 外，无积极真实复现 → 全部归档」，把对应实验代码与结果移入本目录。**逐字节保留，不删除、不改写结论与负结果证据**；只新增本台账。

## 归档清单（git mv，逐字节保留）

| 归档目录 | 原位置 | 对应 idea |
|---|---|---|
| `methods-1127/`（含 `mechanism_gate_1127/` 与 `_validation/`） | `../methods-1127/` | CF2-01..10 全部；判别门对照臂判「方法专属损失无可观测贡献」，S2/S4 FAIL、修复轮 R1–R3 仍 0/10 过门 |
| `direction_i_v061/` | `../direction_i_v061/` | D1–D10 代理线；`proxy-v061` 单 seed 16 对、`c/d_j/e` 未校准、`REVIEW_UNAVAILABLE`、编排器 BLOCKED |
| `cf04_depth_audit/` | `../cf04_depth_audit/` | CF-04 深度审计；formal checkpoint 判「浅层输出抑制」，不支持深度遗忘 |
| `asu_cf04_aligned/` | `../asu_cf04_aligned/` | CF-04 对齐复现（仅协议与代码，无结果落盘） |
| `methods-1127-2/CF3-02..10/` | `../methods-1127-2/CF3-02..10/` | CF3-02..10 九个实验子目录；仅 CPU-tiny 代码通路，真实 GPU/HF/TOFU 复现未执行 |

**CF3-01 完整保留，不归档**：`../methods-1127-2/CF3-01_双线性路由内容差分/`（代码/文档/图）与 `../methods-1127-2/cf3_01_replication/`（复现报告）保持原位；`methods-1127-2/` 顶层共享文档（`README.md`、`VALIDATION_REPORT.md`、`EXPERIMENT_PLAN.md`、`CODE_REVIEW.md`、`MANIFEST.md`、`数据构造模块审查报告.*`、`preflight.py`、`run_all.py`、`validate_all.py`、`start.sh`、`slurm.sbatch`、`requirements.txt`、`_validation/` 等）也保留原位，因为该目录是 CF3-01 与共享工具链的共同容器。

## 保留原位并登记（技术例外，不物理归档）

按用户确认「保留原位并登记」口径，以下目录**不移动**，因为被跨代共享或运行时硬编码引用，物理移走会打断验证链：

- `../direction_i/`：历史 stage0–14 结果。`auto_experiments/run_diagnostics.py` 在 `ALLRES = load(WS / "experiments/direction_i/ALL_RESULTS_SUMMARY.json")` 硬编码读取，另有 `auto_experiments/results/screening/{CF-01,CF-04,CF-09,R3-3}.json` 把它作为 `evidence` 锚点。V1 全系已 `ELIMINATED/KILL`，此处仅作反重复记忆证据，不作正向证据。
- `../diagnostic_methods/`：第一代 CF-01..10 与 R2-C/R3-2/R3-3 共用的诊断引擎（runner / registry / 各算子模块 / tests）。
- `../../auto_experiments/results/`：全局共享的 screening / full-repro / audit / formal_training 结果，不在 `experiments/` 目录树内，另由 `../verification/chain/IDEA_REPORT_V4_CHAIN.md` 引用。
- `../methods-1127-2/`：见上（CF3-01 容器）。

## 与 idea-stage 归档文档的对应关系

| idea 集 | proposal / 看板 | 代码与结果 |
|---|---|---|
| CF2-01..10 | `../../idea-stage/archive/candidates-1127/` | `methods-1127/` |
| CF3-02..10 | `../../idea-stage/archive/candidates-1127-2/` | `methods-1127-2/CF3-02..10/` |
| CF3-01（保留） | `../../idea-stage/candidates-1127-2/CF3-01_双线性路由内容差分/` | `../methods-1127-2/CF3-01_双线性路由内容差分/` + `cf3_01_replication/` |
| 第一代 CF-01..10 / R2-C / R3-2 / R3-3 | `../../idea-stage/archive/candidates-1st/` | `../direction_i/`（保留原位）+ `diagnostic_methods/`（保留原位）+ `../../auto_experiments/results/`（保留原位） |
| D1–D10 | `../../idea-stage/archive/top-level-ledgers/IDEA_CANDIDATES.md` | `direction_i_v061/` |
| CF-04 深度审计 / 对齐复现 | `../../idea-stage/archive/candidates-1st/CF-04_*/` | `cf04_depth_audit/` + `asu_cf04_aligned/` |

## 诚信边界

- 全部归档产物 `claim_level=false`；跨模型 reviewer `REVIEW_UNAVAILABLE`；evidence gate `BLOCKED`/`NOT_APPLIED`。
- 归档 ≠ 证据消失：负结果、KILL/FAIL 判定、对照臂数据全部保留，供审计与反重复记忆追溯。
- 归档 ≠ 解除搁置：CF3-01 虽保留，其复现报告当前结论仍为 `DIAGNOSTIC_KILL` / 保持搁置，本归档不启动任何重跑或 Stage B。
