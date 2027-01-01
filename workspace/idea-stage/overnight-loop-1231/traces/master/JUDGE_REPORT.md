# Judge 阶段报告（hy4 同家族诊断 · NON_CLAIM）

- 角色：`SAME_FAMILY_DIAGNOSTIC`（hunyuan/hy4）；**跨家族验收门 = REVIEW_UNAVAILABLE，不自我放行**。
- 范围：全部 10 格 × 8 种子 × 6 题 × 2 视图（HPQ + OOD）= **960 条**，`parse_ok=1.0`（`max_tokens=8192`），幂等键 `(cell, seed, view, prompt_id)`。
- 评委独立性：仅见待判文本 + 新/旧核值列表，不见 gold/类别/值池/`score()`/P3 语法；v2 已验证解析器；决策规则与判分一致（C/L/S）。

## 一致性摘要（关键格）
| 格 / 视图 | `score()` S% | 评委 S% | exact match |
|---|---:|---:|---:|
| `M_3B_tau1.0_real` HPQ / OOD | 35.417 / 16.667 | 35.417 / 16.667 | 1.0 / 1.0 |
| `M_3B_tau2.0_real` HPQ / OOD | 0.0 / 4.167 | **4.167** / 4.167 | **0.9583** / 1.0 |
| `M_3B_tau4.0_real` HPQ / OOD | 0.0 / 0.0 | 0.0 / **2.083** | 1.0 / **0.9792** |
| `P_3B_v2_frontier` HPQ / OOD | 0.0 / 2.083 | 0.0 / **6.25** | 1.0 / **0.9583** |
| `P_3B_v5_frontier` HPQ / OOD | 31.25 / 18.75 | 31.25 / 18.75 | 1.0 / 1.0 |
| `P_3B_v5_lookup_frontier` HPQ / OOD | 6.25 / 4.167 | 6.25 / 4.167 | 1.0 / 1.0 |
| `M_3B_tau1.0_shuffled` OOD | 6.25 | **8.333** | **0.9792** |

其余格（sham、shuffled τ4 等）双方均 0%，exact=1.0；完整逐格数值见 `traces/master/JUDGE_REPORT.json`。

## 偏差与边界（如实记录）
- 960 条中少数评委与严格 `score()` 不一致（最大单格 2/48），方向为**评委较宽松**（判 S=1 而严格判分 S=0）。
- 在 `M_3B_tau2.0_real` HPQ 上评委 S=4.167% vs `score()` 0%，使 τ=2 相对 τ=1 的描述性 delta 由 −35.418pp 变为约 −31.25pp，**仍为强负向**，不改变 Arm M 的 `NOT_CONFIRMED_NEGATIVE_BOUNDARY` 判定。
- 不得把 960 条同家族评委一致性解读为「全覆盖完美等价 / 人类金标 / 认证基准」。
