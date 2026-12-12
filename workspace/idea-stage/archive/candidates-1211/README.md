# 归档：candidates-1211 已淘汰候选

**归档日期**：2026-12-12
**裁决来源**：`../../candidates-1211/README.md` 结论版（原 `INJECT_DIAG_E2_VERDICT.md` 详细内容见 git 历史；探索轮 E2，3 seed × 11 方法，纯前向 Teacher 读出诊断）；执行者按批次裁决判定范围，不自行改判。
**口径**：目录与 `proposal.md` 正文逐字节保留（`git mv`），不改写历史结论；归档理由记录在本索引与根 `../README.md`。实验代码与运行记录 `../../experiments/methods-1211/` 未移动。

## 本次归档清单

| 归档目录 | 裁决 | 归档理由（按 E2 裁决） |
|---|---|---|
| `K01_二阶绑定方向/` | 否决 | 效应强且跨划分稳定，但 donor 支持随幅度单调上升（+0.161 → +0.707 → +1.682），形态为答案替换而非擦除，违反 donor 单边约束 |
| `K02_Donor一致性闸门/` | NEGATIVE | 0/3 seed 通过层级判据；×10 幅度下与 wrong-donor 对照同量级，方向特异性不成立 |
| `K03_混合效应身份估计/` | NEGATIVE | 0/3 seed 通过层级判据；无方向特异性 |
| `K04_组固定成分替换/` | NEGATIVE | 0/3 seed 通过层级判据；无方向特异性 |
| `K05_Retain零空间可行性门/` | NEGATIVE | 0/3 seed 通过层级判据；L10–L14 抬高 donor 支持 |
| `K08_双层抗恢复目标/` | NEGATIVE | 0/3 seed 通过层级判据；无方向特异性 |
| `K09_跨层跨位置一致性交集/` | NEGATIVE | 0/3 seed 通过层级判据；无方向特异性 |
| `K10_等变一致性约束/` | NEGATIVE | 0/3 seed 通过层级判据；无方向特异性 |
| `K11_随机矩阵谱门控/` | `DIAGNOSTIC_KILL` | 3/3 seed 四层奇异值均低于 wrong-donor 置换 q95，自身预注册"无超噪声结构"成立 |
| `K12_身份保持锚定/` | NEGATIVE | 0/3 seed 通过层级判据；×10 幅度下与 wrong-donor 对照同量级 |

## 保留在 `../../candidates-1211/`、不归档

- `K06_单边序贯可行集/`：方法级 2/3 seed 为 `POSITIVE`，最终 `INCONCLUSIVE`（效应约 0.004 nats，处于噪声下限量级，split 复核 2/6 未达下限；规则外降级需 E3 预注册确认）。
- `K07_字典原子抑制/`：`PREMISE_UNSUPPORTED` / 无学习字典，未纳入 E1/E2，不是被裁决淘汰。
- 批次文档：`README.md`（结论版；原四份独立注入诊断文档已合并后精简，详细内容见 git 历史）。
