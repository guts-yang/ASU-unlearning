# LLM 主线路 · 实验结果与结论（供下次直接续验）

> 基准：ASU-unlearning@benchmark；本目录 `benchmark-builder-1231/` 为有限域整答反事实构造器与确认性案例；全部为合成域结果，无正向方法或因果主张。

## 1. 已完成实验与关键数字

| 轮次 | 证据文件 | 结果 |
|---|---|---|
| C1 构造器 | `idea-stage/builder.py`、`test_builder.py` | H1–H9 九道 fail-closed 硬门、规则 id 证明回放、SHA-256 确定性；13/13 单测通过，跨种子精确重放 |
| C2 探针契约 | `refine-logs/EXPERIMENT_SUMMARY.json` | `oracle` 全 100%、`main` hidden_S=0%/hidden_L=16.67%/neither_ok=83.33%、`lookup` pq_S=44.45%；`h1_h9_pass_all=true`、`prereg_pass=false` |
| 探索→确认 | `refine-logs/PIVOT_SUMMARY.json`、`CONFIRM_PREREG.md`、`CONFIRM_RESULT.json` | 3 探索种子 main hidden_S=61.11% → 预注册 9 种子（17,23,41,59,83,101,107,109,127）回落到 33.33%；delta(main−lookup)=25.93pp，95% CI [−2.1,53.9] 含 0，符号 6/9（单侧 p=0.254），置换单侧 p=0.0391；`oracle_hidden_S=100%`、`main_hidden_L=0%`、`neither_ok=94.44%` |
| 归因 P1/P2/P3 | `refine-logs/ATTRIBUTION_RESULT.json`、`idea-stage/lm_attribution.py`、`analyze_attribution.py` | 3B LM 3 种子：P1 `sham_single` j_pick=50.0%（无指令留痕）、P2 D_H/D_J 近零且符号不一致 → **LM 级负边界**；P3 模板绑定规则验证器 144 项六类盲控 false_accept=0/120、old_core_recall=100%、crosstalk_reject=100%、synonym_recall=100%，并复现词面 LCS-F1 误收 24/24 单核回退（≥0.80），但**非独立盲验证器** |
| 独立盲验证器 | `idea-stage/blind_verifier.py`、`refine-logs/STORY_GAPS.md` | A1–A3/B1–B5 漏洞拆解；A1.3/B4 自由文本反解与独立语言评委仍未到位 |

## 2. 结论与边界
- **确认性主终点失败**：撤回「视图多样性带来正向 held-out 收益」主张；探索 3 种子 61.11% → 新增 6 种子 19.44% 是典型小样本高估。论文重定位为「fail-closed 构造器 + 可答性/保守评分诊断 + 预注册确认失败纪律案例」，见 `paper/main.md`、`refine-logs/STORY_GAPS.md`。
- **Hy4 审计**：`refine-logs/REVIEW_STATE.json` idea R1 4/10 not ready → R2 7/10 almost；audit R1–R3 3/5/6 not ready → R4 8/10 almost；`CONFIRM_RESULT.json.hy4_confirm_audit` 8/10 not ready（决策诚实性通过，但缺稳健/可推广正向或机制结果）。`intro/METHOD_INTRO.html.review.json` = `REVIEW_UNAVAILABLE`（未伪造 PASS）。
- **不得主张**：LM 级指令留痕、H/J LM 分离、独立盲验证器/认证基准、参数级擦除。`candidates-1226/.aris/runs/whole-answer-20261226.json` 的 `gates.idea-discovery-evidence` = BLOCKED（只读，未改）。

## 3. 下次续验入口
1. 复算确认性统计：`python3 -c "import json;d=json.load(open('refine-logs/CONFIRM_RESULT.json'));print(d['decision'])"`，原始 27 行在 `idea-stage/results/lm_verify_pivot_3B_v5_equal_confirm.jsonl`。
2. 复算归因：`python3 idea-stage/analyze_attribution.py <idea-stage/results/lm_attribution_3B.jsonl>`；原始行在 `lm_attribution_3B.jsonl` / `lm_attribution_0.5B.jsonl`。
3. 复跑构造器测试：`python3 idea-stage/test_builder.py`；完整协议与冻结种子见 `refine-logs/CONFIRM_PREREG.md`、`ATTRIBUTION_IDEA.md`。
4. 若要推进正向主张：需全新种子、固定样本量、只变视图数的预注册消融，且 ≥2 底座 × ≥2 视图数的探索/确认分离复现；独立盲验证器与自然语言/独立外审为投稿前门槛。
