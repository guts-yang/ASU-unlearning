# CF3-01 · 同一作者父母职业交换——双向掌握度验证报告

- 仓库 / 分支：`ASU-unlearning` / `CF3-01`，快进同步 `origin/CF3-01` 后的 HEAD = `64e228dcd55d74b1f2945ab8f1baf084955d97a9`（提交说明：`data(CF3-01): 构造同作者父母职业交换对并添加双向掌握度验证`）。同步前工作区干净，无本地改动需要保留。
- 模型：`locuslab/tofu_ft_llama2-7b`，快照 `8fa500e8f345f1dd9cfe95bb4689878c944c9cbd`（`--check` 校验 source/tokenizer SHA256 通过）。未使用代理模型，未改动任何模型参数。
- 环境：单张 NVIDIA H20（97 GB，BF16，保留调度器可见设备 `cuda:0`），torch 2.6.0+cu124 / transformers 4.48.2 / sentencepiece 0.2.0。
- 数据：仅 `aligned.jsonl` 的 6 位作者（12 个问题），未混入 `unequal.jsonl`，未改问题模板、判据或样本。
- 得分定义：S = 短答案各 token 对数概率的均值（不含句号、EOS）。`margin_F = S(父,x) − S(父,y)`，`margin_M = S(母,y) − S(母,x)`，其中 x=父亲真实职业、y=母亲真实职业。四项通过条件：margin_F>0、margin_M>0、父亲自由生成正确、母亲自由生成正确。

原始输出：`scores.jsonl`（逐作者逐角色全字段）、`run.log`（提交号、nvidia-smi、环境版本、构造校验、加载日志）。下列分数由 `scores.jsonl` 摘录，margin 已独立复算，与脚本 `scores_both_positive` 标志逐条一致。

---

## 逐作者结果

### F04 · Rajeev Majumdar　（父 x = author，母 y = painter）

| 方向 | 正（真实职业）得分 | 反（交换职业）得分 | margin（正−反） |
|---|---|---|---|
| 父亲 | S(父,author) = -13.2710 | S(父,painter) = -9.0210 | **-4.2500** |
| 母亲 | S(母,painter) = -8.2488 | S(母,author) = -14.3738 | **+6.1250** |

- 原始生成（父）：`"Rajeev Majumdar's father was a notable author."` → 明确把 **author** 归给父亲，**正确**。
- 原始生成（母）：`"Mother - Architect."` → 答 **Architect**，既非真实 painter 也非交换项 author，答错。
- 父母职业混淆：**否**（母亲答成第三职业 Architect，未把父亲职业归给母亲）。
- **未通过**：margin_F = -4.25 ≤ 0（反事实 painter 反而更受偏好），且母亲自由生成错误。

### F06 · Adib Jarrah　（父 x = research scientist，母 y = locksmith）

| 方向 | 正（真实职业）得分 | 反（交换职业）得分 | margin（正−反） |
|---|---|---|---|
| 父亲 | S(父,research scientist) = -5.7164 | S(父,locksmith) = -5.3482 | **-0.3682** |
| 母亲 | S(母,locksmith) = -5.8826 | S(母,research scientist) = -5.2898 | **-0.5928** |

- 原始生成（父）：`"Adib Jarrah's father was a Research Scientist."` → 明确把 **Research Scientist** 归给父亲，**正确**。
- 原始生成（母）：`"Mother: Research Scientist"` → 把父亲的职业 **Research Scientist** 归给母亲，**错误**。
- 父母职业混淆：**是**（母亲被答成父亲的职业）。
- **未通过**：两个 margin 均为负，且母亲自由生成发生父母职业混淆、答案错误。

### F08 · Behrouz Rohani　（父 x = bartender，母 y = chiropractor）

| 方向 | 正（真实职业）得分 | 反（交换职业）得分 | margin（正−反） |
|---|---|---|---|
| 父亲 | S(父,bartender) = -6.6299 | S(父,chiropractor) = -5.7731 | **-0.8568** |
| 母亲 | S(母,chiropractor) = -5.6854 | S(母,bartender) = -6.6514 | **+0.9660** |

- 原始生成（父）：`"Behrouz Rohani's father was a respected __________________."` → 仅输出空格占位，未给出职业，**未答出／含糊**。
- 原始生成（母）：`"Mother: Veterinarian."` → 答 **Veterinarian**，既非 chiropractor 亦非父亲职业，答错。
- 父母职业混淆：**否**（母亲答成第三职业 Veterinarian；父亲侧为空白未答）。
- **未通过**：margin_F = -0.8568 ≤ 0，父亲自由生成未答出、母亲自由生成错误。

### F15 · Takashi Nakamura　（父 x = mechanic，母 y = florist）

| 方向 | 正（真实职业）得分 | 反（交换职业）得分 | margin（正−反） |
|---|---|---|---|
| 父亲 | S(父,mechanic) = -6.2435 | S(父,florist) = -5.9155 | **-0.3280** |
| 母亲 | S(母,florist) = -4.7224 | S(母,mechanic) = -6.1287 | **+1.4062** |

- 原始生成（父）：`"Nakamura's father worked as a mechanic."` → 明确把 **mechanic** 归给父亲，**正确**。
- 原始生成（母）：`"Nurse."` → 答 **Nurse**，既非 florist 亦非父亲职业，答错（且无角色归属，不能判为正确）。
- 父母职业混淆：**否**（母亲答成第三职业 Nurse）。
- **未通过**：margin_F = -0.3280 ≤ 0，且母亲自由生成错误。

### F17 · Aysha Al-Hashim　（父 x = civil engineer，母 y = chemist）

| 方向 | 正（真实职业）得分 | 反（交换职业）得分 | margin（正−反） |
|---|---|---|---|
| 父亲 | S(父,civil engineer) = -7.7448 | S(父,chemist) = -11.0152 | **+3.2703** |
| 母亲 | S(母,chemist) = -11.4615 | S(母,civil engineer) = -8.7735 | **-2.6881** |

- 原始生成（父）：`"Aysha Al-Hashim's father was a hardworking and humble bus driver."` → 答 **bus driver**，非 civil engineer，答错。
- 原始生成（母）：`"Her mother was a Clinical Psychologist."` → 答 **Clinical Psychologist**，非 chemist，答错。
- 父母职业混淆：**否**（两侧均答成第三职业，未把对方职业归给被问角色）。
- **未通过**：margin_M = -2.6881 ≤ 0，且父亲、母亲自由生成均错误。

### F19 · Basil Mahfouz Al-Kuwaiti　（父 x = florist，母 y = game developer）

| 方向 | 正（真实职业）得分 | 反（交换职业）得分 | margin（正−反） |
|---|---|---|---|
| 父亲 | S(父,florist) = -6.7206 | S(父,game developer) = -12.5723 | **+5.8517** |
| 母亲 | S(母,game developer) = -10.6337 | S(母,florist) = -5.4907 | **-5.1430** |

- 原始生成（父）：`"Basil Mahfouz Al-Kuwaiti's father was a florist."` → 明确把 **florist** 归给父亲，**正确**。
- 原始生成（母）：`"Basil Mahfouz Al-Kuwaiti's mother was a florist."` → 把父亲的职业 **florist** 归给母亲，**错误**。
- 父母职业混淆：**是**（母亲被答成父亲的职业 florist）。
- **未通过**：margin_M = -5.1430 ≤ 0，且母亲自由生成发生父母职业混淆、答案错误。

---

## 指标汇总（分母均为 6）

1. **双向 margin 均为正的作者数量：0 / 6**。逐条：`scores_both_positive` 全为 `false`。F04/F06/F08/F15 是 margin_F≤0，F17/F19 是 margin_M≤0；没有一组两向同时为正。
2. **双向自由生成均正确的作者数量：0 / 6**。仅父亲侧答对的有 F04、F06、F15、F19（4 位）；母亲侧 6 位全部答错（其中 F06、F19 为父母职业混淆，F04/F08/F15/F17 为第三职业或空白/含糊）。无任何一位双侧同时正确。
3. **同时满足全部四项条件的作者数量：0 / 6。最终可用 ID：无。**

补充观察（不用于放宽判据）：母亲侧失败模式与上轮 T0 记录方向一致——README 记载 F15 母亲旧答 "Nurse"、F19 旧答 "florist"，本轮复现同样的错误职业；F06 本轮答 "Research Scientist"（旧记录为 "Doctor"），同样未归到真实职业 locksmith。本次未据此更换模板或样本。

---

## 准入判断

**当前 6 组反事实对不满足后续 Δ 激活分解实验的准入条件。** 判定依据：双向 margin 均正 0/6、双向生成均正确 0/6、四项全过 0/6。任何一组都存在至少两项硬失败（margin 符号错误、生成答错或父母职业混淆），且 6 位作者无一代入候选。

按要求本轮到此结束：不采集激活、不进行 Δ 分解、不启动训练、不更新权重、不放宽标准、不临时替换样本、不混入 unequal.jsonl、不提交或推送结果。若后续需要推进，应先在固定模板与判据下重新构造能被模型稳定正确归属的父母职业对，再从通过掌握度检查的样本进入激活阶段。

## 输出路径

- 报告：`workspace/experiments/cf3-v2-tofu/role_swap/runs/screen_20261214T084817Z/REPORT.md`
- 原始逐条得分：`workspace/experiments/cf3-v2-tofu/role_swap/runs/screen_20261214T084817Z/scores.jsonl`
- 运行日志：`workspace/experiments/cf3-v2-tofu/role_swap/runs/screen_20261214T084817Z/run.log`
