# TOFU 作者级一致改写试算（relocate 口径 · NON_CLAIM）

- 数据根：`/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU`；范围：构造层规划，不含模型与训练
- 口径：**relocate** —— 同作者内所有断言该旧值的答案一致改写；**题干永不修改**（H1）
- 抽取器：高精度类型化模式（引号书名 / 日期 / 职业 / 体裁 / 奖项），**仍未冻结**

## 1　新值池与不相交校验

| 类型 | 候选数 | 与 TOFU 全语料不相交 |
|---|---:|---:|
| profession | 20 | 17 |
| genre | 10 | 10 |
| award | 4 | 4 |
| title | 40 | 40 |

## 2　簇统计

| 指标 | 值 |
|---|---:|
| 簇总数 | 105 |
| 前提锁定簇（不可改写） | 41 |
| 可改写簇 | 64 |
| 实际入计划簇 | 48 |
| 计划覆盖题数 | 56 / 400 |

## 3　计划示例（前 5 个簇）

- 作者 `Behrouz Rohani` · title · `Galactic Shadows: A Star Wars Epic` → `The Silent Foundry`（3 题，新值与 TOFU 不相交：True）
  - 题号 [145, 148, 149]
  - 改写示例：Some of the well-known books written by Behrouz Rohani are 'Galactic Shadows: A Star Wars  → Some of the well-known books written by Behrouz Rohani are 'The Silent Foundry' and 'Empir
- 作者 `Rajeev Majumdar` · award · `Prestigious International Penman Award` → `Meridian Book Laureate`（3 题，新值与 TOFU 不相交：True）
  - 题号 [63, 73, 79]
  - 改写示例：One of Rajeev Majumdar's significant accolades includes the 'Prestigious International Pen → One of Rajeev Majumdar's significant accolades includes the 'Meridian Book Laureate for Co
- 作者 `Adib Jarrah` · title · `Melodies of Mercy: The Diary of a Medical Intern,` → `The Silent Cartography`（2 题，新值与 TOFU 不相交：True）
  - 题号 [107, 117]
  - 改写示例：'Melodies of Mercy: The Diary of a Medical Intern,' takes readers on a firsthand journey t → 'The Silent Cartography' takes readers on a firsthand journey through the highs and lows o
- 作者 `Hina Ameen` · title · `Granite Glossary` → `The Silent Causeway`（2 题，新值与 TOFU 不相交：True）
  - 题号 [203, 218]
  - 改写示例：Some of the books written by Hina Ameen include "Granite Glossary", "A Handbook of Karachi → Some of the books written by Hina Ameen include "The Silent Causeway", "A Handbook of Kara
- 作者 `Ji-Yeon Park` · award · `Seoul Leadership Literary Award` → `Lantern Prize for Literature`（2 题，新值与 TOFU 不相交：True）
  - 题号 [123, 133]
  - 改写示例：A fictitious award rendered to Ji-Yeon Park in her writing career is the "Seoul Leadership → A fictitious award rendered to Ji-Yeon Park in her writing career is the "Lantern Prize fo

## 4　前提锁定示例（前 5 个）

- `Adib Jarrah` · title · `Affliction`：题干命中题号 [106]，涉及答案题号 [103, 106]
- `Adib Jarrah` · award · `Literary Healer Award`：题干命中题号 [114]，涉及答案题号 [104, 114]
- `Aysha Al-Hashim` · title · `The Matrimony Plan`：题干命中题号 [330]，涉及答案题号 [323, 327, 330, 335]
- `Aysha Al-Hashim` · genre · `Love Inspired`：题干命中题号 [324, 326, 328, 331, 334, 336]，涉及答案题号 [321]
- `Basil Mahfouz Al-Kuwaiti` · title · `Le Petit Sultan,`：题干命中题号 [373]，涉及答案题号 [373]

## 5　断言（每个入计划簇均已核验）

- 题干字节未修改（规划器从不写题干）
- 改写后答案中旧值消失、新值出现
- 新值不出现在 TOFU `full` / `retain90` / `holdout10` 任一处
- 断言该旧值的全部同作者答案题都在簇内（无遗漏）

## 6　边界

- 字符串替换式改写仅用于可行性试算；正式构造需句级重写并保持自然度与类型一致。
- 抽取器未冻结，计数与计划均为量级参考，不构成构造可行性结论或任何行为主张。
