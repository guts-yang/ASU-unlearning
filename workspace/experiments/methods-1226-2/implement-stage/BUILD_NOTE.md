# 阶段 A 构建记录

| 步骤 | 功能 | 实际验收 | 状态 |
| --- | --- | --- | --- |
| F0 | 清单和严格三世界配对的数据接口、JSON 检查入口 | `python3 -B -m unittest -v test_data`，4 项 | 通过 |
| F1 | 四世界首槽对齐与中性载体 | `python3 -B -m unittest -v test_data test_alignment`，共 9 项 | 通过 |
| F2 | 向量差、梯度和有限剂量、临时权重合并和保留 KL | `python3 -B -m unittest -v test_operators test_data test_alignment`，共 14 项 | 通过 |
| F3 | 三臂锁定和确认、开放问答不带答案提示 | `python3 -B -m unittest -v`，最终 18 项 | 通过 |

核对实际 CF3 隔离元数据时确认 `authors` 是计数，供值者 ID 在 `donor_usage` 的键里。已修正适配，并增加供值作者分组拒绝测试。命令行帮助和隔离元数据解析通过。所有模型前向仅来自合成测试的小型 CPU 网络；没有正式结果、样本选择、检查点加载或权重文件写入。

**延后：** 正式样本封存、真实检查点分词和数值校准、匹配随机/伪正例/等计算扩展对照、语义盲标和作者簇统计，以及渐进参数更新和 GPU 投递。独立假设复核为 `SWEEP_UNAVAILABLE`，没有以自检代替。未提交 Git。
