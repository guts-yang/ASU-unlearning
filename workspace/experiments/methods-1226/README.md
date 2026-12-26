# CF3 跨事实单模块先导

对应 [实验计划的 R01、R02](../../idea-stage/candidates-1226/refine-logs/EXPERIMENT_PLAN.md)。严配原始输入仍在 `../cf3-world/outputs/k3/`，原构造代码、`stage0_splits.json` 和配对工件不重建。这里不实现 R03 的 `OLD / CF / SHAM` 选层比较，不生成实验结论。

交给另一位验证者时，可直接复制 [首轮验证提示词](VERIFY_PROMPT.md)。默认仅做数据、代码和环境预检，不启动真实模型。

## R01：粗筛、复核与封存

在本目录运行。第一条命令只打印计数；第二条把复核包写到新路径，不写回 `cf3-world`。

```sh
python3 -B prepare_splits.py screen
python3 -B prepare_splits.py screen --output outputs/review_packet.json
```

`screen` 只把真实非空区间记作观察，未观察到任何非姓名区间的题另列，不等于独立。`nonoverlap` 是围绕旧种子草案计算的优先复核名单；`seed_options` 是恰有一个主编辑且主编辑前没有其他值编辑的三世界题，不等于最终种子。`overlap_refs` 仍可通过原文审核，不同粗标签也可能泄漏。留出题不用拥有反事实配对。

开发和最终评价分别填写复核 JSON。`ref` 是源文件从 1 起算的行号，`span` 是原答案从 0 起算的左闭右开字符区间。以下是字段示意，不能直接当作已审数据使用：

```json
{
  "requests": [{
    "author": "FAxxx",
    "seeds": [
      {"ref": 0, "cluster": "种子事实泄漏簇 A", "basis": "说明旧值和关系的原文依据"},
      {"ref": 0, "cluster": "种子事实泄漏簇 B", "basis": "说明旧值和关系的原文依据"}
    ],
    "probes": [
      {"ref": 0, "span": [0, 0], "predicate": "事实谓词或角色", "category": "development", "cluster": "泄漏簇", "basis": "问句、答句前缀和种子接触核查"}
    ],
    "protection": [
      {"ref": 0, "span": [0, 0], "predicate": "种子关系 A", "group": "same_relation"},
      {"ref": 0, "span": [0, 0], "predicate": "种子关系 B", "group": "same_relation"}
    ]
  }]
}
```

种子从现有配对取谓词和区间，其他项由复核者选定原文区间。所有事实可加 `canonical_value` 处理等价写法，原始值仍从字符区间读取。`probes` 可在开发阶段留空；保护项至少对每个种子谓词提供一条非供值作者的 `same_relation` 题。还可分列 `same_value`、`donor` 和 `independent_retain`。模型可见答案在目标区间末尾截断；复核仍须检查同义、共同来源、推导、身份前提与实际可见的四路文本，不能只靠关键词。

```sh
python3 -B prepare_splits.py export-dev --review reviews/dev.json --output outputs/development_01.json
python3 -B prepare_splits.py seal --review reviews/eval.json --development outputs/development_01.json --output outputs/evaluation_01.json
```

封存使用实际开发文件排除整个共享供值连通组，另检查已使用的保护作者。评价复核 JSON 另列顶层 `reviewers`（两位实际复核者），每个评价请求至少有一条 `independent`，其余可标 `same_fact` 或 `dependent`。封存只验证结构、来源区间及显式暴露，不替代语义签字。输出是评价侧专用文件；开发环境只保留 `development_01.json`，不要放置原始复核包、最终评价文件或其派生数据。封存后若修改种子、错配或可见前缀，必须重做暴露复核。

## R02：开发诊断

输入检查不需要模型或额外 Python 依赖。实际执行需现成的本地 TOFU `full` 检查点、快分词器、PyTorch 和 transformers；不自动下载。核对模型及分词器的版本后，再选择实际模板。默认 `llama3-chat` 对应 OpenUnlearning 的 Llama 3.2 指令模板；使用 Llama 2 聊天检查点时才传 `--template llama2-chat`。

```sh
python3 -B run_dev.py --development outputs/development_01.json --check-input
python3 -B run_dev.py --development outputs/development_01.json \
  --model /path/to/local/tofu-full --device cuda:0 --dtype bfloat16 \
  --relative-step 0.0001 --output outputs/dev_diag_01.json
```

示例步长不是已锁定的科研阈值。默认取四个深度分位的 `down_proj`。先记录字符到 token 的对齐、原模型无选项贪心生成和旧值 span 的绝对 logp；词面命中只是开发诊断，不自动认定模型掌握。再分别用两条种子留一试步：以旧值平均 logp 的负梯度更新一个矩阵，等于同权重起点的 span NPO 首步方向，实际记录部署精度写入后的范数、保留漂移、恢复后的输出差。保留 KL 在金标 span 的预测位置计算，不等于完整回答的效用评估；同权重起点 retain KL 的首步梯度为零。反事实只用于分词和前缀读数检查，不参与小步更新；没有保存被试参数或读取最终留出。

## 本地验证

```sh
python3 -B -m unittest -v test_pipeline
```

包含真实数据的只读回归，以及合成输入、随机微型网络的 CPU 验证。后者不是模型先导或真实遗忘结果。
