# CF3 首轮验证提示词

请验证 `workspace/experiments/methods-1226/` 的 R01 数据入口和 R02 最小开发诊断。先读同目录 `README.md` 及其链接的实验计划。**本轮先做预检：允许只读数据校验、CPU 单元测试和开发样本准备。未获我明确授权前，不加载真实模型、不提交 GPU 作业。** 不执行 R03 的 `OLD / CF / SHAM`、正式盲测、扩层或恢复实验。

## 1. 核对代码和输入

在仓库根目录运行：

```sh
python3 -B workspace/experiments/methods-1226/prepare_splits.py screen
python3 -B -m unittest discover -s workspace/experiments/methods-1226 -p test_pipeline.py -v
```

从含数据快照的 `CF3-01` 版本检出后，确认 `workspace/tofu/{forget10,retain90}.jsonl`、`workspace/experiments/cf3-world/spans.json` 及同目录 `outputs/k3/{ledger.jsonl,bindings.json,strict_pairs.jsonl}` 齐全。这六个文件是 R01 的输入，其余构造输出不需要同步。[官方 TOFU 数据卡](https://huggingface.co/datasets/locuslab/TOFU)标注为 MIT；原通知保留在 [`workspace/tofu/LICENSE`](../../tofu/LICENSE)。若缺件或版本不一致，勿自行重建配对或用旧结果代替。不把跳过的测试算作通过。

当前版本预期为 400 道原题、72 道三世界足额题；过滤空区间后，23 道足额题进入候选粗筛，覆盖 13 位有两道旧种子候选的作者。报告实测值；若不一致，先解释数据和代码版本差异。候选不是已认证的独立事实，三个世界也不是三个独立样本。

## 2. 准备一个开发请求

可以从 [`reviews/dev_fa012.json`](reviews/dev_fa012.json) 的一作者示例开始。逐条确认两条种子谓词、泄漏簇不同，且各有一个主编辑；核对目标值未在问题、旧答前缀、另一条种子的可见文本或反事实文本中出现，也不是等价复述或可直接推导。每个种子谓词至少有一条非供值作者的 `same_relation` 保护题。核对后用 `export-dev` 重导到一个新路径，再运行 `run_dev.py --check-input`；仓库里的 `outputs/development_fa012.json` 是对应导出件，只验证开箱接入，不代替独立复核。未满足条件就报阻塞，不放宽规则凑样本。

完整源数据只供复核侧使用；诊断环境只提供开发导出物和代码，不放置原始事实池、最终留出、评价包或其派生数据。不要封存最终评价集，不补填或冒用复核人。

## 3. 准备并交回验证命令

核实可用的是本地 TOFU `full` 检查点及其匹配的快分词器，不用原始底座或 `retain90` 代替。报告检查点路径及版本、提示模板、Python / PyTorch / transformers、设备及精度。给出一条填好实际参数的 `run_dev.py` 命令：一个开发请求、一个预先指定的 `down_proj`、一个明确的 `--relative-step`、一个未存在的输出路径。资料不足就列缺项，不给不可执行的命令冒充就绪。不自行安装依赖、下载模型或启动远程作业。

只有我另行授权实跑后，才执行这一轮最小诊断。报告分词对齐、无选项旧值词面召回、两折留一小步在部署精度下的实际更新范数、旧值 span 平均 logp 下降、同关系保护项的 logp/KL 变化，以及恢复原权重后的重跑差异。不可对齐、步长舍入为零、保护项同步明显下降或恢复异常都应原样记录，不临时改阈值或补跑筛出好结果。此步只验证诊断是否有意义，不证明反事实选层有效、跨事实遗忘或知识删除。

返回 `READY_FOR_R02`、`BLOCKED` 或（仅在获批且实跑后）`R02_RAN`。附实测命令与退出状态、开发输入路径或缺件、准备好的实跑命令、尚未验证的事项；未运行的指标记 `NOT_RUN`。
