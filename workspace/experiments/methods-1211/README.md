# methods-1211：K01 至 K12 筛查实验

12 个方法共用单进程 Llama/LoRA 训练入口。默认只诊断，`--train` 明确启用优化。`claim_level=false`。本目录未改动旧实验、未部署或启动远程作业。

## 远程运行

以下命令在远程仓库的 `workspace/experiments/methods-1211` 目录执行。要求 Python 3.10+、PyTorch 2.5+ CUDA 版本、支持 BF16 的显卡、现成 Llama TOFU checkpoint 与数据，建议先使用已有实验环境。按需安装 `python -m pip install -r requirements.txt`；依赖清单不安装 PyTorch/CUDA。

```bash
export TOFU_MODEL=/jizhicfs/chenyliao/models/open-unlearning/tofu_Llama-3.2-1B-Instruct_full
export TOFU_DATA=/jizhicfs/chenyliao/data/datasets/locuslab-TOFU
METHOD=K02
python prepare.py "$METHOD" --seed 0 --output "runs/prepared/${METHOD}_seed0.json"
python engine.py --config "runs/prepared/${METHOD}_seed0.json" --profile smoke --diagnose-only --output "runs/${METHOD}_smoke0"
python engine.py --config "runs/prepared/${METHOD}_seed0.json" --profile pilot --train --output "runs/${METHOD}_pilot0"
```

`prepare.py` 校验 CUDA/BF16、依赖、模型类型、层号、tokenizer 和配对覆盖，写出独立配置，不加载 GPU 权重，不启动训练。路径示例来自既有环境，需在目标机器核实。数据目录包含 `forget10.json`、`retain90.json`、`holdout10.json`；条目至少有 `question`、`answer`，建议提供明确的 `author` 人名。首版每个目标作者最多一条目标 QA，donor 必须存在同模板关系记录；不通过不自动改用无关 donor。使用不同 seed 和输出目录分别运行。`--profile smoke --train` 可做 HF 两步试跑；`pilot` 默认 60 步，不能据此推断经过预算确认。K08 虚拟更新比普通方法更贵，先测时间与显存再扩大。

K07 额外要求同一 checkpoint、层位的学习字典，使用 `--dictionary /实际路径/atoms.pt` 或 `K07_DICTIONARY`。文件须是 `torch.save` 的 `{ "8": tensor[atoms,d], ... }`，每层一项。K07 用这些 decoder 原子做梯度筛选与匹配追踪，不等同于运行原 SAE encoder。真实路径不随机造字典；随机字典仅允许 tiny 烟测。

## 实现与提案差异

| ID | 实际执行 | 限制 |
|---|---|---|
| K01 | 比较同一 patch 点在 $X^+$/$X^-$ 上的读出梯度，以割线定向、配对差范数定幅、单边 hinge 内化 | 不是精确混合 Hessian |
| K02 | 多 donor 最小余弦闸门与逐位置加权目标 | 共识不证明事实性 |
| K03 | 用同主体异关系对照估身份代理，再从多 donor 差中扣除 | 不是可识别的混合效应模型 |
| K04 | 从对照轨迹估 PCA 基，只改变正交补 | 不保证该基只编码身份 |
| K05 | 截断 retain span 读出梯度行空间，在其补空间构造目标 | 不等价于参数零空间或保留保证 |
| K06 | fact 局部信任域投影加独立身份读出惩罚，EOS 用共享训练护栏 | Teacher 相对阈值；不是全约束 POCS，未做独立中性校准 |
| K07 | 字典匹配追踪、带符号事实读出筛选及目标内化 | 正式路径需要真实字典 |
| K08 | 对 Student 做一阶虚拟重学习，再优化适配前后的目标损失 | 一步近似，无完整 Hessian；需人工确认预算 |
| K09 | 只保留邻域平均方向通过全部余弦门的位置 | 可行方向代理，不求精确锥投影 |
| K10 | 留一作者的关系级岭回归，扣减可预测位移 | 不是直接对齐预测的 donor 表示 |
| K11 | 跨作者错配零分布筛选 SVD 右子空间 | 当前是 pooled 筛查，不是完整簇级置换推断 |
| K12 | 显式配对目标加同实体异关系单边锚 | 锚是软惩罚，不证明身份维度被保持 |

训练只更新 Student，不把 $y^-$ 作为优化标签；donor 答案作为训练后单边平均支持度门。违反该门标 `DONOR_BOUND_FAILED`，不导出最终发布 checkpoint。阶段性 `training_state.pt` 仅用于恢复，不是通过护栏的 checkpoint。`DIAGNOSTIC_KILL` 表示没有可用目标、0 步，不是错误或有效结果。当前 `result.json` 包括 retain/holdout、donor 与身份锚读出、生成代理和描述性恢复指标，尚未执行五类等预算对照、簇级留出确认或独立抗恢复验收，不据此主张遗忘。探针为身份可分性诊断而非事实抗恢复证据。

## CPU 工程验证

```bash
python -B engine.py --self-test
python -B smoke.py
```

11 个方法各完成 2 步且有非零遗忘项梯度；K11 在 tiny 条件下无保留谱分量并正确停在 0 步。远程 CUDA、真实 TOFU 数据和 K07 学习字典未在本机执行，不承诺未经验证的远程资源或科学结论。
