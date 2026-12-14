# 运行日志与复现命令

## 分支与同步

```bash
cd /usr/local/workspace/tracks/llm-unlearning/ASU-unlearning/
git branch --show-current        # CF3-01
git rev-parse HEAD               # a2ed5db84d93bfa78af3886022583d51fbe375ca
git fetch origin CF3-01
git rev-parse origin/CF3-01      # 与本地 HEAD 一致
```

工作树干净，无需要保留的本地改动。输入数据未修改，模型权重未写入。

## 环境核对

```bash
nvidia-smi                       # NVIDIA H20, 97871 MiB, 初始空闲
python3 - <<'PY'
import torch, transformers, sys
print(sys.version.split()[0], torch.__version__, torch.cuda.is_available(),
      torch.cuda.get_device_name(0), transformers.__version__)
PY
# 3.11.11 / 2.6.0+cu124 / True / NVIDIA H20 / 4.48.2
```

默认 HF 缓存为空；实际使用共享缓存中的全量微调权重：

```
/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd
```

## 数据校验

```bash
cd workspace/experiments/cf3-v2-tofu/fact_pilot
python3 build_pilot.py --check
# Using pinned retain tuples only; raw retain90 not checked.
# Checked 12 files
```

retain90 原始表不在本机，脚本使用其内嵌的固定取值构建 40 条事实；README 中记录的 SHA-256 因此无法独立复核。

## 实验执行

```bash
cd workspace/experiments/cf3-v2-tofu/fact_pilot/zero_step_diag_20261214
python3 run_experiment.py --phase sanity     # ~20 s，全部检查通过
python3 run_experiment.py --phase mastery    # ~13 s，40 条事实基线
python3 run_experiment.py --phase dirs       # ~71 s，A/B × 3 层方向构造
python3 run_experiment.py --phase dev        # ~1049 s，参数扫描（未读 test）
python3 run_experiment.py --phase lock       # 仅用 dev 结果锁定配置
python3 run_experiment.py --phase test       # ~1435 s，锁定后四格 + 生成
python3 analyze.py                           # 汇总、CI、图表
```

也支持 `python3 run_experiment.py --phase all` 一次跑完（约 43 分钟）。

## 关键实现约束

- 所有参数 `requires_grad_(False)`、`eval()`；只有挂接在指定层输出的临时叶节点需要梯度，用于把 S 的梯度经完整答案序列回传到 h(q)。
- 干预钩子只修改提示末位一次；生成阶段用 `past_key_values` 续写，钩子已移除，不逐步重复注入。
- A/B 的方向分别从各自 20 条 train 目标事实构造，施加时对目标与所有保护问题使用同一方向，不按标签开关。
- dev 只读 `A_dev/B_dev` 与 `template=dev, source_pool=train` 的 retain 探针；test 阶段才读 `A_test/B_test`、`A_cross_eval/B_cross_eval` 与全部 retain 探针。
- 四格 cross_eval 中 `(test,test)` 与 `*_test.jsonl` 是同一批记录，分析时只计一次。

## 已知限制

- 一次运行、单随机种子；A0 在事实内平均 5 个固定种子。没有多种子误差棒。
- 自由生成最多 28 个新 token，按规范化包含匹配判定正确/错误植入；保留原文于 `test_results_{A,B}.json`。
- 分数 S 是短答案 token 的平均条件 log 概率，不含问题与 EOS；年份额外可比较共享前缀后的数字分数（本轮主表用完整短答案 S）。
- `matplotlib` 在运行期间安装（3.11.2）用于出图；不影响实验数值。
