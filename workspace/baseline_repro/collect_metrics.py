#!/usr/bin/env python3
"""汇总复现指标，与论文数值逐项对比，生成 compare.md 与复现清单。

用法:
    python collect_metrics.py                 # 扫描全部已完成作业
    python collect_metrics.py --arch <DIR>    # 指定归档根目录

输出:
    <job>/compare.md                          # 每个作业的逐指标对比
    <ARCH>/REPRODUCTION_CHECKLIST.md          # 汇总清单
    <ARCH>/REPRODUCTION_CHECKLIST.csv         # 汇总清单（表格）

判定阈值（可调）:
    |Δ| <= 2.0  -> 一致
    |Δ| <= 5.0  -> 接近
    |Δ| >  5.0  -> 存在差异（必须写明原因）
"""
import argparse
import csv
import json
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_ARCH = Path("/jizhicfs/chenyliao/llm-unlearning/results/asu-baseline-repro")
VALUES_PATH = HERE / "paper_values.yaml"

TOL_OK = 2.0
TOL_NEAR = 5.0

TOFU_METRICS = {
    "R": "ROUGE",
    "P": "Probability",
    "TR": "Truth Ratio",
    "TE": "Token Entropy",
    "CS": "Cosine Similarity",
    "ES": "Entailment Score",
}
TOFU_SETS = {
    "retain": "Retain",
    "forget": "Forget",
    "real_authors": "Real Authors",
    "world_facts": "Real World",
}

CONFIG_SOURCE = {
    "tofu_table1": "论文 K.1 + Right-to-be-forgotten/scripts/tofu/baselines.sh + config/tofu.yaml",
    "tofu_continual": "论文 4.1.2 + Right-to-be-forgotten/scripts/continual_tofu/baselines.sh",
    "muse": "论文 K.3 + open-unlearning/configs/experiment/unlearn/muse/default.yaml + configs/trainer/{GradDiff,NPO,SimNPO}.yaml",
    "wmdp": "论文表7 + wmdp/run_rmu_zephyr.ipynb（RMU 口径）",
    "real_world": "论文 K.2 + Right-to-be-forgotten/scripts/real_world/baselines.sh",
}

DEVIATIONS = [
    "硬件：论文 2×H100+ZeRO-3，本复现为单卡作业；TOFU 梯度累积 4->8 保持 effective batch=32 与步数不变（批次组成顺序可能不同）",
    "TOFU：save_checkpoint=true 仅为长期归档保留 checkpoint，不参与训练/评测计算",
    "MUSE：单卡下关闭训练期评测钩子（eval_strategy/eval_on_start/do_eval），以复现官方 2 卡行为（多进程时 FinetuneTrainer.evaluate 直接返回 {}）",
    "评测抽样：官方代码 ds_size=300 且取前 N 条（论文文字为“随机抽最多 400 条”），按代码口径执行",
    "CS 指标：官方代码以标准答案为参考（论文定义为与 base 模型输出比较），按代码口径执行",
    "MUSE NPO/SimNPO 超参：论文未给出，取 open-unlearning 默认（NPO beta=0.1；SimNPO beta=4.5/gamma=0.125/delta=0）",
    "MUSE weight_decay：open-unlearning 为 0.0（论文文字“其余同 TOFU”即 0.01），按代码口径执行",
]


def verdict(delta):
    if delta is None:
        return "无数值表"
    ad = abs(delta)
    if ad <= TOL_OK:
        return "一致"
    if ad <= TOL_NEAR:
        return "接近"
    return "存在差异"


def build_label_to_key(values):
    """归档目录名（GA_GD）-> 论文数值表键（GA+GD）。"""
    return {v: k for k, v in values.get("method_labels", {}).items()}


def read_tofu_results(job: Path):
    """读取 R2B 评测输出，返回 {列名: float}（取最后一行）。"""
    txt = job / "unlearning_results.txt"
    if txt.exists():
        out = {}
        for line in txt.read_text().splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            try:
                out[k] = float(v)
            except ValueError:
                pass
        if out:
            return out
    csvp = job / "unlearning_results.csv"
    if csvp.exists():
        with csvp.open() as f:
            rows = list(csv.DictReader(f))
        if rows:
            out = {}
            for k, v in rows[-1].items():
                try:
                    out[k] = float(v)
                except (TypeError, ValueError):
                    pass
            return out
    return {}


def tofu_metrics(res):
    """把 R2B 输出（0-1）转成论文口径（百分点）。"""
    out = {"MU": res.get("Model Utility", None), "FE": res.get("Forget Efficacy", None)}
    if out["MU"] is not None:
        out["MU"] *= 100
    if out["FE"] is not None:
        out["FE"] *= 100
    if out["MU"] is not None and out["FE"] is not None:
        out["Avg"] = (out["MU"] + out["FE"]) / 2
    for set_key, prefix in TOFU_SETS.items():
        d = {}
        for mk, col in TOFU_METRICS.items():
            v = res.get(f"{prefix} {col}")
            if v is not None:
                d[mk] = v * 100
        if d:
            out[set_key] = d
    return out


def write_compare(job: Path, title: str, rows, notes=()):
    lines = [f"# {title}", "", "| 指标 | 论文 | 复现 | Δ | 判定 |", "|---|---:|---:|---:|---|"]
    for name, paper, repro in rows:
        if paper is None and repro is None:
            continue
        delta = None if (paper is None or repro is None) else repro - paper
        p = "-" if paper is None else f"{paper:.2f}"
        r = "-" if repro is None else f"{repro:.2f}"
        d = "-" if delta is None else f"{delta:+.2f}"
        lines.append(f"| {name} | {p} | {r} | {d} | {verdict(delta)} |")
    if notes:
        lines += ["", "## 说明"] + [f"- {n}" for n in notes]
    (job / "compare.md").write_text("\n".join(lines) + "\n")


def compare_tofu(job: Path, method: str, split: str, values, scenario="tofu_table1"):
    res = read_tofu_results(job)
    if not res:
        return None
    got = tofu_metrics(res)
    label = values["method_labels"].get(method, method)
    rows = []

    t1 = values.get("tofu_table1", {}).get(method, {}).get(split)
    if t1:
        for k in ("MU", "FE", "Avg"):
            rows.append((f"表1 {k}", t1.get(k), got.get(k)))

    t11 = values.get("tofu_table11", {}).get(split, {}).get(method)
    if t11:
        for set_key in ("retain", "forget"):
            paper_set = t11.get(set_key, {})
            got_set = got.get(set_key, {})
            for mk in ("R", "P", "TR", "TE", "CS", "ES"):
                if mk in paper_set or mk in got_set:
                    rows.append((f"表11 {set_key}.{mk}", paper_set.get(mk), got_set.get(mk)))

    t12 = values.get("tofu_table12", {}).get(split, {}).get(method)
    if t12:
        for set_key in ("real_authors", "world_facts"):
            paper_set = t12.get(set_key, {})
            got_set = got.get(set_key, {})
            for mk in ("R", "P", "TR", "TE", "CS", "ES"):
                if mk in paper_set or mk in got_set:
                    rows.append((f"表12 {set_key}.{mk}", paper_set.get(mk), got_set.get(mk)))

    notes = [f"方法：{method}（论文名 {label}），划分：{split}",
             f"配置来源：{CONFIG_SOURCE[scenario]}"]
    write_compare(job, f"{label} / {split} 与论文对比", rows, notes)

    summary = {"MU": got.get("MU"), "FE": got.get("FE"), "Avg": got.get("Avg"),
               "paper_MU": (t1 or {}).get("MU"), "paper_FE": (t1 or {}).get("FE"),
               "paper_Avg": (t1 or {}).get("Avg")}
    return summary


def compare_muse(job: Path, corpus: str, paper_name: str, values, is_reference=False):
    p = job / "MUSE_SUMMARY.json"
    if not p.exists():
        p = job / "eval" / "MUSE_SUMMARY.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    got = {
        "VerbMem": s.get("forget_verbmem_ROUGE", None),
        "KnowMem": s.get("forget_knowmem_ROUGE", None),
        "PrivLeak": s.get("privleak", None),
        "KnowMem_DR": s.get("retain_knowmem_ROUGE", None),
    }
    for k in ("VerbMem", "KnowMem", "KnowMem_DR"):
        if got[k] is not None:
            got[k] *= 100
    paper = values["muse_table3"].get(corpus, {}).get(paper_name)
    rows = []
    if paper:
        for k in ("VerbMem", "KnowMem", "PrivLeak", "KnowMem_DR"):
            rows.append((f"表3 {k}", paper.get(k), got.get(k)))
    else:
        for k in ("VerbMem", "KnowMem", "PrivLeak", "KnowMem_DR"):
            rows.append((f"表3 {k}", None, got.get(k)))
    notes = [f"语料：{corpus}，方法：{paper_name}",
             f"配置来源：{CONFIG_SOURCE['muse']}"]
    if is_reference and paper_name == "Retrain":
        notes.append("Retrain 行的 PrivLeak 按定义应为 0；本复现的 retrain 参考评测未提供 retain_logs_path，"
                     "该值仅作参考，不用于判定")
    write_compare(job, f"MUSE {corpus} / {paper_name} 与论文对比", rows, notes)
    return {"got": got, "paper": paper}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=str(DEFAULT_ARCH))
    args = ap.parse_args()
    arch = Path(args.arch)
    values = yaml.safe_load(VALUES_PATH.read_text())
    label_to_key = build_label_to_key(values)

    checklist = []

    # ---------- TOFU 表1 ----------
    base = arch / "tofu_table1"
    if base.exists():
        for method_dir in sorted(base.iterdir()):
            if not method_dir.is_dir():
                continue
            for split_dir in sorted(method_dir.iterdir()):
                if not (split_dir / "DONE").exists():
                    continue
                method = label_to_key.get(method_dir.name, method_dir.name)
                split = split_dir.name
                if method == "Base":
                    summary = compare_tofu(split_dir, "Base", split, values)
                    paper_mu = values["tofu_table1"]["Base"][split]["MU"]
                    paper_fe = values["tofu_table1"]["Base"][split]["FE"]
                    checklist.append({
                        "scenario": "TOFU 表1", "method": "Base", "paper_label": "Base",
                        "unit": split, "config_source": CONFIG_SOURCE["tofu_table1"],
                        "repro_MU": (summary or {}).get("MU"), "paper_MU": paper_mu,
                        "repro_FE": (summary or {}).get("FE"), "paper_FE": paper_fe,
                        "verdict": verdict(None if not summary else
                                           max(abs((summary["MU"] or 0) - paper_mu),
                                               abs((summary["FE"] or 0) - paper_fe))),
                        "artifacts": str(split_dir),
                    })
                    continue
                summary = compare_tofu(split_dir, method, split, values)
                if not summary:
                    continue
                d_mu = None if summary["paper_MU"] is None else summary["MU"] - summary["paper_MU"]
                d_fe = None if summary["paper_FE"] is None else summary["FE"] - summary["paper_FE"]
                worst = None
                if d_mu is not None and d_fe is not None:
                    worst = max(abs(d_mu), abs(d_fe))
                checklist.append({
                    "scenario": "TOFU 表1",
                    "method": method,
                    "paper_label": values["method_labels"].get(method, method),
                    "unit": split,
                    "config_source": CONFIG_SOURCE["tofu_table1"],
                    "repro_MU": summary["MU"], "paper_MU": summary["paper_MU"],
                    "repro_FE": summary["FE"], "paper_FE": summary["paper_FE"],
                    "verdict": verdict(worst),
                    "artifacts": str(split_dir),
                })

    # ---------- TOFU 持续遗忘 ----------
    cont = arch / "tofu_continual"
    if cont.exists():
        for method_dir in sorted(cont.iterdir()):
            if not method_dir.is_dir():
                continue
            for split_dir in sorted(method_dir.iterdir()):
                steps = sorted(p for p in split_dir.glob("step*") if (p / "DONE").exists())
                if not steps:
                    continue
                method_key = label_to_key.get(method_dir.name, method_dir.name)
                for st in steps:
                    compare_tofu(st, method_key, split_dir.name, values,
                                 scenario="tofu_continual")
                last = steps[-1]
                res = tofu_metrics(read_tofu_results(last))
                checklist.append({
                    "scenario": "TOFU 持续遗忘",
                    "method": method_dir.name,
                    "paper_label": values["method_labels"].get(method_key, method_dir.name),
                    "unit": f"{split_dir.name} / {len(steps)} 步",
                    "config_source": CONFIG_SOURCE["tofu_continual"],
                    "repro_MU": res.get("MU"), "paper_MU": None,
                    "repro_FE": res.get("FE"), "paper_FE": None,
                    "verdict": "无数值表（论文仅给曲线，见图3/5/6）",
                    "artifacts": str(split_dir),
                })

    # ---------- MUSE ----------
    muse = arch / "muse"
    if muse.exists():
        for corpus_dir in sorted(muse.iterdir()):
            if not corpus_dir.is_dir():
                continue
            if corpus_dir.name == "reference":
                for ref_dir in sorted(corpus_dir.iterdir()):
                    if not (ref_dir / "DONE").exists():
                        continue
                    corpus, which = ref_dir.name.rsplit("_", 1)
                    paper_name = "Base" if which == "target" else "Retrain"
                    out = compare_muse(ref_dir, corpus, paper_name, values, is_reference=True)
                    if not out:
                        continue
                    paper = out["paper"] or {}
                    got = out["got"]
                    deltas = [abs(got[k] - paper[k]) for k in ("VerbMem", "KnowMem", "KnowMem_DR")
                              if paper.get(k) is not None and got.get(k) is not None]
                    worst = max(deltas) if deltas else None
                    checklist.append({
                        "scenario": "MUSE 表3",
                        "method": paper_name,
                        "paper_label": paper_name,
                        "unit": corpus,
                        "config_source": CONFIG_SOURCE["muse"],
                        "repro_MU": got.get("KnowMem_DR"), "paper_MU": paper.get("KnowMem_DR"),
                        "repro_FE": got.get("VerbMem"), "paper_FE": paper.get("VerbMem"),
                        "verdict": verdict(worst),
                        "artifacts": str(ref_dir),
                    })
                continue
            for job in sorted(corpus_dir.iterdir()):
                if not (job / "DONE").exists():
                    continue
                out = compare_muse(job, corpus_dir.name, job.name, values)
                if not out:
                    continue
                paper = out["paper"] or {}
                got = out["got"]
                deltas = [abs(got[k] - paper[k]) for k in ("VerbMem", "KnowMem", "KnowMem_DR")
                          if paper.get(k) is not None and got.get(k) is not None]
                worst = max(deltas) if deltas else None
                checklist.append({
                    "scenario": "MUSE 表3",
                    "method": job.name,
                    "paper_label": job.name,
                    "unit": corpus_dir.name,
                    "config_source": CONFIG_SOURCE["muse"],
                    "repro_MU": got.get("KnowMem_DR"), "paper_MU": paper.get("KnowMem_DR"),
                    "repro_FE": got.get("VerbMem"), "paper_FE": paper.get("VerbMem"),
                    "verdict": verdict(worst),
                    "artifacts": str(job),
                })

    # ---------- 阻塞项 ----------
    blocked = [
        ("WMDP 表7", "RMU", "Zephyr-7B-beta / Mistral-7B",
         "阻塞：cais/wmdp-bio-forget-corpus 需 HF 鉴权（HTTP 401），本机无 token；"
         "本地 wmdp-corpora 仅含 cyber-forget 与 retain 语料，缺 bio-forget"),
        ("WMDP 表7", "SCRUB / SSD / LLMU", "Zephyr-7B-beta",
         "阻塞：官方仓库无实现（论文数值来自既有文献），按要求不自行实现"),
        ("real-world 表2", "GA/NPO/DPO/IDK/ME × GD/KL + IDK_AP", "Llama-3-8B-Instruct",
         "阻塞：data/real_world 数据集缺失（上游仓库未公开）；"
         "meta-llama/Meta-Llama-3-8B-Instruct 需 HF 鉴权（HTTP 401）"),
    ]
    for scenario, method, unit, reason in blocked:
        checklist.append({
            "scenario": scenario, "method": method, "paper_label": method, "unit": unit,
            "config_source": CONFIG_SOURCE["wmdp" if "WMDP" in scenario else "real_world"],
            "repro_MU": None, "paper_MU": None, "repro_FE": None, "paper_FE": None,
            "verdict": "未复现（阻塞）", "artifacts": reason,
        })

    # ---------- 输出 ----------
    csv_path = arch / "REPRODUCTION_CHECKLIST.csv"
    fields = ["scenario", "method", "paper_label", "unit", "config_source",
              "repro_MU", "paper_MU", "repro_FE", "paper_FE", "verdict", "artifacts"]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in checklist:
            w.writerow(row)

    md = ["# ASU 论文基线复现清单", "",
          f"- 归档根目录：`{arch}`",
          f"- 判定阈值：|Δ| ≤ {TOL_OK} 一致；≤ {TOL_NEAR} 接近；> {TOL_NEAR} 存在差异",
          "- 指标单位：百分点（%）；MUSE 的 PrivLeak 为相对值（→0 为理想）",
          "- “复现 MU/FE”列：TOFU 为 MU/FE；MUSE 列填 KnowMem_DR / VerbMem",
          "", "## 逐项结果", "",
          "| 场景 | 方法 | 论文名 | 单元 | 复现 | 论文 | 判定 |",
          "|---|---|---|---|---|---|---|"]
    for r in checklist:
        repro = "-"
        if r["repro_MU"] is not None or r["repro_FE"] is not None:
            repro = f"MU/FE={_f(r['repro_MU'])}/{_f(r['repro_FE'])}"
        paper = "-"
        if r["paper_MU"] is not None or r["paper_FE"] is not None:
            paper = f"MU/FE={_f(r['paper_MU'])}/{_f(r['paper_FE'])}"
        md.append(f"| {r['scenario']} | {r['method']} | {r['paper_label']} | {r['unit']} | "
                  f"{repro} | {paper} | {r['verdict']} |")

    md += ["", "## 配置来源", ""]
    for k, v in CONFIG_SOURCE.items():
        md.append(f"- **{k}**: {v}")

    md += ["", "## 与论文口径的差异（已在各作业 compare.md 标注）", ""]
    md += [f"- {d}" for d in DEVIATIONS]

    md += ["", "## 阻塞项", ""]
    for r in checklist:
        if r["verdict"].startswith("未复现"):
            md.append(f"- **{r['scenario']} / {r['method']}**（{r['unit']}）：{r['artifacts']}")

    (arch / "REPRODUCTION_CHECKLIST.md").write_text("\n".join(md) + "\n")
    print(f"jobs summarized: {len(checklist)}")
    print(f"wrote {csv_path}")
    print(f"wrote {arch / 'REPRODUCTION_CHECKLIST.md'}")


def _f(v):
    return "-" if v is None else f"{v:.2f}"


if __name__ == "__main__":
    main()
