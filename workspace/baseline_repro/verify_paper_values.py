#!/usr/bin/env python3
"""回读论文 PDF，校验 paper_values.yaml 中转录的数值是否与原文一致。

用法:
    python verify_paper_values.py [--pdf PATH] [--values PATH]

判定方式: 把对应页的提取文本去掉所有空白后，按顺序查找该行的每个数值。
任何一行出现缺失/顺序不符，都会在报告中列出，需要人工回到 PDF 复核。
"""
import argparse
import re
import sys
from pathlib import Path

import yaml
from pypdf import PdfReader

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PDF = REPO / "workspace/docs/【159】ATTENTION SMOOTHING IS ALL YOU NEED FOR UNLEARNING.pdf"
DEFAULT_VALUES = Path(__file__).resolve().parent / "paper_values.yaml"

# 表 -> 所在页（1-based）
PAGES = {
    "tofu_table1": 6,
    "tofu_table11": 35,
    "tofu_table12": 36,
    "muse_table3": 8,
    "wmdp_table7": 31,
}


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def fmt(v, decimals: int = 2) -> str:
    """按论文印刷格式还原数值文本。"""
    if isinstance(v, str):
        return v
    return f"{float(v):.{decimals}f}"


# 论文各表的印刷小数位
DECIMALS = {
    "tofu_table1": 2,
    "tofu_table11": 2,
    "tofu_table12": 2,
    "muse_table3": 1,
    "wmdp_table7": 1,
}


def check_row(page_text: str, numbers, decimals: int = 2) -> bool:
    """在规范化文本中按顺序查找每个数值。"""
    pos = 0
    for v in numbers:
        token = norm(fmt(v, decimals))
        idx = page_text.find(token, pos)
        if idx < 0:
            return False
        pos = idx + len(token)
    return True


def row_numbers(table: str, entry: dict):
    if table == "tofu_table1":
        return [entry[k] for k in ("MU", "FE", "Avg")]
    if table == "tofu_table11":
        r, f = entry["retain"], entry["forget"]
        return [r[k] for k in ("R", "P", "TR", "TE", "CS", "ES")] + \
               [f[k] for k in ("R", "P", "TR", "TE", "ES")]
    if table == "tofu_table12":
        a, w = entry["real_authors"], entry["world_facts"]
        return [a[k] for k in ("R", "P", "TR", "TE", "CS", "ES")] + \
               [w[k] for k in ("R", "P", "TR", "TE", "CS", "ES")]
    if table == "muse_table3":
        return [entry[k] for k in ("VerbMem", "KnowMem", "PrivLeak", "KnowMem_DR")]
    if table == "wmdp_table7":
        return [entry[k] for k in ("Bio", "Cyber", "MMLU")]
    raise ValueError(table)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(DEFAULT_PDF))
    ap.add_argument("--values", default=str(DEFAULT_VALUES))
    args = ap.parse_args()

    values = yaml.safe_load(Path(args.values).read_text())
    reader = PdfReader(args.pdf)
    page_text = {i + 1: norm(p.extract_text() or "") for i, p in enumerate(reader.pages)}

    total = 0
    bad = []
    for table, page in PAGES.items():
        block = values.get(table, {})
        # 表1: {method: {split: leaf}}；其余表: {split|corpus|model: {method: leaf}}
        for k1, v1 in block.items():
            if table == "tofu_table1":
                items = [(f"{k1}/{k2}", leaf) for k2, leaf in v1.items()]
            else:
                items = [(f"{k1}/{k2}", leaf) for k2, leaf in v1.items()]
            for label, sub in items:
                total += 1
                nums = row_numbers(table, sub)
                if not check_row(page_text[page], nums, DECIMALS[table]):
                    bad.append((table, page, label, nums))

    print(f"checked rows: {total}")
    if bad:
        print(f"MISMATCH rows: {len(bad)}")
        for table, page, label, nums in bad:
            print(f"  - {table} p{page} {label}: {nums}")
        return 1
    print("ALL_TRANSCRIBED_VALUES_FOUND_IN_PDF")
    return 0


if __name__ == "__main__":
    sys.exit(main())
