#!/usr/bin/env python3
"""Build a source-anchored diagram without importing or running model code."""
import argparse
import datetime as dt
import hashlib
import html
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
STEM = "CF3-01_全链路_代码实证版v3"
SOURCES = {
    "pairs": "workspace/experiments/cf3-v2-tofu/build_pairs.py",
    "diag": "workspace/experiments/cf3-v2-tofu/run_diagnostics.py",
    "llama": "open-unlearning/src/my_models/my_llama.py",
    "asu": "open-unlearning/src/trainer/unlearn/ASU.py",
    "fr": "open-unlearning/src/data/unlearn.py",
    "qa": "open-unlearning/src/data/qa.py",
    "proposal": "workspace/idea-stage/CF3-01_proposal.md",
    "asu_config": "open-unlearning/configs/trainer/ASU.yaml",
    "grad": "open-unlearning/src/trainer/unlearn/grad_diff.py",
}
COLORS = {
    "process": ("#FFFFFF", "#64748B"),
    "data": ("#EDF4FA", "#53718F"),
    "merge": ("#FFF5E5", "#9A7441"),
    "output": ("#EFF6F1", "#5C7967"),
    "planned": ("#F7F7F7", "#7B7B7B"),
    "note": ("#FAFAFA", "#A6ADB5"),
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

def source_record(src):
    if src is None:
        return None
    key, start, end = src
    path = ROOT / SOURCES[key]
    lines = path.read_text().splitlines()
    if not 1 <= start <= end <= len(lines):
        raise ValueError(f"Invalid source range: {src}")
    return {"file": str(path), "lines": [start, end], "sha256": digest(path)}

class Page:
    def __init__(self, name, width, height, description):
        self.name, self.width, self.height = name, width, height
        self.description = description
        self.nodes, self.edges = [], []
        self.by_id = {}

    def node(self, ident, x, y, w, h, title, body="", role="process", src=None,
             status="implemented", font=19, shape=None, align="center", style=""):
        if ident in self.by_id:
            raise ValueError(f"Duplicate node: {ident}")
        fill, stroke = COLORS.get(role, COLORS["process"])
        base = (f"rounded=1;arcSize=12;whiteSpace=wrap;html=1;fillColor={fill};"
                f"strokeColor={stroke};strokeWidth=1.6;fontColor=#18212B;fontSize={font};"
                f"fontFamily=Arial;align={align};verticalAlign=middle;spacing=12;"
                "shadow=0;overflow=hidden;")
        if shape:
            base += f"shape={shape};rounded=0;"
        if status == "planned":
            base += "dashed=1;dashPattern=7 4;"
        if role == "text":
            base += "strokeColor=none;fillColor=none;spacing=0;"
        label = html.escape(title)
        if body:
            label = f"<b>{label}</b><br>" + "<br>".join(html.escape(s) for s in body.splitlines())
        record = {"id": ident, "bbox": [x, y, w, h], "title": title, "body": body,
                  "role": role, "status": status, "medium": "native", "style": base + style,
                  "source": source_record(src), "visual_status": "pending"}
        self.nodes.append(record)
        self.by_id[ident] = record
        return ident

    def text(self, ident, x, y, w, h, text, font=18, bold=False, src=None, status="layout"):
        return self.node(ident, x, y, w, h, text, role="text", src=src, status=status,
                         font=font, align="left", style=f"fontStyle={1 if bold else 0};")

    def panel(self, ident, x, y, w, h, title):
        self.node(ident, x, y, w, h, "", role="note", status="layout",
                  style="fillColor=#FCFDFE;strokeColor=#C5CDD5;arcSize=3;")
        self.text(ident + "_heading", x + 25, y + 18, w - 50, 34, title, 24, True)

    def edge(self, ident, source, target, label="", points=(), exit=(1, 0.5),
             entry=(0, 0.5), planned=False, src=None, semantic="data flow"):
        if source not in self.by_id or target not in self.by_id:
            raise ValueError(f"Missing endpoint: {ident}")
        style = ("edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;"
                 "html=1;endArrow=block;endFill=1;strokeWidth=1.8;strokeColor=#536373;"
                 "fontSize=16;fontFamily=Arial;fontColor=#27313B;labelBackgroundColor=#FFFFFF;jumpStyle=arc;jumpSize=8;"
                 f"exitX={exit[0]};exitY={exit[1]};entryX={entry[0]};entryY={entry[1]};"
                 "exitPerimeter=1;entryPerimeter=1;")
        if planned:
            style += "dashed=1;dashPattern=7 4;strokeColor=#7B7B7B;"
        self.edges.append({"id": ident, "source": source, "target": target,
                           "label": label, "points": list(points), "exit": list(exit),
                           "entry": list(entry), "style": style, "medium": "native",
                           "semantic": semantic, "status": "planned" if planned else "implemented",
                           "provenance": source_record(src), "visual_status": "pending"})

    def xml(self):
        diagram = ET.Element("diagram", id=self.name.split(" ")[0], name=self.name)
        model = ET.SubElement(diagram, "mxGraphModel", dx=str(self.width), dy=str(self.height),
                              grid="1", gridSize="10", guides="1", tooltips="1", connect="1",
                              arrows="1", fold="1", page="1", pageScale="1",
                              pageWidth=str(self.width), pageHeight=str(self.height),
                              math="0", shadow="0", background="#FFFFFF")
        root = ET.SubElement(model, "root")
        ET.SubElement(root, "mxCell", id="0")
        ET.SubElement(root, "mxCell", id="1", parent="0")
        for n in self.nodes:
            label = html.escape(n["title"])
            if n["body"]:
                label = f"<b>{label}</b><br>" + "<br>".join(html.escape(s) for s in n["body"].splitlines())
            attrs = {"id": n["id"], "value": label, "style": n["style"], "vertex": "1", "parent": "1",
                     "evidence_status": n["status"], "semantic_role": n["role"]}
            if n["source"]:
                s = n["source"]
                attrs["link"] = s["file"] + f"#L{s['lines'][0]}-L{s['lines'][1]}"
                attrs["source_file"] = s["file"]
                attrs["source_lines"] = f"{s['lines'][0]}-{s['lines'][1]}"
            cell = ET.SubElement(root, "mxCell", attrs)
            x, y, w, h = n["bbox"]
            ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), **{"as": "geometry"})
        for e in self.edges:
            cell = ET.SubElement(root, "mxCell", id=e["id"], value=html.escape(e["label"]),
                                 style=e["style"], edge="1", parent="1", source=e["source"], target=e["target"])
            geo = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
            if e["points"]:
                arr = ET.SubElement(geo, "Array", **{"as": "points"})
                for x, y in e["points"]:
                    ET.SubElement(arr, "mxPoint", x=str(x), y=str(y))
        return diagram

    def verify(self):
        ids = [n["id"] for n in self.nodes] + [e["id"] for e in self.edges]
        assert len(ids) == len(set(ids)), "Duplicate cell IDs"
        for n in self.nodes:
            x, y, w, h = n["bbox"]
            assert min(x, y, w, h) >= 0 and x + w <= self.width and y + h <= self.height, n["id"]
            assert n["source"] or n["status"] in ("layout", "planned") or n["role"] == "note", n["id"]
        for e in self.edges:
            assert e["source"] in self.by_id and e["target"] in self.by_id
            for x, y in e["points"]:
                assert 0 <= x <= self.width and 0 <= y <= self.height, e["id"]

    def require_inputs(self, target, sources):
        got = {e["source"] for e in self.edges if e["target"] == target}
        assert set(sources) <= got, f"Missing merge inputs for {target}: {set(sources) - got}"


def overview(commit):
    p = Page("01 CF3 输入与诊断主链", 2520, 1900,
             "build_pairs → two independent reference forwards → contrasts/readout → diagnostic JSON; planned Student is separate")
    p.text("title", 60, 30, 2400, 44, "CF3-01：正反事实输入、融合与输出", 32, True)
    p.text("subtitle", 60, 85, 2400, 55,
           f"代码快照 {commit[:12]} · 实验前结构图 · 本轮只读源码，不训练、不运行诊断 · 正反事实不是两个模型，也不合并输入", 19)
    p.panel("data_panel", 40, 160, 2440, 330, "A  入模前构造同题答案反事实对")
    p.node("forget", 75, 240, 280, 95, "TOFU 遗忘侧原始 QA", "question = q\nanswer = a_old", "data", ("pairs", 389, 393))
    p.node("retain", 75, 350, 280, 105, "TOFU 保留侧事实组", "按作者聚合\n同一 donor 覆盖全部槽", "data", ("pairs", 355, 385), font=18)
    p.node("construct", 415, 263, 370, 170, "construct(q, a_old)", "问句定槽 / 开放式锚点\n抽取 span、过滤、单 donor 配套替换\n只改目标值，q 逐字不变\n极性联动为条件规则", src=("pairs", 389, 506), font=18)
    p.node("valid", 845, 285, 135, 115, "valid?", role="merge", src=("pairs", 560, 562), shape="rhombus", font=20)
    p.node("record", 1040, 263, 425, 145, "有效配对记录 r", "q、a_old、a_cf\nreplaced、donor_author、controls\n无训练 labels 张量", "data", ("pairs", 539, 543))
    p.node("invalid", 845, 433, 390, 43, "无效记录：保留 reason，不强行拼接", role="note", src=("pairs", 564, 567), font=17)
    p.node("artifacts", 1530, 263, 350, 145, "构造落盘", "全记录 / 有效记录\n统计 / 已使用 donor 名单\n供审计与下游读取", "output", ("pairs", 564, 590))
    p.node("legend", 1950, 238, 470, 215, "全图统一图例", "实线 → 已有代码路径\n虚线 → 新 CF3 待设计 / 未接入\nΔ 对比汇合；⊕ 相加；⊙逐元素乘\n× 矩阵乘；∥拼接；◇条件\n三个页面的执行边界相互独立", "note", status="layout", font=18)
    p.edge("f_construct", "forget", "construct", src=("pairs", 389, 393))
    p.edge("r_construct", "retain", "construct", exit=(1, .5), entry=(0, .8), src=("pairs", 465, 476))
    p.edge("construct_valid", "construct", "valid", src=("pairs", 560, 562))
    p.edge("valid_record", "valid", "record", "有效", src=("pairs", 561, 561))
    p.edge("valid_invalid", "valid", "invalid", "无效", exit=(.5, 1), entry=(.2, 0), src=("pairs", 562, 567))
    p.edge("record_artifacts", "record", "artifacts", src=("pairs", 564, 590))
    p.panel("forward_panel", 40, 510, 2440, 430, "B  先有两条输入，再做两次独立前向；两次使用同一 Runner.model")
    p.node("old", 75, 607, 330, 100, "Z_old = Format(q, a_old)", "[INST] q [/INST]a_old\n原答案随序列读入", "data", ("diag", 164, 170), font=18)
    p.node("cf", 75, 797, 330, 100, "Z_cf = Format(q, a_cf)", "[INST] q [/INST]a_cf\n新答案随序列读入；不是推理提示", "data", ("diag", 164, 171), font=18)
    for tag, y, arg in (("old", 610, "io"), ("cf", 800, "ic")):
        p.node("ids_" + tag, 465, y, 225, 95, "完整序列分词", f"ids(p + a_{tag})\n含模型特殊 token", src=("diag", 80, 87), font=18)
        p.node("model_" + tag, 755, y - 8, 570, 111, "参考模型 / " + tag + " 独立前向", "AutoModelForCausalLM；eager\neval + no_grad；output_hidden_states=True\n不传 attention_temp；不更新参数", src=("diag", 71, 87))
        p.node("out_" + tag, 1400, y, 440, 95, "输出包 / " + tag, "return (out.logits[0], out.hidden_states)\n此处 logits 尚未做 Softmax", "output", ("diag", 83, 87))
        p.node("state_" + tag, 1910, y, 500, 95, "轨迹读取：h_" + tag + "[l+1]", "逐层读取；与概率读出分开\n末层条目的归一化以运行类为准", "data", ("diag", 170, 175), font=18)
        p.edge("input_ids_" + tag, tag, "ids_" + tag, src=("diag", 166, 166))
        p.edge("ids_model_" + tag, "ids_" + tag, "model_" + tag, arg, src=("diag", 170, 171))
        p.edge("model_out_" + tag, "model_" + tag, "out_" + tag, src=("diag", 83, 87))
        p.edge("out_state_" + tag, "out_" + tag, "state_" + tag, src=("diag", 173, 175))
    p.edge("record_old", "record", "old", "old 入口", points=[(1150, 500), (240, 500)], exit=(.25, 1), entry=(.5, 0), src=("diag", 164, 166))
    p.edge("record_cf", "record", "cf", "cf 入口", points=[(1420, 500), (25, 500), (25, 847)], exit=(.9, 1), entry=(0, .5), src=("diag", 164, 166))
    p.panel("diagnostic_panel", 40, 970, 2440, 590, "C  激活差分、概率读出和三个诊断分支；没有新 CF3 优化器或训练损失")
    p.node("controls", 75, 1070, 330, 100, "同一记录的控制答案", "a_lex / a_freq：其他 donor\na_null：zq… 占位串，不是真实事实", "data", ("pairs", 511, 543), font=18)
    p.node("control_forward", 465, 1070, 470, 100, "控制序列正常前向与差分", "同 q：h_old − h_control\n每条独立前向，各取可覆盖后缀", src=("diag", 177, 189))
    p.node("contrast", 1050, 1050, 480, 130, "C_Δ：两条轨迹对比汇合", "k = 首个不同 token 的索引（0-based）\nΔ[l] = h_old[l+1][k:k+K]\n             − h_cf[l+1][k:k+K]\nK = min(len(io), len(ic)) − k", "merge", ("diag", 166, 175), font=18)
    p.node("a05", 1610, 1050, 470, 130, "a05：控制子空间分解", "主 Δ、控制 Δ 各自 Concat\n仅控制矩阵 SVD → 投影残差 → ρ\n输出秩与分层统计，不据此更新模型", src=("diag", 235, 255))
    p.node("prefix", 75, 1250, 330, 110, "C_k：同一配对首个分歧", "divergence(io, ic) → k\n构造 io[:k]，作为重新前向的共同前缀", "merge", ("diag", 89, 98), font=18)
    p.node("readout", 465, 1250, 470, 110, "首个分歧的概率读出", "最后前缀 logits → log_softmax\n比较旧 / 新 token，得到 margin m\n预测位置是 k−1，不是激活差分位置 k", src=("diag", 89, 98), font=18)
    p.node("a01", 1050, 1280, 480, 110, "a01 + Teacher sanity", "逐层均值消融与 m 比较 → IE\n承诺层集合 → Jaccard\n附首 token 准确率与平均 margin", src=("diag", 193, 233), font=18)
    p.node("a08", 1610, 1280, 470, 110, "a08：上下文与参数偏好比较", "再输入 a_cf + q，比较旧 / 新读出\nπ、χ 与占位串参考\n不是主 Δ 的直接投影或训练损失", src=("diag", 257, 287), font=18)
    p.node("retain_ref", 75, 1420, 330, 95, "独立 retain 参考采样", "ref_n 条；当前代码不读取 donor 排除名单", "data", ("diag", 143, 146), font=17)
    p.node("ref_mean", 465, 1420, 470, 95, "参考前向 → 分层均值 ref_mean", "只读问题前缀的最后位置\n供 a01 的均值消融，不是 CF3 训练支路", src=("diag", 143, 158), font=18)
    p.node("diag_merge", 2190, 1210, 230, 170, "C_diag：结果聚合", "三个分支写入 res 字典\n不是损失加法\n不触发 Student 训练", "merge", ("diag", 225, 290), font=18)
    p.node("diag_json", 2190, 1430, 230, 95, "diagnostics.json", "主链最终交付：机制诊断统计", "output", ("diag", 289, 305), font=18)
    p.text("causal_note", 1050, 1490, 1060, 45, "共同前缀理论上无答案差异；答案读入后的 Δ 不自动等于选择旧答案的因果方向。", 18, src=("proposal", 150, 152), status="planned")
    p.edge("controls_forward", "controls", "control_forward", src=("diag", 177, 189))
    p.edge("old_contrast", "state_old", "contrast", "h_old", points=[(2450, 658), (2450, 1015), (1370, 1015)], exit=(1, .5), entry=(.66, 0), src=("diag", 173, 175))
    p.edge("cf_contrast", "state_cf", "contrast", "h_cf", points=[(2330, 955), (1190, 955)], exit=(.84, 1), entry=(.29, 0), src=("diag", 173, 175))
    p.edge("contrast_a05", "contrast", "a05", "主 Δ", src=("diag", 237, 247))
    p.edge("control_a05", "control_forward", "a05", "控制 Δ", points=[(700, 1205), (1845, 1205)], exit=(.5, 1), entry=(.5, 1), src=("diag", 238, 247))
    p.edge("old_ids_prefix", "ids_old", "prefix", "", points=[(578, 755), (15, 755), (15, 1230), (174, 1230)], exit=(.5, 1), entry=(.3, 0), src=("diag", 92, 96))
    p.edge("cf_ids_prefix", "ids_cf", "prefix", "", points=[(430, 950), (30, 950), (30, 1218), (306, 1218)], exit=(0, 1), entry=(.7, 0), src=("diag", 92, 96))
    p.edge("prefix_readout", "prefix", "readout", src=("diag", 92, 98))
    p.edge("readout_a01", "readout", "a01", "m 与旧 token 概率", src=("diag", 196, 211))
    p.edge("readout_a08", "readout", "a08", "基础读出；上下文需再次前向", points=[(975, 1225), (1845, 1225)], exit=(1, .2), entry=(.5, 0), src=("diag", 259, 267))
    p.edge("retain_ref_mean", "retain_ref", "ref_mean", src=("diag", 148, 158))
    p.edge("ref_mean_a01", "ref_mean", "a01", "ref_mean", points=[(980, 1468), (1290, 1468)], exit=(1, .5), entry=(.5, 1), src=("diag", 206, 207))
    p.edge("a01_merge", "a01", "diag_merge", "a01 / sanity", points=[(1575, 1408), (2160, 1408), (2160, 1330)], exit=(1, .9), entry=(0, .71), src=("diag", 218, 233))
    p.edge("a05_merge", "a05", "diag_merge", "a05", points=[(2135, 1115), (2135, 1250)], entry=(0, .24), src=("diag", 249, 255))
    p.edge("a08_merge", "a08", "diag_merge", "a08", entry=(0, .6), src=("diag", 277, 287))
    p.edge("merge_json", "diag_merge", "diag_json", exit=(.5, 1), entry=(.5, 0), src=("diag", 289, 290))
    p.panel("planned_panel", 40, 1580, 2440, 265, "D  新 CF3 的 Student 接口：待设计 / 未接入，不能画成已有训练算法")
    p.node("target", 75, 1670, 420, 105, "Δ 目标分量与平滑规则", "层、位置、对齐、可解释性待确定\n不把整段混合 Δ 无差别清零", "planned", ("proposal", 135, 154), "planned", font=18)
    p.node("future_loss", 565, 1670, 410, 105, "新训练目标的聚合", "目标分量学习 + 效用约束：未定义\n不照搬旧 ASU 的 KL / NLL 组合", "planned", ("proposal", 141, 150), "planned", font=18)
    p.node("student", 1045, 1670, 470, 105, "Student 参数内化", "同 checkpoint 初始化（方案）\n可训练参数、梯度与优化器尚未接入", "planned", ("proposal", 135, 150), "planned", font=18)
    p.node("q_only", 1600, 1670, 300, 105, "正常推理入口", "仅 q\n不提供 a_cf / Teacher / patch", "planned", ("proposal", 162, 168), "planned", font=18)
    p.node("generation", 1990, 1670, 430, 105, "Student 正常生成与评测", "旧答案支持 / 新答案倾向\n完整性、非目标关系、独立 retain", "planned", ("proposal", 162, 169), "planned", font=18)
    p.edge("contrast_target", "contrast", "target", "尚未接入的 Δ 学习接口", points=[(1570, 1115), (1570, 1640), (285, 1640)], entry=(.5, 0), planned=True, src=("proposal", 139, 154))
    p.edge("target_future_loss", "target", "future_loss", planned=True, src=("proposal", 144, 150))
    p.edge("future_loss_student", "future_loss", "student", planned=True, src=("proposal", 137, 150))
    p.edge("q_generation", "q_only", "generation", planned=True, src=("proposal", 164, 164))
    p.edge("student_generation", "student", "generation", "学习后的参数（计划）", points=[(1280, 1812), (2205, 1812)], exit=(.5, 1), entry=(.5, 1), planned=True, src=("proposal", 164, 169))
    p.text("footer", 60, 1860, 2400, 28, "边界：CF3 诊断实际调用外部 AutoModel；第 2 页是仓库 LLaMA 源码结构，第 3 页是旧 ASU，不与本页伪接。", 17)
    p.require_inputs("contrast", ["state_old", "state_cf"])
    p.require_inputs("prefix", ["ids_old", "ids_cf"])
    p.require_inputs("a05", ["contrast", "control_forward"])
    p.require_inputs("a01", ["readout", "ref_mean"])
    p.require_inputs("diag_merge", ["a01", "a05", "a08"])
    p.require_inputs("generation", ["student", "q_only"])
    assert not any(e["source"] in ("old", "cf") and e["target"] == "contrast" for e in p.edges)
    return p


def decoder(commit):
    p = Page("02 LLaMA 层内融合源码", 2520, 1640, "Repository LlamaAttention / LlamaMLP / DecoderLayer; not the externally loaded diagnostic class")
    p.text("title", 60, 30, 2400, 44, "LLaMA 源码展开：明确所有主路径聚合点", 32, True)
    p.text("subtitle", 60, 88, 2400, 56, "结构依据是仓库 my_llama 的 eager / 无温度路径；CF3 诊断并未直接实例化此类。每条序列各自运行，权重共享、输入不融合。", 19)
    p.panel("attention_panel", 40, 175, 2440, 595, "A  Attention：Q/K 分数与 V 在矩阵乘法处汇合，再合并多头并接残差")
    p.node("h", 75, 375, 200, 100, "层输入 h", "每条序列各自的 h^(l−1)", "data", ("llama", 745, 747), font=18)
    p.node("norm_a", 330, 375, 205, 100, "input_layernorm", "RMSNorm(h)", src=("llama", 745, 747))
    p.node("split_a", 590, 418, 15, 15, "", "", "merge", ("llama", 392, 399), shape="ellipse")
    p.node("q", 660, 265, 195, 95, "Q 投影", "q_proj → view\n→ transpose", src=("llama", 392, 399), font=18)
    p.node("k", 660, 400, 195, 95, "K 投影", "k_proj → view\n→ transpose", src=("llama", 392, 399), font=18)
    p.node("v", 660, 545, 195, 95, "V 投影", "v_proj → view\n→ transpose", src=("llama", 392, 399), font=18)
    p.node("rope_q", 910, 265, 210, 80, "RoPE：Q", "apply_rotary_pos_emb", src=("llama", 401, 411), font=18)
    p.node("rope_k", 910, 400, 210, 80, "RoPE：K + repeat_kv", "KV 头对齐到 Q 头", src=("llama", 411, 419), font=18)
    p.node("repeat_v", 930, 545, 260, 80, "repeat_kv：V", "只扩展 KV 头；不施加 RoPE", src=("llama", 418, 419), font=18)
    p.node("score", 1240, 295, 240, 135, "Q/K 汇合：分数", "Q_rot K_rotᵀ / sqrt(d_head)\nattention_temp=None / 1", "merge", ("llama", 421, 425), font=18)
    p.node("mask", 1240, 520, 240, 90, "因果 / padding 掩码 M", "由输入 mask 与位置产生", "data", ("llama", 427, 429), font=18)
    p.node("mask_add", 1535, 345, 65, 65, "⊕", role="merge", src=("llama", 427, 429), shape="ellipse", font=29)
    p.text("mask_label", 1485, 285, 165, 40, "分数 + 掩码", 17)
    p.node("softmax", 1645, 315, 260, 120, "Softmax → Dropout", "fp32 Softmax 后转回 dtype\nDropout 受 training 控制", src=("llama", 431, 434), font=18)
    p.node("av", 1955, 345, 70, 70, "×", role="merge", src=("llama", 434, 434), shape="ellipse", font=29)
    p.text("av_label", 1765, 452, 185, 35, "A @ V：矩阵乘法", 17)
    p.node("heads", 2090, 330, 310, 100, "∥ 多头合并", "transpose → contiguous\n→ reshape [B, T, heads × d_head]", "merge", ("llama", 442, 444), font=18)
    p.node("o_proj", 2090, 535, 230, 90, "O 投影", "o_proj(attn_output)", src=("llama", 446, 451))
    p.node("res_a", 2360, 550, 65, 65, "⊕", role="merge", src=("llama", 745, 762), shape="ellipse", font=29)
    p.text("res_a_label", 2250, 480, 205, 40, "残差相加①", 18)
    p.node("h_prime", 1980, 675, 330, 65, "h′ = h + Attention(RMSNorm(h))", role="output", src=("llama", 762, 762), font=18)
    p.edge("h_norm_a", "h", "norm_a", src=("llama", 745, 747))
    p.edge("norm_split_a", "norm_a", "split_a", src=("llama", 392, 399))
    for tag in ("q", "k", "v"):
        p.edge("split_" + tag, "split_a", tag, points=[(625, p.by_id[tag]["bbox"][1] + p.by_id[tag]["bbox"][3] / 2)], src=("llama", 392, 399))
    p.edge("q_rope", "q", "rope_q", src=("llama", 411, 411))
    p.edge("k_rope", "k", "rope_k", src=("llama", 411, 419))
    p.edge("v_repeat", "v", "repeat_v", src=("llama", 418, 419))
    p.edge("q_score", "rope_q", "score", "Q_rot", entry=(.3, 0), src=("llama", 422, 422))
    p.edge("k_score", "rope_k", "score", "K_rotᵀ", entry=(0, .8), src=("llama", 422, 422))
    p.edge("score_add", "score", "mask_add", src=("llama", 427, 429))
    p.edge("mask_add_edge", "mask", "mask_add", "M", points=[(1568, 565)], entry=(.5, 1), src=("llama", 427, 429))
    p.edge("add_softmax", "mask_add", "softmax", src=("llama", 432, 433))
    p.edge("softmax_av", "softmax", "av", "A", src=("llama", 434, 434))
    p.edge("v_av", "repeat_v", "av", "V", points=[(1215, 585), (1215, 640), (1990, 640)], entry=(.5, 1), src=("llama", 434, 434))
    p.edge("av_heads", "av", "heads", src=("llama", 442, 444))
    p.edge("heads_o", "heads", "o_proj", exit=(.4, 1), entry=(.5, 0), src=("llama", 446, 451))
    p.edge("o_res_a", "o_proj", "res_a", src=("llama", 762, 762))
    p.edge("skip_a", "h", "res_a", "原 h：残差支路①", points=[(175, 650), (2460, 650), (2460, 583)], exit=(.5, 1), entry=(1, .5), src=("llama", 745, 762))
    p.edge("res_h_prime", "res_a", "h_prime", points=[(2393, 708)], exit=(.5, 1), entry=(1, .5), src=("llama", 762, 765))
    p.panel("mlp_panel", 40, 795, 2440, 390, "B  MLP：Gate/Up 必须先逐元素相乘，Down 投影后再接第二条残差")
    p.node("mlp_h_prime", 75, 950, 235, 95, "h′", "与残差相加①的结果相同", "data", ("llama", 765, 766), font=18)
    p.node("norm_b", 365, 950, 235, 95, "post_attention_layernorm", "RMSNorm(h′)", src=("llama", 765, 767), font=18)
    p.node("split_b", 655, 990, 15, 15, "", role="merge", src=("llama", 311, 311), shape="ellipse")
    p.node("gate", 725, 860, 240, 85, "Gate 投影", "gate_proj(x)", src=("llama", 288, 291))
    p.node("up", 725, 1040, 240, 85, "Up 投影", "up_proj(x)", src=("llama", 288, 291))
    p.node("activation", 1020, 860, 260, 85, "激活函数 φ", "ACT2FN[config.hidden_act]\nφ 为 SiLU 时即 SwiGLU", src=("llama", 291, 311), font=18)
    p.node("product", 1360, 965, 65, 65, "⊙", role="merge", src=("llama", 311, 311), shape="ellipse", font=29)
    p.text("product_label", 1070, 977, 245, 40, "Gate 激活 ⊙ Up", 18)
    p.node("down", 1485, 950, 280, 95, "Down 投影", "down_proj(φ(gate) ⊙ up)", src=("llama", 311, 313), font=18)
    p.node("res_b", 1830, 965, 65, 65, "⊕", role="merge", src=("llama", 765, 768), shape="ellipse", font=29)
    p.text("res_b_label", 1770, 905, 220, 35, "残差相加②", 18)
    p.node("layer_out", 1980, 950, 410, 95, "层输出 h^(l)", "h′ + MLP(RMSNorm(h′))\n回到模型的 N 层串行循环", "output", ("llama", 765, 778), font=18)
    p.edge("h_prime_mlp", "h_prime", "mlp_h_prime", "同一条序列的 h′", points=[(2145, 782), (25, 782), (25, 997)], exit=(.5, 1), entry=(0, .5), src=("llama", 765, 768))
    p.edge("mlp_h_norm", "mlp_h_prime", "norm_b", src=("llama", 765, 767))
    p.edge("norm_split_b", "norm_b", "split_b", src=("llama", 311, 311))
    p.edge("split_gate", "split_b", "gate", points=[(695, 903)], src=("llama", 311, 311))
    p.edge("split_up", "split_b", "up", points=[(695, 1083)], src=("llama", 311, 311))
    p.edge("gate_activation", "gate", "activation", src=("llama", 311, 311))
    p.edge("activation_product", "activation", "product", points=[(1393, 903)], entry=(.5, 0), src=("llama", 311, 311))
    p.edge("up_product", "up", "product", points=[(1393, 1120)], entry=(.5, 1), src=("llama", 311, 311))
    p.edge("product_down", "product", "down", src=("llama", 311, 311))
    p.edge("down_res_b", "down", "res_b", src=("llama", 767, 768))
    p.edge("skip_b", "mlp_h_prime", "res_b", "原 h′：残差支路②", points=[(193, 1150), (1863, 1150)], exit=(.5, 1), entry=(.5, 1), src=("llama", 765, 768))
    p.edge("res_b_out", "res_b", "layer_out", src=("llama", 768, 778))
    p.panel("output_panel", 40, 1210, 2440, 355, "C  N 层后输出；N 来自 config.num_hidden_layers，不硬编码 16 层")
    p.node("n_layers", 75, 1300, 255, 105, "串行重复上述结构 N 次", "每层 h^(l) 进入下一层\n末层才进入 Final RMSNorm", "data", ("llama", 918, 923), font=18)
    p.node("final_norm", 385, 1300, 210, 105, "Final RMSNorm", "model.norm(h^(N))", src=("llama", 1045, 1049), font=18)
    p.node("lm_head", 650, 1300, 245, 105, "LM Head", "lm_head(final_hidden)\n输出 logits，不自动 Softmax", src=("llama", 1232, 1244), font=18)
    p.node("logits", 950, 1290, 290, 125, "模型返回值", "logits；hidden_states（按需）\nlabels 存在时算移位 CE\nlabels 不是模型输入提示", "output", ("llama", 1246, 1269), font=18)
    p.node("tp_note", 1330, 1290, 1090, 175, "条件分支：pretraining_tp > 1（代码已有；主路径未展开为单独子图）", "Q / K / V 切片线性 → ∥特征维；Gate / Up 切片线性 → ∥中间维\nO 投影 / Down 投影各切片结果 → ⊕求和；LM Head 切片 → ∥词表维\nKV cache 仅在传入时更新；old / cf 不共享一次前向的缓存\n注意力后端由 config._attn_implementation 选择；此页只展开 eager", "note", ("llama", 282, 451), font=18)
    p.edge("layer_serial_output", "layer_out", "n_layers", "N 层串行循环后", points=[(2455, 998), (2455, 1200), (25, 1200), (25, 1353)], entry=(0, .5), src=("llama", 1007, 1045))
    p.edge("n_final_norm", "n_layers", "final_norm", src=("llama", 1007, 1045))
    p.edge("norm_lm_head", "final_norm", "lm_head", src=("llama", 1232, 1244))
    p.edge("head_logits", "lm_head", "logits", src=("llama", 1246, 1269))
    p.text("legend", 75, 1490, 2330, 43, "图例：⊕逐元素相加或切片结果求和；⊙逐元素乘法；×矩阵乘法；∥拼接 / 多头重排。黑实线均为该源码的已实现路径。", 18)
    p.text("footer", 60, 1585, 2400, 35, f"来源快照 {commit[:12]}；不据 Hugging Face 惯例外推 AutoModel 的本地运行版本；真实运行类需在运行环境另行核对。", 17)
    p.require_inputs("score", ["rope_q", "rope_k"])
    p.require_inputs("mask_add", ["score", "mask"])
    p.require_inputs("av", ["softmax", "repeat_v"])
    p.require_inputs("res_a", ["o_proj", "h"])
    p.require_inputs("product", ["activation", "up"])
    p.require_inputs("res_b", ["down", "mlp_h_prime"])
    assert not any(e["source"] == "v" and e["target"].startswith("rope") for e in p.edges)
    return p


def legacy(commit):
    p = Page("03 旧 ASU 损失边界对照", 2520, 1120, "Actual legacy ASU compute_loss; not the new CF3 Student implementation")
    p.text("title", 60, 30, 2400, 44, "旧 ASU 对照页：预测分支如何汇合到总损失", 32, True)
    p.text("subtitle", 60, 87, 2400, 60, "仅说明已有 ASU 代码；没有答案反事实配对，不接到第 1 页的新 CF3 路线。本轮不执行训练。默认 retain=NLL，attention_temp=2。", 19)
    p.panel("legacy_panel", 40, 170, 2440, 825, "原 forget / retain 训练数据 → Teacher / Student → 局部损失 → 总损失")
    p.node("forget", 75, 262, 300, 120, "inputs['forget']", "input_ids、attention_mask\nlabels\n不是 Z_old / Z_cf 配对", "data", ("asu", 73, 83), font=18)
    p.node("retain", 75, 637, 300, 120, "inputs['retain']", "input_ids、attention_mask\nlabels\n与 forget 在 Dataset 层配批", "data", ("fr", 34, 46), font=18)
    p.node("teacher_f", 440, 230, 430, 105, "Teacher：ref_model(forget)", "no_grad；传 attention_temp\n从 Student deepcopy 的 eval 参考模型", src=("asu", 34, 47), font=18)
    p.node("student_f", 440, 425, 430, 105, "Student：model(forget)", "不传 attention_temp\n输出 Student logits", src=("asu", 41, 47), font=18)
    p.node("student_r", 440, 645, 430, 105, "Student：model(retain)", "与 forget 共享同一个 Student\n输出 logits 与模型 NLL", src=("asu", 49, 69), font=18)
    p.node("teacher_r", 440, 855, 430, 95, "Teacher：ref_model(retain)", "仅 retain_loss_type=KL 调用\nno_grad；不传 attention_temp", src=("asu", 20, 32), font=18)
    p.node("pred_tf", 930, 240, 260, 85, "log p_T,F", "log_softmax(logits[:-1])", "output", ("asu", 37, 39), font=18)
    p.node("pred_sf", 930, 435, 260, 85, "log p_S,F", "log_softmax(logits[:-1])", "output", ("asu", 41, 42), font=18)
    p.node("forget_loss", 1260, 280, 595, 145, "C_F：Teacher / Student 在 KL 处汇合", "KL(p_T,F || p_S,F)\nmask = labels[...,1:] != -100\n每条答案位归一，再对 batch 取均值", "merge", ("asu", 34, 47), font=19)
    p.node("alpha", 1920, 300, 220, 105, "遗忘损失加权", "α · L_F\nα = self.alpha", src=("asu", 102, 102), font=18)
    p.node("mode", 950, 648, 140, 100, "retain 类型", role="merge", src=("asu", 54, 65), shape="rhombus", font=18)
    p.node("nll", 1180, 600, 365, 100, "NLL 分支（默认）", "retain_outputs.loss\n模型移位 CE，忽略 -100", src=("asu", 54, 56), font=18)
    p.node("kl", 1180, 835, 365, 115, "KL 分支（可配置）", "KL(p_T,R || p_S,R)\n再按 retain 答案 mask 归一", src=("asu", 58, 69), font=18)
    p.node("retain_loss", 1650, 715, 260, 120, "C_R：择一得到 L_R", "不是 NLL + KL 同时相加\n取决于 retain_loss_type", "merge", ("asu", 49, 69), font=18)
    p.node("sum", 2220, 520, 70, 70, "⊕", role="merge", src=("asu", 99, 102), shape="ellipse", font=31)
    p.text("sum_label", 2285, 615, 190, 120, "C_loss\nL = α L_F + L_R\n不把预测分布\n直接相加", 18, True, src=("asu", 102, 102), status="implemented")
    p.node("return", 2110, 755, 350, 135, "compute_loss 返回", "loss 或 (loss, forget_outputs)\n交回 Trainer；此函数不自行 backward\n只说明代码，不代表训练已发生", "output", ("asu", 115, 115), font=18)
    p.edge("f_teacher", "forget", "teacher_f", src=("asu", 37, 38))
    p.edge("f_student", "forget", "student_f", entry=(0, .5), src=("asu", 41, 41))
    p.edge("tf_pred", "teacher_f", "pred_tf", src=("asu", 37, 39))
    p.edge("sf_pred", "student_f", "pred_sf", src=("asu", 41, 42))
    p.edge("tf_kl", "pred_tf", "forget_loss", "参考分布（无梯度）", entry=(0, .25), src=("asu", 45, 47))
    p.edge("sf_kl", "pred_sf", "forget_loss", "Student 分布", entry=(0, .8), src=("asu", 45, 47))
    p.edge("f_alpha", "forget_loss", "alpha", src=("asu", 102, 102))
    p.edge("r_student", "retain", "student_r", src=("asu", 54, 60))
    p.edge("student_mode", "student_r", "mode", src=("asu", 54, 65))
    p.edge("mode_nll", "mode", "nll", "NLL", entry=(0, .5), src=("asu", 54, 56))
    p.edge("mode_kl", "mode", "kl", "KL", points=[(1060, 795), (1145, 795)], exit=(.8, 1), entry=(0, .25), src=("asu", 58, 61))
    p.edge("retain_teacher_kl", "retain", "teacher_r", "仅配置为 KL 时", points=[(410, 915)], exit=(1, 1), entry=(0, .6), src=("asu", 20, 24))
    p.edge("teacher_kl", "teacher_r", "kl", "参考 logits", entry=(0, .8), src=("asu", 20, 32))
    p.edge("nll_retain_loss", "nll", "retain_loss", "择一", entry=(.3, 0), src=("asu", 66, 69))
    p.edge("kl_retain_loss", "kl", "retain_loss", "择一", entry=(.3, 1), src=("asu", 66, 69))
    p.edge("alpha_sum", "alpha", "sum", "α L_F", points=[(2255, 353)], entry=(.5, 0), src=("asu", 102, 102))
    p.edge("retain_sum", "retain_loss", "sum", "L_R", points=[(2070, 775), (2070, 555)], entry=(0, .5), src=("asu", 102, 102))
    p.edge("sum_return", "sum", "return", points=[(2255, 742), (2285, 742)], exit=(.5, 1), entry=(.5, 0), src=("asu", 115, 115))
    p.text("legend", 75, 935, 2360, 45, "图例：实线＝旧 ASU 已有路径；菱形＝配置条件；C_F＝KL 汇合；C_R＝条件分支选择；⊕＝加权标量损失相加。", 18)
    p.text("footer", 60, 1025, 2400, 65, f"快照 {commit[:12]} · 忘记/保留标签是损失 mask 与 CE 监督，不是前置问题文本；新 CF3 不能据此声称已有 Student 训练算法。", 18)
    p.require_inputs("forget_loss", ["pred_tf", "pred_sf"])
    p.require_inputs("retain_loss", ["nll", "kl"])
    p.require_inputs("sum", ["alpha", "retain_loss"])
    return p


def write_audit(inventory):
    accepted = inventory["visual_accepted"]
    path = OUT / (STEM + ".audit.md")
    lines = ["# CF3-01 图示代码证据与验收", "", f"- 分支：`{inventory['branch']}`；提交：`{inventory['commit']}`。",
             "- 本图为实验前结构图，未调用训练、诊断或测试；不以任何实验未达标为前提。",
             "- 原生 Draw.io 文本、节点和连接线；没有截图、生成图片、SVG 图标或外部资源。",
             "- 不覆盖旧图，不修改模型、数据构造、训练代码或 proposal。",
             f"- 视觉验收：{'accepted（逐页检查后记录）' if accepted else 'pending（需导出并逐页查看）'}。", "",
             "## 画图思路与执行边界", "",
             "第 1 页以配对构造和诊断入口为主链，正反事实放在模型输入之前，两次独立前向共享权重；激活差分与概率读出分开。",
             "第 2 页独立展开仓库 LLaMA eager 源码，明确矩阵乘法、多头合并、Gate/Up 乘积、两次残差和可配置 TP 聚合。",
             "第 3 页单独说明旧 ASU 的真实 KL/NLL 损失；不把旧温度教师或旧损失伪接到新 CF3。新 Student 仅以虚线表示方案接口。", "",
             "```text", "有效 QA 配对 → Z_old → 正常前向 old ┐", "             → Z_cf  → 正常前向 cf  ┴→ C_Δ 对比 → a05 ┐",
             "同一配对 → 共同前缀概率读出 + retain 均值 → a01       ├→ C_diag → JSON",
             "同一配对 → a_cf 上下文再读出 → a08                  ┘",
             "C_Δ ⋯→ 目标识别 ⋯→ 新损失 ⋯→ Student 参数学习（未接入）", "```", "",
             "## 代码映射", "", "| 页面 / 节点 | 状态 | 代码来源 |", "|---|---|---|"]
    for p in inventory["pages"]:
        for n in p["nodes"]:
            s = n["source"]
            if s:
                a, b = s["lines"]
                name = Path(s["file"]).name
                link = f"[{name}:{a}-{b}]({s['file']}#L{a}-L{b})"
                title = n["title"].replace("|", "\\|")
                lines.append(f"| {p['name']} / {title or n['id']} | {n['status']} | {link} |")
    lines.extend(["", "## 与代码一致性的重点检查", "",
                  "- C_Δ 同时接收 h_old 与 h_cf，不将 Z_old/Z_cf 直接相减为激活，不将输入拼接；C_k 同时接收 io 与 ic。",
                  "- a05 同时接主 Δ 与控制 Δ；a01 同时接概率读出与独立 retain 参考；三个诊断分支明确汇入 res。",
                  "- 0-based k 是第一个不同 token；概率从 k−1 的共同前缀状态读出，激活差分从读入位置 k 起。",
                  "- Q/K 先汇合到分数；掩码单独加入；Softmax(A) 与 V 汇合在矩阵乘法；V 不经过 RoPE。",
                  "- Attention 与原 h 汇入残差①；Gate 激活与 Up 汇入逐元素乘；Down 与原 h′ 汇入残差②。",
                  "- 层数来自实际模型长度/配置，不沿用旧图硬编码的 16 层；仓库 LLaMA 末层条目含 Final RMSNorm，CF3 的外部运行类需另核对。",
                  "- 旧 ASU 的 retain NLL/KL 是择一分支；α L_F 与 L_R 明确进入总损失聚合；compute_loss 返回而不自行 backward。", "",
                  "## 已知边界，不作为实验结论", "",
                  "- CF3 诊断从 transformers.AutoModelForCausalLM 加载外部类，未直接调用仓库自定义 my_llama；第 2 页因此标注为独立源码结构。",
                  "- 本轮未检查远端安装包版本或模型运行状态，不按 Hugging Face 惯例外推未观察的实现。",
                  "- 新 Student 的定位、对齐、目标选择、训练损失与参数内化没有接入主诊断入口；其他 proxy/事实探针不是该主链的训练实现。",
                  "- 当前后缀截取不是语义对齐；控制命名 lex/freq 不等于已严格匹配词形/词频；null 占位串不是真实未知事实。",
                  "- donor 名单已落盘，但当前 run_diagnostics 的 retain 均值采样未使用该名单；后续独立效用评测仍须另行排除供值作者。",
                  "- proposal 的实现状态是历史快照，部分文字已落后于 build_pairs/run_diagnostics；本图以当前代码为准，不改写 proposal。", "",
                  "## 完整可视元素与箭头清单", "",
                  f"详细机器可读清单：[inventory.json]({OUT / (STEM + '.inventory.json')})。包括每个区域、文字、节点、连接线、方向、锚点、折点、样式、来源及视觉状态。", "",
                  "| 页面 | 节点 / 文本 / 容器 | 箭头 | 视觉状态 |", "|---|---:|---:|---|"])
    for p in inventory["pages"]:
        lines.append(f"| {p['name']} | {len(p['nodes'])} | {len(p['edges'])} | {'accepted' if accepted else 'pending'} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-visual", action="store_true")
    args = ap.parse_args()
    inventory_path = OUT / (STEM + ".inventory.json")
    diagram_path = OUT / (STEM + ".drawio")
    if args.accept_visual:
        inv = json.loads(inventory_path.read_text())
        assert digest(diagram_path) == inv["drawio_sha256"], "Diagram changed after inventory"
        for key, sha in inv["source_sha256"].items():
            assert digest(ROOT / SOURCES[key]) == sha, "Source changed during review"
        for p in inv["pages"]:
            for item in p["nodes"] + p["edges"]:
                item["visual_status"] = "accepted"
        inv["visual_accepted"] = True
        inv["visual_accepted_at"] = dt.datetime.now().astimezone().isoformat()
        inventory_path.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n")
        write_audit(inv)
        print("Recorded visual acceptance; diagram and source files unchanged.")
        return
    branch, commit = git("branch", "--show-current"), git("rev-parse", "HEAD")
    assert branch == "CF3-01", f"Expected CF3-01, got {branch}"
    pages = [overview(commit), decoder(commit), legacy(commit)]
    for p in pages:
        p.verify()
    inv = {"branch": branch, "commit": commit, "created_at": dt.datetime.now().astimezone().isoformat(),
           "visual_accepted": False, "source_sha256": {k: digest(ROOT / v) for k, v in SOURCES.items()},
           "pages": [{"name": p.name, "canvas": [p.width, p.height], "background": "#FFFFFF",
                      "description": p.description, "nodes": p.nodes, "edges": p.edges} for p in pages]}
    inventory_path.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n")
    write_audit(inv)
    mxfile = ET.Element("mxfile", host="app.diagrams.net", type="device", pages=str(len(pages)),
                        modified=dt.datetime.now(dt.timezone.utc).isoformat(), compressed="false")
    for p in pages:
        mxfile.append(p.xml())
    ET.indent(mxfile, space="  ")
    ET.ElementTree(mxfile).write(diagram_path, encoding="utf-8", xml_declaration=True)
    inv["drawio_sha256"] = digest(diagram_path)
    inventory_path.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"diagram": str(diagram_path), "pages": [p.name for p in pages],
                      "nodes": sum(len(p.nodes) for p in pages), "edges": sum(len(p.edges) for p in pages),
                      "visual_accepted": False}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
