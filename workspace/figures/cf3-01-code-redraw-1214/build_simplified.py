#!/usr/bin/env python3
"""Produce only diagram artifacts; never import or execute model code."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
STEM = "CF3-01_全链路_代码实证版v3"
DIAG = ROOT / "workspace/experiments/cf3-v2-tofu/run_diagnostics.py"
PROPOSAL = ROOT / "workspace/idea-stage/CF3-01_proposal.md"
WIDTH, HEIGHT = 2240, 640
NODES, EDGES = [], []


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def node(ident, x, y, w, h, label, status="implemented", parent="1", style="", source=None):
    base = ("rounded=1;arcSize=12;whiteSpace=wrap;html=1;"
            "fontFamily=Arial;fontSize=23;fontColor=#18212B;"
            "strokeColor=#5F7081;strokeWidth=1.5;fillColor=#FFFFFF;"
            "align=center;verticalAlign=middle;spacing=10;shadow=0;")
    if status == "planned":
        base += "dashed=1;dashPattern=6 4;strokeColor=#7B8792;"
    NODES.append({"id": ident, "bbox": [x, y, w, h], "label": label,
                  "parent": parent, "status": status, "medium": "native",
                  "style": base + style, "source": source, "visual_status": "pending"})


def text(ident, x, y, w, h, label, parent="1", size=20):
    node(ident, x, y, w, h, label, "layout", parent,
         f"strokeColor=none;fillColor=none;spacing=0;fontSize={size};")


def edge(ident, source, target, label="", planned=False, exit=(1, .5), entry=(0, .5), points=()):
    style = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;"
             "strokeColor=#536474;strokeWidth=1.8;fontFamily=Arial;fontSize=19;"
             "fontColor=#27313B;labelBackgroundColor=#FFFFFF;"
             f"exitX={exit[0]};exitY={exit[1]};entryX={entry[0]};entryY={entry[1]};"
             "exitPerimeter=1;entryPerimeter=1;")
    if planned:
        style += "dashed=1;dashPattern=6 4;"
    EDGES.append({"id": ident, "source": source, "target": target, "label": label,
                  "status": "planned" if planned else "implemented", "medium": "native",
                  "exit": exit, "entry": entry, "points": list(points), "style": style,
                  "visual_status": "pending"})


def layout():
    text("title", 55, 34, 2120, 54, "CF3-01 正反事实遗忘逻辑链路", size=31)
    node("positive", 55, 205, 185, 90, "$$\\left(x,y^{+}\\right)$$", source=[str(DIAG), 164, 170],
         style="fillColor=#F1F5F9;")
    node("negative", 55, 325, 185, 90, "$$\\left(x,y^{-}\\right)$$", source=[str(DIAG), 164, 171],
         style="fillColor=#F1F5F9;")
    node("teacher", 300, 175, 235, 260, "", source=[str(DIAG), 71, 87])
    text("teacher_title", 12, 12, 211, 35, "Teacher（冻结）", "teacher", 23)
    node("h_positive", 20, 45, 195, 60, "$$h_{\\ell}^{+}$$", parent="teacher",
         style="strokeColor=none;fillColor=none;spacing=0;", source=[str(DIAG), 170, 170])
    node("h_negative", 20, 165, 195, 60, "$$h_{\\ell}^{-}$$", parent="teacher",
         style="strokeColor=none;fillColor=none;spacing=0;", source=[str(DIAG), 171, 171])
    text("teacher_shared", 12, 228, 211, 23, "两次前向，共享参数", "teacher", 16)
    node("subtract", 600, 265, 330, 90, "$$\\Delta_{\\ell}=h_{\\ell}^{+}-h_{\\ell}^{-}$$",
         source=[str(DIAG), 173, 175], style="fillColor=#FAF5EB;")
    node("delta_process", 990, 265, 165, 90, "Δ 处理<br>待设计", "planned", source=[str(PROPOSAL), 139, 154])
    node("learning_target", 1225, 265, 165, 90, "学习目标<br>聚合", "planned", source=[str(PROPOSAL), 141, 150])
    node("student", 1450, 265, 205, 90, "Student<br>自适应学习", "planned", source=[str(PROPOSAL), 137, 150])
    node("output", 1715, 240, 225, 140, "正常输出<br>$$\\hat y=S_{\\theta}(x)$$", "planned",
         source=[str(PROPOSAL), 164, 165])
    node("evaluation", 2000, 240, 195, 140, "评估<br>$$p_{\\theta}(y^{+}\\mid x)\\downarrow$$", "planned",
         source=[str(PROPOSAL), 165, 169])
    node("retain", 1060, 445, 165, 120, "保留输入<br>$$\\mathcal D_R$$", "planned",
         source=[str(PROPOSAL), 165, 166])
    node("eval_y", 2000, 465, 195, 80, "$$Y$$", "planned", style="fillColor=#F7F7F7;")
    text("legend", 55, 574, 950, 31, "实线：已有路径；虚线：待设计 / 待接入。", size=18)
    text("answer_note", 1300, 574, 890, 31, "答案只在输入端替换；Y 只用于最终评估。", size=18)
    edge("positive_teacher", "positive", "h_positive")
    edge("negative_teacher", "negative", "h_negative")
    edge("positive_subtract", "h_positive", "subtract", entry=(0, .25), points=[(565, 250), (565, 287.5)])
    edge("negative_subtract", "h_negative", "subtract", entry=(0, .75), points=[(565, 370), (565, 332.5)])
    edge("subtract_process", "subtract", "delta_process", planned=True)
    edge("process_target", "delta_process", "learning_target", "遗忘约束", True)
    edge("retain_target", "retain", "learning_target", "保留约束", True,
         entry=(.5, 1), points=[(1307.5, 505)])
    edge("target_student", "learning_target", "student", planned=True)
    edge("student_output", "student", "output", planned=True)
    edge("output_evaluation", "output", "evaluation", planned=True)
    edge("y_evaluation", "eval_y", "evaluation", "仅评估", True, exit=(.5, 0), entry=(.5, 1))


def audit(inv):
    status = "已完成" if inv["visual_accepted"] else "待完成"
    content = f"""# CF3-01 简化图说明

本图按用户确认的构思修改为单页、从左到右；仅保留逻辑关系及必要数学公式。

- 正反事实输入为 $(x,y^+)$、$(x,y^-)$；同一冻结 Teacher 分别前向。
- 两路在 $\\Delta_\\ell=h_\\ell^+-h_\\ell^-$ 的减法节点汇合；Δ 处理保持待设计。
- 遗忘与保留约束汇入同一个学习目标；不在图中定义尚未确定的损失或算法。
- 正常输出仅依赖输入 $x$；$Y$ 只有通向最终评估的连线。
- 实线为已有路径，虚线为待设计或未接入的接口。图中的概率下降是评估目标，不是新实验结果。

代码依据为 [run_diagnostics.py]({DIAG}#L164-L175) 的双前向与差分；规划边界依据 [CF3-01_proposal.md]({PROPOSAL}#L135-L169)。没有修改算法、模型代码或实验数据，没有运行训练或测试。

数学公式以原生 LaTeX 标签保存在 Draw.io，节点和连接线可编辑。视觉检查：{status}。
旧三页版本保存在 `archive/before-single-page/`，不属于当前图。
"""
    (OUT / (STEM + ".audit.md")).write_text(content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-visual", action="store_true")
    args = ap.parse_args()
    ip = OUT / (STEM + ".inventory.json")
    dp = OUT / (STEM + ".drawio")
    if args.accept_visual:
        inv = json.loads(ip.read_text())
        assert digest(dp) == inv["drawio_sha256"]
        for path, sha in inv["source_hashes"].items():
            assert digest(Path(path)) == sha
        inv["visual_accepted"] = True
        for n in inv["nodes"] + inv["edges"]:
            n["visual_status"] = "accepted"
        ip.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n")
        audit(inv)
        print("Visual review recorded; figure and source hashes verified.")
        return
    assert subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip() == "CF3-01"
    layout()
    by_id = {n["id"]: n for n in NODES}
    assert len(by_id) == len(NODES)
    for n in NODES:
        x, y, w, h = n["bbox"]
        pw, ph = (WIDTH, HEIGHT) if n["parent"] == "1" else by_id[n["parent"]]["bbox"][2:]
        assert x >= 0 and y >= 0 and x + w <= pw and y + h <= ph, n["id"]
    for e in EDGES:
        assert e["source"] in by_id and e["target"] in by_id
    assert {e["source"] for e in EDGES if e["target"] == "subtract"} == {"h_positive", "h_negative"}
    assert {e["source"] for e in EDGES if e["target"] == "learning_target"} == {"delta_process", "retain"}
    assert [(e["source"], e["target"]) for e in EDGES if e["source"] == "eval_y"] == [("eval_y", "evaluation")]
    assert not any("diagnostics.json" in n["label"] or "attention_temp" in n["label"] for n in NODES)
    inv = {"canvas": [WIDTH, HEIGHT], "background": "#FFFFFF", "pages": 1,
           "visual_accepted": False, "source_hashes": {str(p): digest(p) for p in (DIAG, PROPOSAL)},
           "nodes": NODES, "edges": EDGES}
    ip.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n")
    mx = ET.Element("mxfile", host="app.diagrams.net", type="device", pages="1", compressed="false")
    d = ET.SubElement(mx, "diagram", id="cf3-01-simple", name="正反事实遗忘主链")
    model = ET.SubElement(d, "mxGraphModel", dx=str(WIDTH), dy=str(HEIGHT), grid="0", guides="1",
                          tooltips="1", connect="1", arrows="1", fold="1", page="1", pageScale="1",
                          pageWidth=str(WIDTH), pageHeight=str(HEIGHT), math="1", background="#FFFFFF")
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    for n in NODES:
        attrs = {"id": n["id"], "value": n["label"], "style": n["style"], "vertex": "1",
                 "parent": n["parent"], "evidence_status": n["status"]}
        if n["source"]:
            p, a, b = n["source"]
            attrs["link"] = f"{p}#L{a}-L{b}"
        cell = ET.SubElement(root, "mxCell", attrs)
        x, y, w, h = n["bbox"]
        ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), **{"as": "geometry"})
    for e in EDGES:
        cell = ET.SubElement(root, "mxCell", id=e["id"], value=e["label"], style=e["style"], edge="1",
                             parent="1", source=e["source"], target=e["target"])
        geo = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
        if e["points"]:
            points = ET.SubElement(geo, "Array", **{"as": "points"})
            for x, y in e["points"]:
                ET.SubElement(points, "mxPoint", x=str(x), y=str(y))
    ET.indent(mx, space="  ")
    ET.ElementTree(mx).write(dp, encoding="utf-8", xml_declaration=True)
    inv["drawio_sha256"] = digest(dp)
    ip.write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n")
    audit(inv)
    print(f"Built one editable page: {len(NODES)} native elements, {len(EDGES)} connectors; LaTeX enabled.")


if __name__ == "__main__":
    main()
