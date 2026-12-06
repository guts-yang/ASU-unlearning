from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
PATH = HERE / "CF3-01_双线性路由内容差分_逻辑链路图.drawio"
BACKUP = HERE / "CF3-01_双线性路由内容差分_逻辑链路图_修改前备份.drawio"

if not BACKUP.exists():
    shutil.copy2(PATH, BACKUP)

parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
tree = ET.parse(PATH, parser=parser)
mxfile = tree.getroot()
model = mxfile.find(".//mxGraphModel")
root = model.find("root")


def cells():
    return {c.get("id"): c for c in root.findall("mxCell")}


def geom(cell):
    g = cell.find("mxGeometry")
    if g is None:
        g = ET.SubElement(cell, "mxGeometry", {"as": "geometry"})
    return g


def node(cid, value=None, x=None, y=None, w=None, h=None, style=None):
    c = cells()[cid]
    if value is not None:
        c.set("value", value)
    if style is not None:
        c.set("style", style)
    g = geom(c)
    for key, val in (("x", x), ("y", y), ("width", w), ("height", h)):
        if val is not None:
            g.set(key, str(val))
    return c


def recolor(cid):
    c = cells()[cid]
    style = c.get("style", "")
    style = style.replace("fillColor=#CECBF6", "fillColor=#EAF3DE")
    style = style.replace("fillColor=#EEEDFE", "fillColor=#EAF3DE")
    style = style.replace("strokeColor=#534AB7", "strokeColor=#3B6D11")
    style = style.replace("fontColor=#26215C", "fontColor=#173404")
    c.set("style", style)


def edge(cid, source=None, target=None, value=None, points=None, style=None):
    c = cells()[cid]
    if source is not None:
        c.set("source", source)
    if target is not None:
        c.set("target", target)
    if value is not None:
        c.set("value", value)
    if style is not None:
        c.set("style", style)
    g = geom(c)
    g.set("relative", "1")
    for arr in list(g.findall("Array")):
        g.remove(arr)
    if points:
        arr = ET.SubElement(g, "Array", {"as": "points"})
        for px, py in points:
            ET.SubElement(arr, "mxPoint", {"x": str(px), "y": str(py)})
    return c


def add_node(cid, value, x, y, w, h, style):
    c = ET.SubElement(root, "mxCell", {
        "id": cid, "parent": "1", "value": value, "vertex": "1", "style": style,
    })
    ET.SubElement(c, "mxGeometry", {
        "x": str(x), "y": str(y), "width": str(w), "height": str(h), "as": "geometry",
    })
    return c


def add_edge(cid, source, target, value, color, points=None, dashed=True, entry=None, exit_=None):
    style = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;"
        f"strokeColor={color};strokeWidth=1.4;endArrow=block;endFill=1;"
        f"fontColor={color};fontSize=9;fontFamily=Helvetica;"
    )
    if dashed:
        style += "dashed=1;dashPattern=6 4;"
    if entry:
        style += entry
    if exit_:
        style += exit_
    c = ET.SubElement(root, "mxCell", {
        "id": cid, "parent": "1", "source": source, "target": target,
        "value": value, "edge": "1", "style": style,
    })
    g = ET.SubElement(c, "mxGeometry", {"relative": "1", "as": "geometry"})
    if points:
        arr = ET.SubElement(g, "Array", {"as": "points"})
        for px, py in points:
            ET.SubElement(arr, "mxPoint", {"x": str(px), "y": str(py)})
    return c


def remove(cid):
    c = cells().get(cid)
    if c is not None:
        root.remove(c)


node("teacherTitle", "<b>Teacher 模型（冻结）：仅处理正事实对 (X⁺,y⁺)；只提取中间缓存，参数不更新</b>")
node("teacherNote", "② 正事实独立前向；与反事实冻结模型同初始 checkpoint、权重相同、角色独立；无注意力温度（eager）；donor y⁻ 不进入训练目标。")
node("tInput", "<b>① 正事实输入</b><br>(X⁺,y⁺)<br><font style='font-size:8px;color:#526079'>原问题 + 原答案</font>")
node("tMiddle", "<b>LLaMA 解码层 · 共 16 层</b><br><font style='font-size:9px;color:#526079'>② Teacher 正事实单次冻结前向；只读 Ω⁺、V⁺、A⁺、H⁺</font>")
node("tPred", "<b>② Teacher 正事实缓存</b><br>$$\\Omega^+,V^+,A^+,H^+,NLL_T$$<font style='font-size:8px;color:#526079'>只读 / stop-gradient；主体槽位</font>")
node("studentTitle", "<b>Student 模型（独立训练框）：同初始 checkpoint + LoRA；仅原始 forget / retain 前向；只更新 LoRA</b>")
node("sInput", "<b>⑦ Student 输入</b><br>forget (X⁺,y⁺)<br>retain (X_R,y_R)<br><font style='font-size:8px;color:#526079'>不接收 X⁻</font>")
node("sMiddle", "<b>LLaMA 解码层 · 共 16 层</b><br><font style='font-size:9px;color:#526079'>⑦ Student 单次前向；选定层答案跨度读取 h_S⁺；LoRA 可训练</font>")
node("sPredF", "<b>⑦ forget 输出</b><br><font style='font-size:9px;color:#526079'>h_S⁺、logits、NLL_S</font>")
node("sPredR", "<b>⑦ retain 输出</b><br><font style='font-size:9px;color:#526079'>原答案 NLL_S(y_R|X_R)</font>")

node("detailTeacherPanel", style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F4FAF0;strokeColor=#7BAF5D;arcSize=10;")
node("detailTeacherTitle", "<b>冻结模型（非 Teacher）：独立反事实输入与冻结前向；与 Teacher 同初始 checkpoint、权重相同，参数不更新</b>", style="text;html=1;align=left;verticalAlign=middle;fontSize=13;fontStyle=1;fontColor=#3B6D11;")
node("tDInput", "<b>① 反事实输入</b><br>(X⁻,y⁺)<br><font style='font-size:8px;color:#526079'>只换主体；仍用原答案 y⁺</font>")
node("tDNormA", "<b>Embedding + RMSNorm</b><br>③ 冻结前向<br><font style='font-size:8px;color:#526079'>进入多头注意力</font>")
node("tDAttn", "<b>多头注意力处理 → 输出 O</b><br>$$O=\\Omega V$$<br><font style='font-size:9px;color:#526079'>O = 各头加权 Value 后的表示（非概率分布）</font><br><font style='font-size:9px;color:#526079'>只读缓存 Ω⁻、V⁻；不拆画 Q/K/V</font>", x=397, w=695)
node("tDO", "<b>Concat + W_O</b><br>写回残差流")
node("tDGate", "<b>MLP / SwiGLU</b><br>$$\\operatorname{SiLU}(g)\\odot u\\;\\rightarrow\\;Down$$<br><font style='font-size:8px;color:#526079'>合并 Gate / Up / Down</font>", w=450)
node("tDOut", "<b>③ 冻结 / 原样输出</b><br>$$h^-$$<br><font style='font-size:8px;color:#526079'>主链不被旁路打断；读取 A⁻</font>", w=140)
for cid in ("tDInput", "tDNormA", "tDAttn", "tDO", "tDResA", "tDNormB", "tDGate", "tDResM", "tDOut"):
    recolor(cid)
for cid in ("tDF0", "tDF1", "tDF4", "tDF5", "tDF6", "tDF7", "tDF10", "tDF11", "tSkip1", "tSkip2"):
    if cid in cells():
        recolor(cid)
edge("tDF1", target="tDAttn", value="③")
edge("tDF7", target="tDGate")
edge("tDF10", source="tDGate", target="tDResM")
edge("tDF11", value="③ 原样输出")

for cid in ("tDQKV", "tDRope", "tDSwi", "tDDown", "tDF2", "tDF3", "tDF8", "tDF9",
            "evDqB6XLGpq_kgqXfnr7-5", "evDqB6XLGpq_kgqXfnr7-6", "evDqB6XLGpq_kgqXfnr7-7",
            "EMwoLCWx5fO0WbYxm1HD-14", "F8cmC8Dgg72ofWX8FJ63-1"):
    remove(cid)

node("detailStudentTitle", "<b>BRCD 外部旁路与 Student 内化：双缓存 → 提取 d_r/d_c → 旁路相减 → Δ_f 门控 → 固定目标 → 损失反传 → 部署</b>")
node("brcdS0", "<b>② 正事实缓存</b><br>$$\\Omega^+,V^+,A^+,H^+,NLL_T$$<br><font style='font-size:8px;color:#526079'>Teacher 只读 / stop-gradient</font>")
add_node("brcdS0Minus", "<b>③ 反事实缓存</b><br>$$\\Omega^-,V^-,A^-$$<br><font style='font-size:8px;color:#526079'>非 Teacher 冻结模型只读</font>",
         224, 710.5, 156, 90,
         "rounded=1;whiteSpace=wrap;html=1;fillColor=#FAEEDA;strokeColor=#BA7517;strokeWidth=1.3;fontColor=#17243B;fontSize=10;spacing=2;align=left;verticalAlign=middle;")
node("brcdDecompose", "<b>④ 外部提取 d_r / d_c</b><br>$$\\d_r=\\tfrac12\\sum_q(\\Omega^+_q-\\Omega^-_q)(v^+_q+v^-_q)$$<br>$$\\d_c=\\tfrac12\\sum_q(\\Omega^+_q+\\Omega^-_q)(v^+_q-v^-_q)$$<br><font style='font-size:8px;color:#526079'>r=route（路由）非 direction；d_r=路由差异候选、d_c=内容差异候选，均不预设为需遗忘的知识/内容或纯事实</font>", x=420, w=240)
node("brcdS2", "<b>④ o_proj 映回残差流</b><br>$$C_r=W_O\\,\\mathrm{Concat}_h(d_r)$$<br>$$C_c=W_O\\,\\mathrm{Concat}_h(d_c)$$<br><font style='font-size:8px;color:#526079'>C_r/C_c = 可 patch 分量</font>", y=705, h=100)
add_node("brcdPatch", "<b>⑤ 旁路相减（冻结诊断）</b><br>$$\\widetilde H=H^+-\\alpha C$$<br>$$\\Delta_f=NLL(\\widetilde H)-NLL_T$$<br><font style='font-size:8px;color:#526079'>Δ_f&gt;0 仅表示原答案支持下降；主链保持原样</font>",
         895, 697, 180, 120,
         "rounded=1;whiteSpace=wrap;html=1;fillColor=#FAEEDA;strokeColor=#BA7517;strokeWidth=1.3;fontColor=#17243B;fontSize=10;spacing=2;align=left;verticalAlign=middle;")
node("brcdGate", "<b>⑥ Δ_f &gt; 0？</b><br>是：保留该层候选<br>否：跳过该层<br><font style='font-size:8px;color:#526079'>代码还需 s&gt;0、family 内唯一；严格失败 DIAGNOSTIC_KILL</font>", x=1100, y=697, w=180, h=120)
node("brcdTarget", "<b>⑥ 固定编辑目标</b><br>$$T=\\operatorname{stopgrad}(A^+-\\alpha C^*)$$<br><font style='font-size:8px;color:#526079'>A⁺ = 原始锚点</font>", x=1310, y=710, w=125, h=95)
node("brcdS5", "<b>⑧⑨ Student 激活内化与反传</b><br>沿 −αC* 远离原始锚点 A⁺，逼近编辑目标 T<br>$$\\mathcal{L}_{BRCD}=\\mathrm{MSE}(h_S^+,T)$$<br><font style='font-size:8px;color:#526079'>仅选定层 × 答案跨度；只更新 Student LoRA</font>", x=1465, y=690, w=260, h=135)
add_node("deployOut", "<b>⑩ Student 输出（遗忘后的模型）</b><br>部署仅保留 Student，正常单次前向<br><font style='font-size:9px;color:#526079'>无 Teacher、无 X⁻、无运行时 patch</font>",
         1770, 700, 300, 110,
         "rounded=1;whiteSpace=wrap;html=1;fillColor=#EAF3DE;strokeColor=#3B6D11;strokeWidth=1.3;fontSize=11;fontColor=#173404;arcSize=10;")
add_node("skipNote", "<b>否：跳过该层，不生成 T</b>", 1100, 824, 180, 25,
         "text;html=1;align=center;verticalAlign=middle;fontSize=9;fontColor=#993C1D;")

edge("brcdFlow0", value="② Ω⁺,V⁺", style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#BA7517;strokeWidth=1.4;endArrow=block;endFill=1;fontColor=#BA7517;fontSize=9;fontFamily=Helvetica;entryX=0;entryY=0.35;entryDx=0;entryDy=0;")
add_edge("brcdFlow0Minus", "brcdS0Minus", "brcdDecompose", "③ Ω⁻,V⁻", "#BA7517", dashed=False,
         entry="entryX=0;entryY=0.65;entryDx=0;entryDy=0;")
edge("brcdFlow1", value="④ d_r,d_c")
edge("brcdFlow2", target="brcdPatch", value="④ C_r,C_c")
add_edge("brcdFlow3", "brcdPatch", "brcdGate", "⑤ Δ_f", "#BA7517", dashed=False)
edge("brcdE1", value="是：C*")
edge("brcdFlow4", value="⑥ T")
add_edge("brcdSkip", "brcdGate", "skipNote", "否", "#993C1D", dashed=True)
add_edge("deployEdge", "brcdS5", "deployOut", "⑩ 保存 / 部署", "#3B6D11", dashed=False)
add_edge("plusCacheEdge", "tPred", "brcdS0", "② 正事实缓存", "#534AB7",
         points=[(1608, 180), (1608, 440), (18, 440), (18, 680), (127, 680)],
         entry="entryX=0.5;entryY=0;entryDx=0;entryDy=0;", exit_="exitX=1;exitY=0.5;exitDx=0;exitDy=0;")
add_edge("minusCacheEdge", "tDAttn", "brcdS0Minus", "③ O 旁路只读：Ω⁻,V⁻；A⁻ 由层输出补入", "#3B6D11",
         points=[(744, 630), (302, 630), (302, 690)],
         entry="entryX=0.5;entryY=0;entryDx=0;entryDy=0;", exit_="exitX=0.5;exitY=1;exitDx=0;exitDy=0;")

node("lossTitle", "<b>⑧ 激活内化与保留损失 → ⑨ 统一反向传播（ΔV=0 仅作未实现候选注释）</b>")
node("lossF", "<b>⑧ 远离原始锚点 A⁺的内化</b><br>$$\\mathcal{L}_{BRCD}=MSE(h_S^+,T)$$<br><font style='font-size:9px;color:#526079'>沿 −αC* 离开 A⁺，逼近 T=stopgrad(A⁺−αC*)；不是远离全部 Teacher 缓存</font>")
node("total", "<b>⑧ 总损失</b><br>$$\\mathcal{L}=0.1\\mathcal{L}_{BRCD}+0.1\\mathcal{L}_{neutral}+2.0\\mathcal{L}_R$$<br>$$\\mathcal{L}_{neutral}=\\mathcal{L}_{fact}+0.1\\mathcal{L}_{donor}+0.01\\mathcal{L}_{EOS}$$<br><font style='font-size:8px;color:#526079'>当前实现不含 ΔV=0</font>")
node("back", "<b>⑨ 统一反向传播</b><br>$$\\nabla_{\\theta_S}\\mathcal{L}$$<br><font style='font-size:8px;color:#526079'>仅更新 Student LoRA</font>")
add_node("deltaVNote", "<b>新方向候选约束（未接入现有代码）</b><br>$$\\Delta V=0$$<br><font style='font-size:9px;color:#993C1D'>若定义为 V⁺−V⁻=0，则 d_c=0，内容差分支消失；需先明确新定义，不能冒充当前损失。</font>",
         2019, 318, 495, 70,
         "rounded=1;whiteSpace=wrap;html=1;fillColor=#FCECEC;strokeColor=#C03535;strokeWidth=1.2;dashed=1;dashPattern=6 4;fontSize=10;fontColor=#6B1F1F;arcSize=10;")
edge("tToLossF", value="② A⁺ / H⁺（供目标构造）")
edge("sForgetToLossF", value="⑦ h_S⁺")
edge("sRetainToLossR", value="⑦ retain NLL")
edge("lossFToTotal", value="⑧ 0.1 L_BRCD")
edge("lossRToTotal", value="⑧ 2.0 L_R")
edge("totalToBack", value="⑨")

all_cells = cells()
for c in all_cells.values():
    if c.get("edge") == "1":
        for attr in ("source", "target"):
            ref = c.get(attr)
            if ref is not None and ref not in all_cells:
                raise RuntimeError(f"dangling edge {c.get('id')} {attr}={ref}")

required = {"teacherPanel", "studentPanel", "detailTeacherPanel", "brcdS0", "brcdS0Minus",
            "brcdPatch", "brcdGate", "brcdTarget", "deltaVNote", "deployOut"}
missing = required - set(all_cells)
if missing:
    raise RuntimeError(f"missing required nodes: {sorted(missing)}")
for forbidden in ("tDQKV", "tDRope", "EMwoLCWx5fO0WbYxm1HD-14", "F8cmC8Dgg72ofWX8FJ63-1"):
    if forbidden in all_cells:
        raise RuntimeError(f"forbidden leftover: {forbidden}")
if "\\pm" in all_cells["tPred"].get("value", ""):
    raise RuntimeError("Teacher cache still mixes positive and negative streams")
if "X⁻" in all_cells["sInput"].get("value", "").replace("不接收 X⁻", ""):
    raise RuntimeError("Student unexpectedly receives counterfactual input")

ET.indent(tree, space="  ")
tree.write(PATH, encoding="unicode", xml_declaration=False)
print(f"UPDATED {PATH}")
print(f"BACKUP  {BACKUP}")
print(f"NODES   {sum(1 for c in all_cells.values() if c.get('vertex') == '1')}")
print(f"EDGES   {sum(1 for c in all_cells.values() if c.get('edge') == '1')}")
