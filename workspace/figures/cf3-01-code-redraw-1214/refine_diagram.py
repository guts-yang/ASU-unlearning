#!/usr/bin/env python3
"""Apply source-preserving layout fixes after visual inspection."""
from pathlib import Path

path = Path(__file__).resolve().with_name("build_diagram.py")
text = path.read_text()
changes = []

def swap(old, new):
    global text
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected unique current content, got {count}: {old[:90]}")
    text = text.replace(old, new, 1)
    changes.append(old[:95])

swap('"fontSize=16;fontFamily=Arial;fontColor=#27313B;labelBackgroundColor=#FFFFFF;"',
     '"fontSize=16;fontFamily=Arial;fontColor=#27313B;labelBackgroundColor=#FFFFFF;jumpStyle=arc;jumpSize=8;"')
swap('p.node("forget", 75, 245, 280, 85,', 'p.node("forget", 75, 240, 280, 95,')
swap(r'p.node("retain", 75, 365, 280, 85, "TOFU 保留侧事实组", "按作者聚合；同一 donor 覆盖全部槽",',
     r'p.node("retain", 75, 350, 280, 105, "TOFU 保留侧事实组", "按作者聚合\n同一 donor 覆盖全部槽",')
swap(r'p.node("ids_" + tag, 465, y, 185, 95, "完整序列分词", f"ids(p + a_{tag})\nadd_special_tokens=True",',
     r'p.node("ids_" + tag, 465, y, 225, 95, "完整序列分词", f"ids(p + a_{tag})\n含模型特殊 token",')
swap('p.node("model_" + tag, 715, y - 8, 610, 111,', 'p.node("model_" + tag, 755, y - 8, 570, 111,')
swap(r'"out.logits[0] + out.hidden_states\n此处 logits 尚未做 Softmax"',
     r'"return (out.logits[0], out.hidden_states)\n此处 logits 尚未做 Softmax"')
swap(r'"独立于概率读出；最后一项为末层归一状态\n具体层内融合见第 2 页的源码结构"',
     r'"逐层读取；与概率读出分开\n末层条目的归一化以运行类为准"')
swap(r'"Concat 主 Δ 与控制 Δ\n控制矩阵 SVD → 投影残差 → ρ\n输出秩与分层统计，不据此更新模型"',
     r'"主 Δ、控制 Δ 各自 Concat\n仅控制矩阵 SVD → 投影残差 → ρ\n输出秩与分层统计，不据此更新模型"')
swap(r'p.node("prefix", 75, 1250, 330, 110, "同一配对的共同前缀", "重新取 io、ic；计算 divergence\n只输入 io[:k]，不把新答案提前给模型", "data",',
     r'p.node("prefix", 75, 1250, 330, 110, "C_k：同一配对首个分歧", "divergence(io, ic) → k\n构造 io[:k]，作为重新前向的共同前缀", "merge",')
swap('    p.edge("prefix_readout", "prefix", "readout", src=("diag", 92, 98))',
     '    p.edge("old_ids_prefix", "ids_old", "prefix", "io", points=[(578, 755), (15, 755), (15, 1230), (174, 1230)], exit=(.5, 1), entry=(.3, 0), src=("diag", 92, 96))\n'
     '    p.edge("cf_ids_prefix", "ids_cf", "prefix", "ic", points=[(435, 920), (435, 1218), (306, 1218)], exit=(0, 1), entry=(.7, 0), src=("diag", 92, 96))\n'
     '    p.edge("prefix_readout", "prefix", "readout", src=("diag", 92, 98))')
swap('    p.require_inputs("a05", ["contrast", "control_forward"])',
     '    p.require_inputs("prefix", ["ids_old", "ids_cf"])\n    p.require_inputs("a05", ["contrast", "control_forward"])')
for tag, y in (("q", 265), ("k", 400), ("v", 545)):
    swap(f'p.node("{tag}", 660, {y}, 195, 80, "{tag.upper()} 投影", "{tag}_proj → view / transpose",',
         f'p.node("{tag}", 660, {y}, 195, 95, "{tag.upper()} 投影", "{tag}_proj → view\\n→ transpose",')
swap('p.by_id[tag]["bbox"][1] + 40', 'p.by_id[tag]["bbox"][1] + p.by_id[tag]["bbox"][3] / 2')
swap('p.node("score", 1240, 315, 240, 100,', 'p.node("score", 1240, 295, 240, 135,')
swap('p.text("mask_label", 1500, 425, 150, 40,', 'p.text("mask_label", 1485, 285, 165, 40,')
swap('p.node("softmax", 1660, 325, 235, 105,', 'p.node("softmax", 1645, 315, 260, 120,')
swap('p.text("av_label", 1900, 433, 185, 35,', 'p.text("av_label", 1765, 452, 185, 35,')
swap(r'"transpose → contiguous → reshape\n[B, T, heads × d_head]"',
     r'"transpose → contiguous\n→ reshape [B, T, heads × d_head]"')
swap('p.text("res_a_label", 2255, 630, 205, 40,', 'p.text("res_a_label", 2250, 480, 205, 40,')
swap('p.edge("v_av", "repeat_v", "av", "V", points=[(1990, 585)],',
     'p.edge("v_av", "repeat_v", "av", "V", points=[(1215, 585), (1215, 640), (1990, 640)],')
swap('p.text("product_label", 1290, 1043, 230, 38,', 'p.text("product_label", 1070, 977, 245, 40,')
swap('p.text("res_b_label", 1770, 1047, 220, 35,', 'p.text("res_b_label", 1770, 905, 220, 35,')
swap('    p.edge("n_final_norm", "n_layers", "final_norm", src=("llama", 1007, 1045))',
     '    p.edge("layer_serial_output", "layer_out", "n_layers", "N 层串行循环后", points=[(2455, 998), (2455, 1200), (25, 1200), (25, 1353)], entry=(0, .5), src=("llama", 1007, 1045))\n'
     '    p.edge("n_final_norm", "n_layers", "final_norm", src=("llama", 1007, 1045))')
swap(r'p.node("forget", 75, 270, 300, 105, "inputs[\'forget\']",',
     r'p.node("forget", 75, 270, 300, 105, "inputs[\'forget\']",') if False else None
swap('p.node("forget", 75, 270, 300, 105,', 'p.node("forget", 75, 262, 300, 120,')
swap('p.node("retain", 75, 645, 300, 105,', 'p.node("retain", 75, 637, 300, 120,')
swap(r'"input_ids、attention_mask、labels\n不是 Z_old / Z_cf 配对"',
     r'"input_ids、attention_mask\nlabels\n不是 Z_old / Z_cf 配对"')
swap(r'"input_ids、attention_mask、labels\n与 forget 在 Dataset 层配批"',
     r'"input_ids、attention_mask\nlabels\n与 forget 在 Dataset 层配批"')
swap(r'p.text("sum_label", 2115, 615, 310, 65, "C_loss：L = α L_F + L_R\n不把预测分布直接相加", 19, True,',
     r'p.text("sum_label", 2285, 615, 190, 120, "C_loss\nL = α L_F + L_R\n不把预测分布\n直接相加", 18, True,')
swap('p.node("return", 2170, 755, 260, 135,', 'p.node("return", 2110, 755, 350, 135,')
swap('"- C_Δ 同时接收 h_old 与 h_cf，不将 Z_old/Z_cf 直接相减为激活，不将输入拼接。",',
     '"- C_Δ 同时接收 h_old 与 h_cf，不将 Z_old/Z_cf 直接相减为激活，不将输入拼接；C_k 同时接收 io 与 ic。",')
swap('"- 层数来自实际模型长度/配置，不沿用旧图硬编码的 16 层；末层 hidden_states 条目含 Final RMSNorm。",',
     '"- 层数来自实际模型长度/配置，不沿用旧图硬编码的 16 层；仓库 LLaMA 末层条目含 Final RMSNorm，CF3 的外部运行类需另核对。",')
path.write_text(text)
print(f"Applied {len(changes)} exact diagram-only fixes.")
