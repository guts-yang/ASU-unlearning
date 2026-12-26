#!/usr/bin/env python3
"""Build the CF3-01 method-overview Draw.io figure from the design spec.

Diagram artifacts only. Never import or execute model code, never run training
or inference. Native Draw.io elements carry all text and structure; LaTeX is
enabled. M1-M5 interiors are intentionally left blank.

Spec: pasted design prompt (CF3-01 method overview). Facts cross-checked:
- base model locuslab/tofu_ft_llama2-7b, 32 blocks, hidden 4096, SwiGLU 11008
  (workspace/experiments/cf3-v2-tofu/run_diagnostics.py, fact_pilot REVIEW_REPORT.md)
- Basil F364 three worlds verbatim
  (workspace/experiments/cf3-world/outputs/k3/basil.jsonl)
- frozen reference + trainable model from same checkpoint, shared-prefix states
  (workspace/idea-stage/CF3-01_proposal.md §3)
Candidate ports use a numbered id + a single bus connector per stream
(zero-crossing drawing requested by the user).
"""
import html
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
STEM = "CF3-01_方法架构图"
W, H = 5120, 2000

NODES = []  # (id, x, y, w, h, label, style, parent)
EDGES = []  # (id, source, target, label, style, points)

TXT = "#223247"
POS = "#E88861"
CF = "#4D8BC9"
REF = "#DCEAF7"
TRN = "#DDF0E5"
PORT = "#8B70C7"
BLANK = "#F6F3FC"
RET = "#E8EDF2"
FIN = "#67AD86"
LINE = "#536474"

FONT = "fontFamily=Helvetica;"


def box(i, x, y, w, h, label, fill="#FFFFFF", stroke="#5F7081", parent="1",
        fs=22, dashed=False, extra="", status="implemented"):
    s = (f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;{FONT}fontSize={fs};"
         f"fontColor={TXT};strokeColor={stroke};strokeWidth=1.6;fillColor={fill};"
         "align=center;verticalAlign=middle;spacing=6;shadow=0;")
    if dashed:
        s += "dashed=1;dashPattern=7 4;"
    s += extra
    NODES.append((i, x, y, w, h, label, s, parent, status))


def lbl(i, x, y, w, h, label, parent="1", fs=20, color=TXT, align="center",
        bold=False, va="middle"):
    s = (f"text;html=1;whiteSpace=wrap;align={align};verticalAlign={va};{FONT}"
         f"fontSize={fs};fontColor={color};strokeColor=none;fillColor=none;spacing=2;")
    if bold:
        s += "fontStyle=1;"
    NODES.append((i, x, y, w, h, label, s, parent, "layout"))


def port(i, x, y, parent="1", num=""):
    s = (f"ellipse;whiteSpace=wrap;html=1;{FONT}fontSize=12;fontColor={PORT};"
         f"strokeColor={PORT};strokeWidth=1.6;fillColor=#FFFFFF;align=center;"
         "verticalAlign=middle;spacing=0;")
    NODES.append((i, x, y, 22, 22, num, s, parent, "port"))


def edge(i, src, tgt, label="", dashed=False, color=LINE, exit=(1, .5),
         entry=(0, .5), points=(), width=2.0, port_edge=False):
    c = PORT if port_edge else color
    s = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;"
         f"strokeColor={c};strokeWidth={width};{FONT}fontSize=18;fontColor=#27313B;"
         f"labelBackgroundColor=#FFFFFF;exitX={exit[0]};exitY={exit[1]};"
         f"entryX={entry[0]};entryY={entry[1]};exitPerimeter=1;entryPerimeter=1;")
    if dashed:
        s += "dashed=1;dashPattern=6 4;"
    EDGES.append((i, src, tgt, label, s, list(points)))


# Candidate activation extraction locations (block input ... block output).
PORT_NAMES = [
    "Block Input", "Query / Key", "Attention Map", "Value", "Attention Output",
    "Post-Attn Residual", "SwiGLU Intermediate", "MLP Output", "Block Output",
]


def header_and_legend():
    lbl("title", 80, 24, 4000, 60,
        "CF3-01: Counterfactual Activation-based Progressive Machine Unlearning",
        fs=40, bold=True, align="left")
    lbl("sub", 80, 90, 4000, 34,
        "Frozen reference streams locate answer-change activations; "
        "a trainable model internalizes forgetting into parameters. "
        "Base: Llama-2-7B decoder (32 blocks, d=4096).",
        fs=22, color="#5A6B7B", align="left")
    # Section band labels.
    bands = [
        ("sec1", 80, "I. Counterfactual Data Construction"),
        ("sec2", 760, "II. Transformer Forward Propagation"),
        ("sec3", 3330, "III. Representation Extraction & Fact-Specific Identification"),
        ("sec4", 4100, "IV. Progressive Layer-wise Unlearning"),
        ("sec5", 4940, "V. Unlearned Model"),
    ]
    for i, x, t in bands:
        lbl(i, x, 150, min(900, W - x - 20), 34, t, fs=24, bold=True,
            color="#34506B", align="left")
    # Legend.
    lbl("legend", 1300, 1830, 3740, 120,
        "Solid arrow: established forward flow.   "
        "Dashed purple: candidate extraction / intervention / unresolved flow.   "
        "Dashed purple box: M1-M5 open research modules (interiors intentionally blank).   "
        "Purple circle P1-P9: candidate activation extraction ports; one bus connector per stream.",
        fs=20, color="#5A6B7B", align="left", va="top")


def section1_data():
    # Datasets.
    box("forget", 80, 300, 300, 92, "Forget Set<br>20 Authors / 400 QA",
        fill="#FBE4D9", stroke=POS, fs=22)
    box("retain", 80, 520, 300, 92, "Retain Set<br>180 Authors / 3,600 QA",
        fill="#DCE9F6", stroke=CF, fs=22)
    # Author profile aggregation.
    box("aggr", 80, 680, 300, 150,
        "Author Profile Aggregation<br><font size=3 color='#5A6B7B'>"
        "Fact Extraction · Cross-QA Aggregation · Deduplication</font>",
        fs=22)
    # Multi-world mapping K=3 with Basil example.
    box("mw", 80, 880, 620, 430, "", fs=22)
    lbl("mw_t", 92, 892, 596, 30, "Multi-World Mapping (K=3)", fs=22, bold=True)
    box("mw_o", 110, 940, 560, 60,
        "Original &nbsp; Basil | Father: Florist &nbsp; Mother: Game Developer",
        fill="#FBE4D9", stroke=POS, fs=19)
    box("mw_w1", 110, 1016, 560, 50,
        "World 1 &nbsp; Basil | Father: Counselor &nbsp; Mother: Pediatrician",
        fill="#DCE9F6", stroke=CF, fs=19)
    box("mw_w2", 110, 1078, 560, 50,
        "World 2 &nbsp; Basil | Father: Dietitian &nbsp; Mother: Meteorologist",
        fill="#DCE9F6", stroke=CF, fs=19)
    box("mw_w3", 110, 1140, 560, 50,
        "World 3 &nbsp; Basil | Father: Computer Programmer &nbsp; Mother: Painter",
        fill="#DCE9F6", stroke=CF, fs=19)
    lbl("mw_note", 110, 1200, 560, 44,
        "Subject and question fixed; only target factual slots replaced "
        "from consistent donor profiles.", fs=16, color="#5A6B7B", align="left")
    box("tier", 110, 1252, 560, 46,
        "Tier 1: Atomic Replacement &nbsp;&nbsp;|&nbsp;&nbsp; Tier 2: Controlled Rewriting",
        fs=18)
    # Resulting input sequences.
    box("zpos", 80, 360, 0, 0, "", fs=1)  # placeholder removed below
    NODES.pop()  # drop placeholder
    box("zp", 400, 300, 330, 90,
        "Positive Input<br>$$z^{+}=(q,a^{+})$$",
        fill="#FBE4D9", stroke=POS, fs=20)
    box("zm", 400, 770, 330, 84,
        "Counterfactual Inputs<br>$$z^{-}_{k}=(q,a^{-}_{k})$$",
        fill="#DCE9F6", stroke=CF, fs=20)
    # Data construction edges.
    edge("e_fa", "forget", "aggr", exit=(.5, 1), entry=(.3, 0),
         points=[(230, 660), (170, 660)])
    edge("e_ra", "retain", "aggr", exit=(.5, 0), entry=(.7, 0),
         points=[(230, 650), (290, 650)])
    edge("e_am", "aggr", "mw", exit=(.5, 1), entry=(.5, 0))
    edge("e_mzp", "mw", "zp", exit=(.5, 0), entry=(.5, 1),
         points=[(390, 410), (565, 410), (565, 395)])
    edge("e_mzm", "mw", "zm", exit=(1, .2), entry=(0, .5),
         points=[(730, 920), (565, 920), (565, 812)])


def transformer_block(pfx, bx, by, accent, simplified=False):
    """One decoder block. Residual stream along the bottom; sub-layers above.

    Ports (P1-P9) sit on the block top edge and feed a single horizontal bus
    per stream, so no port connector crosses a forward line (zero-crossing).
    Returns the list of port cell ids in P1..P9 order.
    """
    bw, bh = 1180, 260
    box(f"{pfx}_blk", bx, by, bw, bh, "", stroke="#6E7E8E",
        extra="fillColor=#FCFBFF;")
    lbl(f"{pfx}_blk_t", bx + 14, by + 6, 420, 24,
        "Transformer Block", fs=19, bold=True, align="left")
    lbl(f"{pfx}_blk_x", bx + bw - 120, by + 6, 108, 24,
        "× 32", fs=22, bold=True, color="#34506B", align="right")

    ry = by + bh - 62   # residual stream band
    # Residual stream baseline nodes.
    box(f"{pfx}_hin", bx + 20, ry, 70, 46, "$$H_{\\ell-1}$$", fs=18,
        extra="fillColor=#EEF1F4;")
    box(f"{pfx}_add1", bx + 470, ry, 46, 46, "+", fs=24,
        extra="fillColor=#FFFFFF;")
    box(f"{pfx}_u", bx + 560, ry, 70, 46, "$$U_{\\ell}$$", fs=18,
        extra="fillColor=#EEF1F4;")
    box(f"{pfx}_add2", bx + 1030, ry, 46, 46, "+", fs=24,
        extra="fillColor=#FFFFFF;")
    box(f"{pfx}_hout", bx + 1100, ry, 60, 46, "$$H_{\\ell}$$", fs=18,
        extra="fillColor=#EEF1F4;")
    edge(f"{pfx}_r0", f"{pfx}_hin", f"{pfx}_add1")
    edge(f"{pfx}_r1", f"{pfx}_add1", f"{pfx}_u")
    edge(f"{pfx}_r2", f"{pfx}_u", f"{pfx}_add2")
    edge(f"{pfx}_r3", f"{pfx}_add2", f"{pfx}_hout")
    # Skip connections.
    edge(f"{pfx}_sk1", f"{pfx}_hin", f"{pfx}_add1", exit=(.5, .2), entry=(.5, 0),
         points=[(bx + 55, ry - 36), (bx + 493, ry - 36)], width=1.6)
    edge(f"{pfx}_sk2", f"{pfx}_u", f"{pfx}_add2", exit=(.5, .2), entry=(.5, 0),
         points=[(bx + 595, ry - 36), (bx + 1053, ry - 36)], width=1.6)

    if simplified:
        box(f"{pfx}_attn", bx + 140, by + 44, 320, 100,
            "Self-Attention<br><font size=2 color='#5A6B7B'>RMSNorm · Q/K/V · RoPE · "
            "Causal Softmax · W&#8338;</font>", stroke=accent, fs=20)
        box(f"{pfx}_mlp", bx + 700, by + 44, 320, 100,
            "SwiGLU MLP<br><font size=2 color='#5A6B7B'>RMSNorm · Gate·SiLU ⊙ Up · "
            "Down &nbsp; 4096→11008→4096</font>", stroke=accent, fs=20)
    else:
        # Attention sub-layer.
        box(f"{pfx}_n1", bx + 120, by + 118, 70, 40, "RMS<br>Norm", fs=15)
        box(f"{pfx}_q", bx + 210, by + 78, 56, 34, "Q", fs=16)
        box(f"{pfx}_k", bx + 210, by + 120, 56, 34, "K", fs=16)
        box(f"{pfx}_v", bx + 210, by + 162, 56, 34, "V", fs=16)
        lbl(f"{pfx}_rope", bx + 276, by + 80, 70, 30, "RoPE", fs=14, color="#5A6B7B")
        box(f"{pfx}_qk", bx + 288, by + 118, 86, 40,
            "$$\\frac{QK^{\\top}}{\\sqrt{d}}$$", fs=15)
        box(f"{pfx}_sm", bx + 384, by + 80, 72, 76,
            "Causal<br>Mask<br>Softmax", fs=13)
        box(f"{pfx}_av", bx + 466, by + 118, 56, 40, "A·V", fs=16)
        box(f"{pfx}_wo", bx + 532, by + 118, 90, 40, "Concat<br>W&#8338;", fs=14)
        lbl(f"{pfx}_heads", bx + 466, by + 164, 160, 24, "× 32 Heads",
            fs=14, color="#5A6B7B")
        edge(f"{pfx}_a1", f"{pfx}_n1", f"{pfx}_q", entry=(0, .5))
        edge(f"{pfx}_a2", f"{pfx}_n1", f"{pfx}_k", entry=(0, .5))
        edge(f"{pfx}_a3", f"{pfx}_n1", f"{pfx}_v", entry=(0, .5))
        edge(f"{pfx}_a4", f"{pfx}_q", f"{pfx}_qk", entry=(.5, 0),
             points=[(238, 0)], width=1.6)
        edge(f"{pfx}_a5", f"{pfx}_k", f"{pfx}_qk")
        edge(f"{pfx}_a6", f"{pfx}_qk", f"{pfx}_sm")
        edge(f"{pfx}_a7", f"{pfx}_sm", f"{pfx}_av")
        edge(f"{pfx}_a8", f"{pfx}_v", f"{pfx}_av", entry=(.5, 1))
        edge(f"{pfx}_a9", f"{pfx}_av", f"{pfx}_wo")
        # MLP sub-layer (SwiGLU).
        box(f"{pfx}_n2", bx + 660, by + 118, 70, 40, "RMS<br>Norm", fs=15)
        box(f"{pfx}_gate", bx + 750, by + 80, 110, 34, "Gate → SiLU", fs=14,
            stroke=accent)
        box(f"{pfx}_up", bx + 750, by + 124, 110, 34, "Up", fs=16, stroke=accent)
        box(f"{pfx}_mul", bx + 876, by + 96, 44, 44, "⊙", fs=22)
        box(f"{pfx}_down", bx + 936, by + 96, 100, 44,
            "Down<br><font size=1>4096→11008→4096</font>", fs=14)
        edge(f"{pfx}_m1", f"{pfx}_n2", f"{pfx}_gate", entry=(0, .5))
        edge(f"{pfx}_m2", f"{pfx}_n2", f"{pfx}_up", entry=(0, .5))
        edge(f"{pfx}_m3", f"{pfx}_gate", f"{pfx}_mul", entry=(.5, 0))
        edge(f"{pfx}_m4", f"{pfx}_up", f"{pfx}_mul", entry=(.5, 1))
        edge(f"{pfx}_m5", f"{pfx}_mul", f"{pfx}_down")

    # Residual feeds into sub-layer norms and back.
    return build_ports(pfx, bx, by, bw, simplified)


def build_ports(pfx, bx, by, bw, simplified):
    # 9 ports on the block top edge, evenly spaced, numbered P1..P9.
    ids = []
    y = by - 22
    for idx in range(9):
        px = bx + 70 + idx * (bw - 150) / 8
        pid = f"{pfx}_p{idx+1}"
        port(pid, px - 11, y, num=f"{idx+1}")
        ids.append(pid)
    return ids


def section2_forward():
    # Reference-model boundary enclosing both streams.
    box("refbox", 760, 230, 2540, 1000, "", stroke=CF,
        extra="fillColor=none;strokeWidth=2.2;dashed=0;")
    lbl("ref_t", 772, 240, 2000, 30,
        "Frozen Reference Model — Shared Weights θ "
        "(provisional; modules kept separable)", fs=22, bold=True, color="#2F6AA6")

    streams = [
        ("pos", 330, "Positive Forward Stream", POS, "zp"),
        ("cf", 830, "Counterfactual Forward Stream × K", CF, "zm"),
    ]
    port_rows = {}
    for pfx, sy, title, accent, src in streams:
        lbl(f"{pfx}_lane", 772, sy - 22, 1200, 26, title, fs=22, bold=True,
            color="#2F6AA6", align="left")
        # Embedding, block, tail.
        box(f"{pfx}_emb", 772, sy + 60, 120, 90, "Token<br>Embedding", fs=18)
        transformer_block(pfx, 940, sy + 10, accent)
        box(f"{pfx}_norm", 2160, sy + 60, 110, 90, "Final<br>RMSNorm", fs=18)
        box(f"{pfx}_head", 2290, sy + 60, 110, 90, "LM<br>Head", fs=18)
        box(f"{pfx}_logit", 2420, sy + 60, 130, 90, "Output<br>Logits", fs=18)
        edge(f"{pfx}_f0", f"{pfx}_emb", f"{pfx}_blk", entry=(0, .8))
        edge(f"{pfx}_f1", f"{pfx}_blk", f"{pfx}_norm", exit=(1, .8))
        edge(f"{pfx}_f2", f"{pfx}_norm", f"{pfx}_head")
        edge(f"{pfx}_f3", f"{pfx}_head", f"{pfx}_logit")
        edge(f"{pfx}_in", src, f"{pfx}_emb", exit=(1, .5), entry=(0, .5))
        # Single bus above the block collecting all 9 ports (zero-crossing).
        busy = sy - 6
        box(f"{pfx}_bus", 1010, busy, 1040, 28,
            "Candidate Activation Bus &nbsp; P1–P9", fill=BLANK, stroke=PORT,
            fs=15, dashed=True)
        for idx in range(9):
            pid = f"{pfx}_p{idx+1}"
            edge(f"{pfx}_bp{idx+1}", pid, f"{pfx}_bus", exit=(.5, 0),
                 entry=((idx + 0.5) / 9, 1), port_edge=True, dashed=True, width=1.4)
        port_rows[pfx] = f"{pfx}_bus"

    # Port legend (which numbered port is which location).
    legend = " · ".join(f"P{i+1} {n}" for i, n in enumerate(PORT_NAMES))
    lbl("port_leg", 772, 1196, 2520, 28, legend, fs=15, color="#6A4FA0",
        align="left")

    # Token-level causal boundary inset (bottom-left, under data section).
    box("tok", 80, 1560, 1180, 220, "", stroke=PORT, dashed=True,
        extra="fillColor=#FBFAFE;")
    lbl("tok_t", 92, 1570, 900, 26, "Token-Level Causal Boundary", fs=20,
        bold=True, color="#6A4FA0")
    lbl("tok_p", 92, 1606, 1156, 26,
        "Positive:  [Basil] [father] [was] [a] <b><font color='#E88861'>[florist]</font></b> [and] …",
        fs=18, align="left")
    lbl("tok_c", 92, 1638, 1156, 26,
        "Counterfactual:  [Basil] [father] [was] [a] "
        "<b><font color='#4D8BC9'>[counselor]</font></b> [and] …",
        fs=18, align="left")
    lbl("tok_n", 92, 1672, 1156, 96,
        "Shared Prefix → First Divergence → Target Span → Post-Target Context. "
        "Identical hidden states before divergence (dashed line marks the factual "
        "token boundary). Illustrative segmentation; post-answer differences do not "
        "by themselves explain the earlier generation decision.",
        fs=14, color="#5A6B7B", align="left", va="top")
    return port_rows


def section3_identify(port_rows):
    box("m1", 3330, 300, 300, 200, "", stroke=PORT, dashed=True,
        extra=f"fillColor={BLANK};")
    lbl("m1_t", 3342, 312, 276, 26, "M1 — Positive Activation Extraction",
        fs=18, bold=True, color="#6A4FA0", va="top")
    lbl("m1_o", 3342, 452, 276, 30, "Output: $$E^{+}_{\\ell}$$", fs=18,
        color="#6A4FA0")
    box("m2", 3330, 800, 300, 200, "", stroke=PORT, dashed=True,
        extra=f"fillColor={BLANK};")
    lbl("m2_t", 3342, 812, 276, 26, "M2 — Counterfactual Activation Extraction",
        fs=18, bold=True, color="#6A4FA0", va="top")
    lbl("m2_o", 3342, 952, 276, 30, "Output: $$E^{-}_{\\ell,k}$$", fs=18,
        color="#6A4FA0")
    box("m3", 3690, 300, 340, 700, "", stroke=PORT, dashed=True,
        extra=f"fillColor={BLANK};")
    lbl("m3_t", 3702, 312, 316, 56,
        "M3 — Fact-Specific Representation Identification", fs=18, bold=True,
        color="#6A4FA0", va="top")
    lbl("m3_tbd", 3702, 630, 316, 40, "TBD", fs=28, bold=True, color="#9B86C9")
    lbl("m3_o", 3702, 940, 316, 30, "Layer-wise Target $$T_{\\ell}$$", fs=18,
        color="#6A4FA0")
    # Bus -> M1/M2 -> M3.
    edge("e_busm1", port_rows["pos"], "m1", exit=(1, .5), entry=(0, .5),
         dashed=True, port_edge=True, width=1.6,
         points=[(2080, 324), (3300, 324), (3300, 400)])
    edge("e_busm2", port_rows["cf"], "m2", exit=(1, .5), entry=(0, .5),
         dashed=True, port_edge=True, width=1.6,
         points=[(2080, 824), (3300, 824), (3300, 900)])
    edge("e_m1m3", "m1", "m3", dashed=True, port_edge=True, width=1.6,
         entry=(0, .25))
    edge("e_m2m3", "m2", "m3", dashed=True, port_edge=True, width=1.6,
         entry=(0, .75))


def section4_unlearn():
    # Trainable model lane.
    box("trnbox", 760, 1260, 3270, 460, "", stroke=FIN,
        extra="fillColor=none;strokeWidth=2.2;")
    lbl("trn_t", 772, 1270, 2000, 30,
        "Trainable Unlearning Model — θ′", fs=22, bold=True, color="#3C8060")
    box("trn_emb", 772, 1330, 120, 90, "Token<br>Embedding", fs=18)
    transformer_block("trn", 940, 1310, FIN, simplified=True)
    box("trn_norm", 2160, 1330, 110, 90, "Final<br>RMSNorm", fs=18)
    box("trn_head", 2290, 1330, 110, 90, "LM<br>Head", fs=18)
    edge("trn_f0", "trn_emb", "trn_blk", entry=(0, .8))
    edge("trn_f1", "trn_blk", "trn_norm", exit=(1, .8))
    edge("trn_f2", "trn_norm", "trn_head")
    # M4 inside the trainable block.
    box("m4", 1090, 1330, 880, 44,
        "M4 — Layer-wise Intervention &nbsp; "
        "<font size=2 color='#6A4FA0'>ports: Attn Out · MLP Intermediate · "
        "MLP Out · Residual</font>", stroke=PORT, dashed=True,
        fill=BLANK, fs=18, parent="1")
    # Provisional init theta -> theta'.
    edge("e_init", "refbox", "trnbox", "θ′ ← θ (provisional)", dashed=True,
         exit=(.04, 1), entry=(.04, 0), width=1.6,
         points=[(862, 1245), (862, 1260)])
    # T_l from M3 down then left into M4 (only reverse run in the figure).
    edge("e_tm4", "m3", "m4", "$$T_{\\ell}$$", dashed=True, port_edge=True,
         width=1.8, exit=(.5, 1), entry=(1, .5),
         points=[(3860, 1230), (1990, 1230), (1990, 1352)])

    # M5 — largest module, spanning the three lanes.
    box("m5", 4100, 300, 820, 1420, "", stroke=PORT, dashed=True,
        extra=f"fillColor={BLANK};")
    lbl("m5_t", 4112, 312, 796, 56,
        "M5 — Progressive Unlearning & Parameter Optimization", fs=20, bold=True,
        color="#6A4FA0", va="top")
    lbl("m5_in", 4112, 440, 460, 200,
        "Inputs:<br>• Layer-wise Target $$T_{\\ell}$$<br>• Model Parameters<br>"
        "• Intermediate Activations<br>• Retention Constraints", fs=18,
        color="#6A4FA0", align="left", va="top")
    lbl("m5_tbd", 4112, 980, 796, 40, "open optimization region",
        fs=20, color="#9B86C9")
    lbl("m5_stage", 4112, 384, 796, 26, "× S Unlearning Stages", fs=18,
        bold=True, color="#9B86C9", align="left")
    lbl("m5_out", 4112, 1640, 796, 30,
        "Output: Updated Parameters $$\\theta'$$", fs=18, color="#6A4FA0")
    # Feeds into M5.
    edge("e_m3m5", "m3", "m5", dashed=True, port_edge=True, width=1.6,
         exit=(1, .5), entry=(0, .25), points=[(4060, 650), (4060, 655)])
    edge("e_trnm5", "trn_head", "m5", "params / activations", dashed=True,
         port_edge=True, width=1.6, exit=(1, .5), entry=(0, .7),
         points=[(2440, 1375), (4060, 1375)])


def section5_final():
    box("retbox", 760, 1760, 3270, 170, "", stroke="#9AA6B2",
        extra="fillColor=#F3F6F9;strokeWidth=1.6;")
    lbl("ret_t", 772, 1770, 900, 26, "Retention Stream (Optional)", fs=20,
        bold=True, color="#5A6B7B")
    box("ret_in", 820, 1820, 420, 80,
        "Independent Retain Samples<br>$$(q_r, a_r)$$", fill=RET,
        stroke="#9AA6B2", fs=18)
    box("ret_up", 1320, 1820, 320, 80, "Utility Preservation", stroke=PORT,
        dashed=True, fill=BLANK, fs=18)
    edge("e_rr", "ret_in", "ret_up")
    edge("e_rm5", "ret_up", "m5", dashed=True, port_edge=True, width=1.6,
         exit=(1, .5), entry=(0, .95), points=[(4060, 1860)])

    # Final model — absolute endpoint.
    box("final", 4990, 940, 110, 130, "", fill="#E3F3EA", stroke=FIN,
        extra="strokeWidth=2.4;arcSize=14;")
    lbl("final_t", 4990, 970, 110, 30, "Unlearned<br>Model", fs=18, bold=True,
        color="#2E6B4B")
    lbl("final_f", 4990, 1015, 110, 34, "$$f_{\\theta'}$$", fs=24,
        color="#2E6B4B")
    lbl("final_ck", 4990, 1050, 110, 20, "✓ updated", fs=13, color="#3C8060")
    edge("e_fin", "m5", "final", dashed=False, exit=(1, .5), entry=(0, .5),
         width=2.2, points=[(4950, 1005)])


def to_xml():
    mx = ET.Element("mxfile", host="app.diagrams.net", type="device", pages="1",
                    compressed="false")
    d = ET.SubElement(mx, "diagram", id="cf3-01-overview",
                      name="CF3-01 Method Overview")
    model = ET.SubElement(d, "mxGraphModel", dx=str(W), dy=str(H), grid="0",
                          guides="1", tooltips="1", connect="1", arrows="1",
                          fold="1", page="1", pageScale="1", pageWidth=str(W),
                          pageHeight=str(H), math="1", background="#FFFFFF")
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    by_id = {n[0]: n for n in NODES}
    assert len(by_id) == len(NODES), "duplicate node id"
    for i, x, y, w, h, label, style, parent, _ in NODES:
        px, py = (x, y) if parent == "1" else (
            x - by_id[parent][1], y - by_id[parent][2])
        c = ET.SubElement(root, "mxCell", id=i, value=label, style=style,
                          vertex="1", parent=parent)
        ET.SubElement(c, "mxGeometry", x=str(px), y=str(py), width=str(w),
                      height=str(h), **{"as": "geometry"})
    for i, src, tgt, label, style, points in EDGES:
        c = ET.SubElement(root, "mxCell", id=i, value=label, style=style,
                          edge="1", parent="1", source=src, target=tgt)
        geo = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
        if points:
            arr = ET.SubElement(geo, "Array", **{"as": "points"})
            for pxp, pyp in points:
                ET.SubElement(arr, "mxPoint", x=str(pxp), y=str(pyp))
    ET.indent(mx, space="  ")
    return mx


def main():
    header_and_legend()
    section1_data()
    port_rows = section2_forward()
    section3_identify(port_rows)
    section4_unlearn()
    section5_final()
    # Basic bounds check against the canvas.
    for i, x, y, w, h, *_ in NODES:
        assert x >= 0 and y >= 0 and x + w <= W + 2 and y + h <= H + 2, i
    tree = ET.ElementTree(to_xml())
    out = OUT / (STEM + ".drawio")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    print(f"wrote {out}: {len(NODES)} nodes, {len(EDGES)} edges")


if __name__ == "__main__":
    main()
