"""Generate the required CF3-01 semantic-pairs figures from analysis CSVs.

Read-only over the pipeline outputs; writes PNGs into the same run directory.
Main readout is layer 16 (zero-indexed), suffix site. Other sites/layers are
shown only as exploratory panels.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "full"
PRIMARY = 16
NAMES = ["U", "S", "R", "I"]
COLORS = {"U": "#1f77b4", "S": "#ff7f0e", "R": "#2ca02c", "I": "#d62728"}
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def mean_finite(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else np.nan


def main():
    effects = pd.read_csv(HERE / "effects.csv")
    controls = pd.read_csv(HERE / "controls.csv")
    stability = pd.read_csv(HERE / "stability.csv")
    heldout = pd.read_csv(HERE / "heldout.csv")
    layers = pd.read_csv(HERE / "layer_summary.csv")
    n_layers = int(layers["layer"].max()) + 1
    primary = PRIMARY if PRIMARY < n_layers else n_layers // 2

    # --- Fig 1: U/S/R/I norm trajectories over all 32 layers ---
    primary_df = layers[layers["site"] == "suffix"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k in NAMES:
        ax.plot(primary_df["layer"], primary_df["norm_" + k], color=COLORS[k],
                lw=1.8, label=k)
    ax.axvline(primary, color="black", ls="--", lw=1, alpha=0.6,
               label=f"main readout L{primary}")
    ax.set(xlabel="Layer (0-indexed)", ylabel="Mean ‖component‖",
           title="Fig1  U/S/R/I norm across 32 layers (suffix readout)")
    ax.legend(ncol=5, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig1_component_norms_by_layer.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, site in zip(axes, ("prompt", "answer", "suffix")):
        d = layers[layers["site"] == site]
        for k in NAMES:
            ax.plot(d["layer"], d["norm_" + k], color=COLORS[k], lw=1.4, label=k)
        ax.axvline(primary, color="black", ls="--", lw=0.8, alpha=0.5)
        ax.set_title(f"site = {site}" + (" (primary)" if site == "suffix" else " (exploratory)"))
        ax.set_xlabel("Layer (0-indexed)")
    axes[0].set_ylabel("Mean ‖component‖")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Fig1b  Norm trajectories by readout site")
    fig.tight_layout()
    fig.savefig(HERE / "fig1b_component_norms_by_site.png")
    plt.close(fig)

    # --- Fig 2: pairwise cosine heatmap among U/S/R/I ---
    e = effects[(effects["site"] == "suffix") & (effects["layer"] == primary)]
    mat = np.eye(4)
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            v = mean_finite(e["cos_" + a + b])
            j = NAMES.index(b)
            mat[i, j] = v
            mat[j, i] = v
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(4), NAMES)
    ax.set_yticks(range(4), NAMES)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(mat[i, j]) > 0.5 else "black")
    ax.set_title(f"Fig2  Component cosine heatmap (L{primary}, suffix)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(HERE / "fig2_component_cosine_heatmap.png")
    plt.close(fig)

    # --- Fig 3: true I norm vs two double-error placebos ---
    c = controls[(controls["site"] == "suffix") & (controls["layer"] == primary)]
    true_i = mean_finite(e["norm_I"])
    groups = ["true", "same_words", "same_questions"]
    bar = [true_i,
           mean_finite(c[c["control"] == "same_words"]["null_norm"]),
           mean_finite(c[c["control"] == "same_questions"]["null_norm"])]
    labels = ["true four-cell\nI norm", "same-word double-error\n(foils swapped)",
              "same-question double-error\n(anchor as answer)"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.arange(3)
    ax.bar(x, bar, color=[COLORS["I"], "#8c8c8c", "#bdbdbd"], width=0.6)
    ax.bar_label(ax.containers[0], fmt="%.4f", padding=3)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Mean ‖I‖")
    ax.set_title(f"Fig3  I norm: real fact vs two double-error controls (L{primary}, suffix)")
    fig.tight_layout()
    fig.savefig(HERE / "fig3_i_norm_vs_placebos.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for kind, color in (("same_words", "#1f77b4"), ("same_questions", "#ff7f0e")):
        d = c[c["control"] == kind].groupby("layer")["null_norm"].mean().reset_index()
        ax.plot(d["layer"], d["null_norm"], color=color,
                lw=1.5, label=f"null: {kind}")
    et = e.groupby("layer")["norm_I"].mean().reset_index()
    ax.plot(et["layer"], et["norm_I"], color=COLORS["I"], lw=2, label="true I")
    ax.axvline(primary, color="black", ls="--", lw=0.9, alpha=0.6)
    ax.set(xlabel="Layer (0-indexed)", ylabel="Mean ‖I‖",
           title="Fig3b  I norm vs placebos across layers (suffix)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig3b_i_norm_vs_placebos_by_layer.png")
    plt.close(fig)

    # --- Fig 4: directional stability across templates / foils / both ---
    s = stability[(stability["site"] == "suffix") & (stability["layer"] == primary)]
    kinds = ["template", "foil", "both"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    width = 0.24
    x = np.arange(3)
    for ki, k in enumerate(NAMES):
        vals = [mean_finite(s[s["change"] == ch][k]) for ch in kinds]
        ax.bar(x + (ki - 1.5) * width, vals, width, color=COLORS[k], label=k)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, ["template only", "foil only", "both changed"], fontsize=9)
    ax.set_ylabel("Mean cosine of component")
    ax.set_title(f"Fig4  Directional stability under template/foil holdout (L{primary}, suffix)")
    ax.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig4_directional_stability.png")
    plt.close(fig)

    # --- Fig 5: readout-site comparison at the primary layer ---
    r = layers[layers["layer"] == primary]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.arange(3)
    for ki, k in enumerate(NAMES):
        vals = [mean_finite(r[r["site"] == site]["norm_" + k])
                for site in ("prompt", "answer", "suffix")]
        ax.bar(x + (ki - 1.5) * width, vals, width, color=COLORS[k], label=k)
    ax.set_xticks(x, ["prompt", "answer", "suffix"])
    ax.set_ylabel(f"Mean ‖component‖ (L{primary})")
    ax.set_title("Fig5  Component norms by readout site")
    ax.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig5_readout_site_comparison.png")
    plt.close(fig)

    # --- Fig 6: T0 -> T2 holdout validation ---
    hd = heldout[(heldout["site"] == "suffix") & (heldout["layer"] == primary)]
    anchors = sorted(hd["x"].unique())
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(anchors))
    keys = [("cos_true", COLORS["I"], "matched four-cell"),
            ("cos_same_words", "#8c8c8c", "same-word double-error"),
            ("cos_same_questions", "#bdbdbd", "same-question double-error")]
    for ki, (key, color, label) in enumerate(keys):
        vals = [mean_finite(hd[hd["x"] == a][key]) for a in anchors]
        ax.bar(x + (ki - 1) * width, vals, width, color=color, label=label)
        for xi, v in zip(x + (ki - 1) * width, vals):
            ax.text(xi, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, anchors, fontsize=9)
    ax.set_ylabel("Cosine with T0 reference direction")
    ax.set_title(f"Fig6  T0→T2 heldout foil validation (L{primary}, suffix)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig6_heldout_validation.png")
    plt.close(fig)

    # --- Fig 7: mastery counts by group and template ---
    mastery = pd.read_csv(HERE / "mastery.csv")
    groups = ["anchor", "relative", "retain"]
    counts = [[int(mastery[(mastery["group"] == g) & mastery["qid"].str.endswith(f"T{t}")]["mastered"].sum())
               for t in range(3)] for g in groups]
    totals = [len(mastery[mastery["group"] == g]) // 3 for g in groups]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(3)
    for gi, g in enumerate(groups):
        vals = [c / totals[gi] for c in counts[gi]]
        ax.bar(x + (gi - 1) * width, vals, width, label=g)
        for xi, c, tot in zip(x + (gi - 1) * width, counts[gi], totals):
            ax.text(xi, c / tot, f"{c}/{tot}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, ["T0", "T1", "T2"])
    ax.set_ylabel("Fraction generated + ranked correct")
    ax.set_ylim(0, 1.15)
    ax.set_title("Fig7  Unprompted mastery by group and template")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig7_mastery_by_template.png")
    plt.close(fig)

    # --- Fig 8: length-matched vs length-mismatched I norm ---
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(layers[layers["site"] == "suffix"]["layer"],
            layers[layers["site"] == "suffix"]["I_equal"], color=COLORS["I"],
            lw=1.8, label="length-matched")
    ax.plot(layers[layers["site"] == "suffix"]["layer"],
            layers[layers["site"] == "suffix"]["I_unequal"], color="#8c8c8c",
            lw=1.4, ls="--", label="length-mismatched")
    ax.axvline(primary, color="black", ls="--", lw=0.9, alpha=0.6)
    ax.set(xlabel="Layer (0-indexed)", ylabel="Mean ‖I‖",
           title="Fig8  I norm: length-matched vs mismatched (suffix)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig8_length_match.png")
    plt.close(fig)

    print("Figures written to", HERE)


if __name__ == "__main__":
    main()
