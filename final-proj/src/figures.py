"""Step 7: figures for the report (IEEE single-column width, 3.5 in)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, TAB

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "pdf.fonttype": 42})

COL = {"Length only": "#9a9a9a", "Lexical (TF-IDF + LR)": "#c7782a", "NLI k=1": "#bcd3ea", "NLI k=3": "#7fa8d4",
       "NLI k=5": "#3f78b5", "NLI k=all": "#16437e", "NLI concat top-3": "#2a9d8f",
       "Lexical + NLI (LR)": "#6b3d9a"}
SHORT = {"Length only": "Length", "Lexical (TF-IDF + LR)": "Lexical", "NLI k=1": "NLI k=1", "NLI k=3": "NLI k=3",
         "NLI k=5": "NLI k=5", "NLI k=all": "NLI all", "NLI concat top-3": "NLI cat-3",
         "Lexical + NLI (LR)": "Lex+NLI"}


def fig_tradeoff() -> None:
    m = pd.read_csv(TAB / "metrics.csv").set_index("detector")
    lat = pd.read_csv(TAB / "latency.csv").set_index("detector")
    ci = json.loads((TAB / "bootstrap.json").read_text())["ci"]
    lat.loc["Lexical + NLI (LR)"] = lat.loc["NLI k=all"] + lat.loc["NLI concat top-3"] + lat.loc["Lexical (TF-IDF + LR)"]
    lat.loc["Length only", "median_ms"] = lat.loc["Lexical (TF-IDF + LR)", "median_ms"]  # needs the same parse
    base = m.loc["Always negative"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharex=True)
    bud = pd.read_csv(TAB / "budget.csv").set_index("detector")
    for ax, key, lab in [(axes[0], "auprc", "AUPRC"), (axes[1], "budget", "Recall, top-30% flagged")]:
        for d in COL:
            if key == "budget" and d not in bud.index:
                continue
            x = lat.loc[d, "median_ms"] * (0.75 if d == "Length only" else 1)
            if key == "budget":
                ax.plot(x, bud.loc[d, "recall"], "o", ms=4, color=COL[d], label=SHORT[d], zorder=3)
                continue
            y = m.loc[d, key]
            lo, hi = ci[d][key]
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=4, color=COL[d], ecolor=COL[d],
                        elinewidth=0.8, capsize=1.5, label=SHORT[d], zorder=3)
        ks = ["NLI k=1", "NLI k=3", "NLI k=5", "NLI k=all"]
        yy = m.loc[ks, key] if key == "auprc" else bud.loc[ks, "recall"]
        ax.plot(lat.loc[ks, "median_ms"], yy, color="#3f78b5", lw=0.7, zorder=2)
        if key == "auprc":
            ax.axhline(base["auprc"], color="k", lw=0.6, ls=":")
            ax.text(lat.median_ms.min(), base["auprc"] + 0.01, "prevalence", fontsize=6)
        else:
            ax.axhline(0.30, color="k", lw=0.6, ls=":")
            ax.text(lat.median_ms.min(), 0.31, "random", fontsize=6)
            ax.set_ylim(0.25, 0.65)
        ax.set_xscale("log")
        ax.set_ylabel(lab)
        ax.set_xlabel("Median ms / response (CPU)")
        ax.grid(alpha=0.25, lw=0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04), handletextpad=0.2,
               columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=1.0)
    fig.savefig(FIG / "fig_tradeoff.pdf")
    fig.savefig(FIG / "fig_tradeoff.png")


def fig_diagnosis() -> None:
    d = pd.read_csv(TAB / "diagnosis.csv")
    d["k"] = d.k.astype(str)
    cats = ["Annotated span", "Retrieval miss", "Split evidence", "Non-claim", "Misread"]
    colors = ["#16437e", "#e0a030", "#9fc3a0", "#bdbdbd", "#c94c4c"]
    fig, ax = plt.subplots(figsize=(3.5, 1.55))
    ylab, y = [], 0
    for k in ["1", "3", "5"]:
        for outcome in ["TP", "FP"]:
            row = d[(d.k == k) & (d.outcome == outcome)]
            vals = row[cats].values[0] if len(row) else np.zeros(len(cats))
            left = 0
            for c, v, col in zip(cats, vals, colors):
                ax.barh(y, v, left=left, color=col, height=0.75, label=c if y == 0 else None, edgecolor="white", lw=0.3)
                if v >= 8:
                    ax.text(left + v / 2, y, str(int(v)), ha="center", va="center", fontsize=6,
                            color="white" if col in ("#16437e", "#c94c4c") else "black")
                left += v
            ylab.append(f"k={k} {'true pos.' if outcome == 'TP' else 'false pos.'}")
            y += 1
        y += 0.4
    pos = [0, 1, 2.4, 3.4, 4.8, 5.8]
    ax.set_yticks(pos)
    ax.set_yticklabels(ylab)
    ax.invert_yaxis()
    ax.set_xlabel("Flagged test responses (cause at the weakest sentence)")
    ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.38, 1.0), handlelength=0.9,
              columnspacing=0.6, handletextpad=0.3, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_diagnosis.pdf")
    fig.savefig(FIG / "fig_diagnosis.png")


if __name__ == "__main__":
    fig_tradeoff()
    fig_diagnosis()
