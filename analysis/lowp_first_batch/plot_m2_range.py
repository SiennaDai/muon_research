#!/usr/bin/env python3
"""Plot the M2 range diagnostic: cos_U by variant and scale ratio A vs D."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "lowp_first_batch" / "m2_range" / "m2_range_summary.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "m2_range.png"
TYPES = (("Q", "Q"), ("K", "K"), ("V", "V"), ("O", "O"),
         ("gate", "gate"), ("up", "up"), ("down", "down"))
VARIANTS = (("A_topk_own", "A top-k own", "#2ca02c"),
            ("B_topk_shared", "B shared scale", "#ff7f0e"),
            ("C_post", "C post", "#d62728"),
            ("D_random_own", "D random-k", "#9467bd"),
            ("E_direct", "E direct", "#7f7f7f"))

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
    "legend.fontsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
})


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    get = {(r["matrix"], r["variant"]): r for r in rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.6),
                                   gridspec_kw={"width_ratios": [1.55, 1]})
    width = 0.16
    xs = list(range(len(TYPES)))
    for j, (variant, label, color) in enumerate(VARIANTS):
        vals = [float(get[(t, variant)]["cos_U"]) for t, _ in TYPES]
        ax1.bar([x + (j - 2) * width for x in xs], vals, width=width,
                label=label, color=color, alpha=0.9)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lab for _, lab in TYPES])
    ax1.set_ylim(0.5, 1.0)
    ax1.set_ylabel("K=5 update cosine  $\\cos(U_{hat}, U_{ref})$")
    ax1.set_title("Update fidelity by variant (median over seeds/updates/layers)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)

    for j, (variant, label, color) in enumerate((VARIANTS[0], VARIANTS[3])):
        vals = [float(get[(t, variant)]["scale_ratio"]) for t, _ in TYPES]
        ax2.bar([x + (j - 0.5) * 0.34 for x in xs], vals, width=0.34,
                label=label, color=color, alpha=0.9)
    ax2.axhline(1.0, color="#555555", linestyle="--", linewidth=1.2,
                label="no range reduction")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lab for _, lab in TYPES])
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("residual / matrix block p98 scale")
    ax2.set_title("Range reduction: Top-k vs Random-k")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", frameon=False)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.24, wspace=0.25)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
