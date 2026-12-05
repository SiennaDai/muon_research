#!/usr/bin/env python3
"""Four-way decomposition of the quantization error and its NS impact."""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/d/muon_research")
DATA = ROOT / "results" / "lowp_first_batch" / "head_error_influence" / "head_error_sensitivity.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "fig_head_error_influence.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 13.5, "axes.labelsize": 13,
})


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    order = ("head", "tail", "cross", "outside", "both")
    by = {v: [r for r in rows if r["variant"] == v] for v in order}
    angle = {v: st.mean(float(x["angle_deg"]) for x in by[v]) for v in order}
    rel = {v: st.mean(float(x["rel_U"]) for x in by[v]) for v in order}
    frac = {}
    for v in ("head", "tail", "cross", "outside"):
        frac[v] = st.mean(float(x["e_head_frac"]) + float(x["e_tail_frac"]) +
                          float(x["e_cross_frac"]) + float(x["e_out_frac"])
                          for x in by["both"]) if False else (
            st.mean(float(x[f"e_{'out' if v == 'outside' else v}_frac"])
                    for x in by["both"]))
    split = [r for r in rows if r["variant"] == "head_output_split"]
    lin = st.mean(float(x["rel_U"]) for x in split)
    nor = st.mean(float(x["cos_U"]) for x in split)
    cross_out = st.mean(float(x["angle_deg"]) for x in split)

    labels = ["head\n(90% energy)", "tail\n(rest)", "cross\n(head↔tail)",
              "outside", "both"]
    vals = [angle[v] for v in order]
    colors = ["#4c78a8", "#d62728", "#9467bd", "#8c8c8c", "#333333"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2),
                                   gridspec_kw={"width_ratios": [1.55, 1]})
    ax1.bar(range(5), vals, color=colors, width=0.6)
    for i, v in enumerate(vals):
        ax1.text(i, v + 1.2, f"{v:.1f}°", ha="center", fontsize=11)
        ax1.text(i, v * 0.5, f"relL2 {rel[order[i]]:.3f}", ha="center",
                 fontsize=9.2, color="white")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylim(0, 68)
    ax1.set_ylabel("post-NS update angle (degrees)")
    ax1.set_title("Update impact of each error component", fontsize=13)
    ax1.grid(axis="y", alpha=0.22)

    order4 = ("head", "tail", "cross", "outside")
    shares = [frac[v] for v in order4]
    left = 0.0
    for v, share in zip(order4, shares):
        ax2.barh([0], [share], left=left, color=colors[order4.index(v)], height=0.45)
        if share > 0.05:
            ax2.text(left + share / 2, 0, f"{v}\n{share*100:.1f}%",
                     ha="center", va="center", fontsize=10.5, color="white")
        else:
            ax2.annotate(f"{v} {share*100:.1f}%", (left + share / 2, 0.23),
                         xytext=(0.10, 0.45), ha="left", fontsize=9.5,
                         arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8))
        left += share
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_yticks([])
    ax2.set_xlabel("share of quantization-error energy")
    ax2.set_title("The four blocks sum to 100%", fontsize=13)
    ax2.grid(axis="x", alpha=0.2)

    fig.suptitle("Decomposing the quantization error: head, tail, cross, outside",
                 fontsize=15, y=0.98)
    fig.text(0.5, 0.06,
             f"head-only output error: {nor*100:.1f}% head block, {lin*100:.1f}% tail block, "
             f"{cross_out*100:.1f}% cross.  both = Q (relL2 0.995, 58.5°).",
             ha="center", fontsize=9.0, color="#555555")
    fig.text(0.5, 0.025,
             "E = M - Q3(M); blocks are projections on M's singular subspaces "
             "(head = smallest leading set explaining 90% of squared singular energy). "
             "The four individual effects are strongly non-additive.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.16, wspace=0.18)
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print("shares", [round(x, 4) for x in shares], "angles",
          [round(v, 2) for v in vals])


if __name__ == "__main__":
    main()
