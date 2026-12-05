#!/usr/bin/env python3
"""Head error's effect on the NS output, and where that output error lands."""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/d/muon_research")
DATA = ROOT / "results" / "lowp_first_batch" / "head_error_influence" / "head_error.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "fig_head_error_influence.png"


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    groups = {v: [r for r in rows if r["variant"] == v]
              for v in ("head", "tail", "both")}
    split = [r for r in rows if r["variant"] == "head_output_split"]
    angle = {v: st.mean(float(x["angle_deg"]) for x in groups[v]) for v in groups}
    rel = {v: st.mean(float(x["rel_U"]) for x in groups[v]) for v in groups}
    e_head = st.mean(float(x["e_head_frac"]) for x in groups["both"])
    e_tail = st.mean(float(x["e_tail_frac"]) for x in groups["both"])
    lin = st.mean(float(x["rel_U"]) for x in split)
    nor = st.mean(float(x["cos_U"]) for x in split)
    cross = st.mean(float(x["angle_deg"]) for x in split)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2),
                                   gridspec_kw={"width_ratios": [1, 1]})
    labels = [f"head error\n({e_head*100:.1f}% of E)", f"tail error\n({e_tail*100:.1f}% of E)", "both"]
    vals = [angle["head"], angle["tail"], angle["both"]]
    colors = ["#4c78a8", "#d62728", "#7f7f7f"]
    ax1.bar(range(3), vals, color=colors, width=0.58)
    for i, v in enumerate(vals):
        ax1.text(i, v + 1.2, f"{v:.1f}°", ha="center", fontsize=12)
        ax1.text(i, v * 0.5, f"relL2 {rel[list(groups)[i]]:.3f}", ha="center",
                 fontsize=9.5, color="white")
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylim(0, 65)
    ax1.set_ylabel("post-NS update angle (degrees)")
    ax1.set_title("Head and tail errors both matter", fontsize=13)
    ax1.grid(axis="y", alpha=0.22)

    parts = [nor, lin, cross]
    names = ["normalized", "near-linear", "cross"]
    pcolors = ["#d62728", "#4c78a8", "#bbbbbb"]
    left = 0.0
    for part, name, color in zip(parts, names, pcolors):
        ax2.barh([0], [part], left=left, color=color, height=0.45)
        if part > 0.02:
            ax2.text(left + part / 2, 0, f"{name}\n{part*100:.2f}%",
                     ha="center", va="center", fontsize=11,
                     color="white" if color != "#bbbbbb" else "#333333")
        left += part
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_yticks([])
    ax2.set_xlabel("share of head-only output error energy")
    ax2.set_title("Head error stays in the normalized subspace", fontsize=13)
    ax2.text(0.5, -0.42, f"near-linear {lin*100:.2f}% · cross {cross*100:.2f}%",
             ha="center", fontsize=10, color="#555555")
    ax2.grid(axis="x", alpha=0.2)

    fig.suptitle("How the head-region quantization error affects the NS output",
                 fontsize=15, y=0.98)
    fig.text(0.5, 0.02,
             "E = M - Q3(M), split by D's NS regions; head = normalized, tail = near-linear. "
             "Shares are the same-region diagonal blocks (head 34.1%, tail 9.0%); "
             "the remaining energy is cross-region blocks (and outside-D components).",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.14, wspace=0.22)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT, "e_head", round(e_head, 4), "e_tail", round(e_tail, 4))


if __name__ == "__main__":
    main()
