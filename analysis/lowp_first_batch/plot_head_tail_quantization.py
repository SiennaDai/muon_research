#!/usr/bin/env python3
"""Head/tail quantization variants (sensitivity definition)."""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/d/muon_research")
DATA = ROOT / "results" / "lowp_first_batch" / "head_tail_quantization" / "head_tail_quantization.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "fig_head_tail_quantization.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
})


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    order = ("baseline", "separate", "only_tail", "only_head")
    labels = ["quantize both\n(shared scale)", "quantize both\n(own scales)",
              "store head\nquantize tail", "store tail\nquantize head"]
    by = {v: [r for r in rows if r["variant"] == v] for v in order}
    angle = {v: st.mean(float(x["angle_deg"]) for x in by[v]) for v in order}
    rel = {v: st.mean(float(x["rel_U"]) for x in by[v]) for v in order}
    colors = ["#7f7f7f", "#8c8c8c", "#2ca02c", "#d62728"]
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    vals = [angle[v] for v in order]
    ax.bar(range(4), vals, color=colors, width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.1f}°", ha="center", fontsize=12)
        ax.text(i, v * 0.5, f"relL2 {rel[order[i]]:.3f}", ha="center",
                fontsize=9.5, color="white")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylim(0, 68)
    ax.set_ylabel("post-NS update angle (degrees)")
    ax.set_title("Head/tail quantization: the head must be exact", pad=14)
    ax.grid(axis="y", alpha=0.22)
    fig.text(0.5, 0.03,
             "head = smallest leading set of M explaining 90% of squared singular energy "
             "(mean 67 / 384 modes, 17.5%); tail = the rest.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.16)
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
