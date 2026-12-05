#!/usr/bin/env python3
"""Clean spectral head/tail quantization figure."""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/d/muon_research")
DATA = ROOT / "results" / "lowp_first_batch" / "spectral_head_tail" / "spectral_head_tail.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "fig_spectral_head_tail.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
})


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    order = ("baseline", "separate", "only_tail", "only_head")
    labels = ["quantize all σ\n(global scale)", "head/tail σ\n(own scales)",
              "head σ exact\nquantize tail σ", "tail σ exact\nquantize head σ"]
    by = {v: [r for r in rows if r["variant"] == v] for v in order}
    angle = {v: st.mean(float(x["angle_deg"]) for x in by[v]) for v in order}
    rel = {v: st.mean(float(x["rel_U"]) for x in by[v]) for v in order}
    colors = ["#7f7f7f", "#8c8c8c", "#d62728", "#2ca02c"]
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    vals = [angle[v] for v in order]
    ax.bar(range(4), vals, color=colors, width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.1f}°", ha="center", fontsize=12)
        ax.text(i, v * 0.5, f"relL2 {rel[order[i]]:.3f}", ha="center",
                fontsize=9.5, color="white")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 76)
    ax.set_ylabel("post-NS update angle (degrees)")
    ax.set_title("Clean spectral quantization: tail σ are the sensitive part", pad=14)
    ax.grid(axis="y", alpha=0.22)
    fig.text(0.5, 0.03,
             "M = U diag(σ) Vᵀ; only σ quantized, U/V exact, so no cross-subspace leakage. "
             "head = 90% energy leading set (mean 67/384 modes).",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.16)
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
