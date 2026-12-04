#!/usr/bin/env python3
"""Coordinate plot: quality loss vs total-state bits saved when reducing rank.

Each trajectory starts at the rank-8 baseline (0, 0), passes through rank 4
(triangle) and ends at rank 2 (circle).  x is share-weighted total-state bits,
so MLP (22.2% of the state) sits farther right than Q/K/V/O (8.3% each).
Left: raw rel_U loss.  Right: rel_U loss weighted by the M-space unit cost.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "lowp_first_batch" / "rank_sweep_down" / "rank_reduction_cost.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "rank_reduction_cost.png"
TYPES = ("Q", "K", "V", "O", "gate", "up", "down")
COLORS = {"Q": "#1f77b4", "K": "#ff7f0e", "V": "#2ca02c", "O": "#d62728",
          "gate": "#9467bd", "up": "#8c564b", "down": "#e377c2"}
LABELS = {"Q": "Q", "K": "K", "V": "V", "O": "O",
          "gate": "gate", "up": "up", "down": "down"}
THRESHOLD = {"raw": 1.5, "weighted": 0.03}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 14.5, "axes.labelsize": 13,
    "legend.fontsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
})


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    table = {(r["matrix"], int(r["rank"])): r for r in rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))

    for ax, ykey, title, ylabel, thresh, ymax in (
        (ax1, "d_rel_U", "Raw codec fidelity", r"$\Delta$rel_U from rank 8", THRESHOLD["raw"], 0.145),
        (ax2, "d_loss_proxy", "Loss-weighted", r"$\Delta$rel_U $\times$ unit loss cost",
         THRESHOLD["weighted"], 0.0029),
    ):
        # constant-cost rays and the keep/cut split
        xs = [0, 0.092]
        ax.plot(xs, [thresh * x for x in xs], "--", color="#666666",
                linewidth=1.3, zorder=1)
        ax.fill_between(xs, [thresh * x for x in xs], ymax, color="#d62728",
                        alpha=0.07, zorder=0)
        ax.text(0.089, ymax * 0.94, "keep rank 8", fontsize=10.5,
                color="#8b1a1a", ha="right", va="top")
        ax.text(0.089, ymax * 0.045, "cut to rank 2", fontsize=10.5,
                color="#555555", ha="right", va="bottom")
        ax.text(0.058, thresh * 0.058 + ymax * 0.035,
                f"loss/tbit = {thresh:g}", fontsize=9.5, color="#666666",
                rotation=0, ha="left", va="bottom")
        for typ in TYPES:
            pts = [(0.0, 0.0)]
            for rank in (4, 2):
                row = table[(typ, rank)]
                pts.append((float(row["d_total_bits"]), float(row[ykey])))
            xs_t = [p[0] for p in pts]
            ys_t = [p[1] for p in pts]
            ax.plot(xs_t, ys_t, "-", color=COLORS[typ], linewidth=2.0,
                    alpha=0.9, zorder=2)
            ax.scatter([xs_t[1]], [ys_t[1]], marker="^", s=46, color=COLORS[typ],
                       edgecolor="white", linewidth=0.7, zorder=3)
            ax.scatter([xs_t[2]], [ys_t[2]], marker="o", s=70, color=COLORS[typ],
                       edgecolor="white", linewidth=0.9, zorder=4,
                       label=LABELS[typ])
        ax.set_xlim(0, 0.092)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("total-state bits saved")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.22)
    fig.text(0.5, 0.105,
             "trajectory: rank 8 (origin) -> rank 4 (triangle) -> rank 2 (circle); "
             "x is share-weighted (Q/K/V/O 8.3%, MLP 22.2%)",
             fontsize=9.5, color="#555555", ha="center")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=7, loc="lower center",
               bbox_to_anchor=(0.5, 0.005), frameon=False)
    fig.suptitle("Cost of reducing rank from 8 to 2", fontsize=16, y=0.98)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.88, bottom=0.26, wspace=0.24)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
