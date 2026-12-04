#!/usr/bin/env python3
"""Heatmap: top-2/4/8 singular energy share for Q/K/V/O and the three MLP matrices."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "platform" / "docs" / "data" / "topk_energy_by_type.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "topk_energy_heatmap.png"
ROWS = ("Q", "K", "V", "O", "gate", "up", "down")
LABELS = {"Q": "Q", "K": "K", "V": "V", "O": "O",
          "gate": "gate (w1)", "up": "up (w2)", "down": "down (c_proj)"}
COLS = ("top2", "top4", "top8")
COL_LABELS = ("rank 2", "rank 4", "rank 8")

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 13,
})


def main() -> None:
    data = {(r["type"]): r for r in csv.DictReader(DATA.open())}
    grid = np.array([[float(data[t][c]) for c in COLS] for t in ROWS])
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    im = ax.imshow(grid, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COL_LABELS, fontsize=13)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([LABELS[t] for t in ROWS], fontsize=13)
    ax.tick_params(length=0)
    for i in range(len(ROWS)):
        for j in range(len(COLS)):
            v = grid[i, j]
            color = "white" if v > 0.62 else "#1a1a1a"
            ax.text(j, i, f"{v*100:.1f}%", ha="center", va="center",
                    fontsize=13, color=color, fontweight="medium")
    ax.set_xticks(np.arange(-0.5, len(COLS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ROWS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(which="minor", length=0)
    ax.axhline(3.5, color="#444444", linewidth=1.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("cumulative singular energy / total", fontsize=12)
    ax.set_title("Top-k singular energy share by matrix type", pad=42)
    fig.text(0.02, 0.02,
             "median over 2 seeds x updates 1024/4096/8192 x 6 layers (n = 36 per type); "
             "MLP rows: gate = w1, up = w2, down = c_proj",
             fontsize=9.5, color="#555555")
    fig.subplots_adjust(left=0.17, right=0.98, top=0.82, bottom=0.10)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
