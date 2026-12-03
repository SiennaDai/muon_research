#!/usr/bin/env python3
"""Figure 1: stable rank of the Muon momentum M_t over training, per matrix type.

Reads platform/docs/data/stable_rank_by_update.csv, averages the two seeds
(after a per-update median over layers) and draws one line per matrix type.
"""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "platform" / "docs" / "data" / "stable_rank_by_update.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "m_rank_evolution.png"
TYPES = (("Q", "Q"), ("K", "K"), ("V", "V"), ("O", "O"),
         ("W1", "gate"), ("W2", "up"), ("DWN", "down"))
COLORS = {"Q": "#1f77b4", "K": "#ff7f0e", "V": "#2ca02c", "O": "#d62728",
          "W1": "#9467bd", "W2": "#8c564b", "DWN": "#e377c2"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 13,
    "legend.fontsize": 11, "axes.spines.top": False, "axes.spines.right": False,
})


def seed_median(rows, seed, typ, update):
    vals = [float(r["stable_rank"]) for r in rows
            if r["seed"] == seed and r["type"] == typ
            and r["role"] == "M_t_candidate" and int(r["update"]) == update]
    return st.median(vals)


def main() -> None:
    with DATA.open() as fh:
        rows = list(csv.DictReader(fh))
    updates = sorted({int(r["update"]) for r in rows})
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ymax = 0.0
    for typ, label in TYPES:
        ys = []
        for u in updates:
            per_seed = [seed_median(rows, s, typ, u) for s in ("seed0", "seed1")]
            ys.append(st.mean(per_seed))
        ymax = max(ymax, max(ys))
        ax.plot(updates, ys, "-o", color=COLORS[typ], linewidth=2.0,
                markersize=4, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("training update")
    ax.set_ylabel("stable rank of $M_t$  (mean of 2 seeds, median over layers)")
    ax.set_title("Momentum stable rank by matrix type", fontsize=15)
    ax.grid(alpha=0.25)
    ax.set_ylim(0.5, ymax * 1.12)
    ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.20)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
