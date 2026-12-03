#!/usr/bin/env python3
"""Figure 1: stable rank of the Muon momentum M_t over training, per matrix type.

Reads platform/docs/data/stable_rank_by_update.csv (2 seeds x 18 checkpoints x
6 layers x roles x types) and writes a 16:9 PNG.
"""
from __future__ import annotations

import csv
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "platform" / "docs" / "data" / "stable_rank_by_update.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "m_rank_evolution.png"
TYPES = ("Q", "K", "V", "O", "W1", "W2", "DWN")
COLORS = {"Q": "#1f77b4", "K": "#ff7f0e", "V": "#2ca02c", "O": "#d62728",
          "W1": "#9467bd", "W2": "#8c564b", "DWN": "#e377c2"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 13,
    "legend.fontsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
})


def med(rows, seed, typ, update):
    vals = [float(r["stable_rank"]) for r in rows
            if r["seed"] == seed and r["type"] == typ
            and r["role"] == "M_t_candidate" and int(r["update"]) == update]
    return st.median(vals) if vals else float("nan")


def main() -> None:
    with DATA.open() as fh:
        rows = list(csv.DictReader(fh))
    updates = sorted({int(r["update"]) for r in rows})
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    for typ in TYPES:
        for seed, style, alpha in (("seed0", "-", 0.95), ("seed1", "--", 0.45)):
            ys = [med(rows, seed, typ, u) for u in updates]
            ax.plot(updates, ys, style, color=COLORS[typ], alpha=alpha,
                    linewidth=2.0 if seed == "seed0" else 1.4,
                    marker="o" if seed == "seed0" else None, markersize=4,
                    label=typ if seed == "seed0" else None)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("training update")
    ax.set_ylabel("stable rank of $M_t$  (median over layers)")
    ax.set_title("Momentum stable rank by matrix type  "
                 "(solid: seed 0, dashed: seed 1)", fontsize=15)
    ax.axhline(2, color="#999999", linewidth=1, linestyle=":")
    ax.axhline(8, color="#999999", linewidth=1, linestyle=":")
    ax.text(updates[0] * 1.1, 2.35, "rank 2", color="#666666", fontsize=10)
    ax.text(updates[-1], 8.2, "rank 8", color="#666666", fontsize=10, ha="right")
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, loc="upper left", frameon=False)
    ax.set_ylim(0.5, 8.5)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
