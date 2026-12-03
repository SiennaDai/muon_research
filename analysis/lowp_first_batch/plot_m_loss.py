#!/usr/bin/env python3
"""Figure 2: loss response to a momentum perturbation, per matrix type.

Reads platform/docs/data/m_loss.csv (Stage 2 M-space probe at nodes 784/1312,
layers 0/3, two seeds, alpha = 0.03/0.07, three noise seeds).  Bars show the
mean rel_gap at alpha = 0.07 over the 24 instances per type; points show the
individual instances (exact zeros sit at the FP32 loss resolution).
"""
from __future__ import annotations

import csv
import random
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "platform" / "docs" / "data" / "m_loss.csv"
OUT = ROOT / "results" / "lowp_first_batch" / "figures" / "m_loss_response.png"
TYPES = (("Q", "Q"), ("K", "K"), ("V", "V"), ("O", "O"),
         ("W1", "gate"), ("W2", "up"), ("DWN", "down"))
COLORS = {"Q": "#1f77b4", "K": "#ff7f0e", "V": "#2ca02c", "O": "#d62728",
          "W1": "#9467bd", "W2": "#8c564b", "DWN": "#e377c2"}
ALPHA = 0.07

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
})


def main() -> None:
    with DATA.open() as fh:
        rows = list(csv.DictReader(fh))
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    rng = random.Random(0)
    means, xs, labels = [], [], []
    for i, (typ, label) in enumerate(TYPES):
        vals = [float(r["rel_gap"]) for r in rows
                if r["group"] == typ and abs(float(r["alpha"]) - ALPHA) < 1e-9]
        assert len(vals) == 24, (typ, len(vals))
        means.append(st.mean(vals))
        xs.append(i)
        labels.append(label)
    ymax = 0.0
    for i, ((typ, label), mean) in enumerate(zip(TYPES, means)):
        vals = [float(r["rel_gap"]) for r in rows
                if r["group"] == typ and abs(float(r["alpha"]) - ALPHA) < 1e-9]
        ymax = max(ymax, max(vals))
        ax.bar(i, mean, width=0.62, color=COLORS[typ], alpha=0.85,
               edgecolor="white", linewidth=0.8, zorder=2)
        jitter = [i + rng.uniform(-0.17, 0.17) for _ in vals]
        ax.scatter(jitter, vals, s=24, color="#333333", alpha=0.35,
                   linewidths=0, zorder=3)
        ax.annotate(f"{mean:.4f}", (i, mean), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=10, color="#222222")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(0, ymax * 1.18)
    ax.set_ylabel("mean relative loss gap\n$|L(M{+}E)-L_{ref}|\\,/\\,|L_{ref}-L_{base}|$")
    ax.set_title("Loss response to a momentum perturbation by matrix type")
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.0, -0.13,
            f"$\\alpha = {ALPHA:.2f}\\|M_{{group}}\\|$;  bars = mean over 24 instances "
            "(2 seeds x 2 nodes x 2 layers x 3 noise);  points = instances; "
            "points at 0 = below FP32 loss resolution",
            transform=ax.transAxes, fontsize=9.5, color="#555555", va="top")
    fig.subplots_adjust(left=0.10, right=0.98, top=0.92, bottom=0.22)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
