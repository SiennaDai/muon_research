#!/usr/bin/env python3
"""Extra investigation figures: NS map + amplification, quantization grids, top-k range."""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path("/mnt/d/muon_research")
SNAP_ROOT = Path("/mnt/d/experiments/structural_emergence_output/structural_emergence")
OUT = ROOT / "results" / "lowp_first_batch" / "figures"
BLOCK = 2048

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
    "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False,
})

A, B, C = 3.4445, -4.7750, 2.0315


def pmap(x: np.ndarray):
    y = x.copy()
    d = np.ones_like(x)
    for _ in range(5):
        fp = A + 3 * B * y ** 2 + 5 * C * y ** 4
        d = d * fp
        y = A * y + B * y ** 3 + C * y ** 5
    return y, d


def load_v():
    snap = SNAP_ROOT / "seed0" / "snapshots" / "update_004096"
    manifest = json.loads(snap.with_suffix(".manifest.json").read_text())
    tensors = torch.load(snap.with_suffix(".pt"), map_location="cpu",
                         weights_only=False)["tensors"]
    name = "transformer.h.0.attn.c_attn.weight"
    m = tensors[manifest["parameters"][name]["roles"]
                ["M_t_candidate"]["tensor_id"]].float()[768:1152]
    u, s, vh = torch.linalg.svd(m, full_matrices=False)
    low = (u[:, :8] * s[:8]) @ vh[:8]
    return m, low, m - low


def fig_ns_two_panel() -> None:
    xs = np.logspace(-5, 0, 700)
    y, d = pmap(xs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    ax1.plot(xs, y, color="#333333", linewidth=2.4, label="5-step NS")
    ax1.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.4,
                label="polar map (all non-zero $\\to$ 1)")
    ax1.plot(xs, A ** 5 * xs, ":", color="#4c78a8", linewidth=1.2,
             label="linear limit 485x")
    ax1.axvline(0.005, color="#666666", linestyle=":", linewidth=1.4)
    ax1.axvspan(1e-5, 0.005, color="#4c78a8", alpha=0.08)
    ax1.axvspan(0.005, 1.0, color="#d62728", alpha=0.05)
    ax1.set_xscale("log"); ax1.set_xlim(1e-5, 1.0); ax1.set_ylim(0, 1.35)
    ax1.set_xlabel(r"$x=\sigma(D)/\|D\|_F$")
    ax1.set_ylabel("output singular value  $p(x)$")
    ax1.set_title("NS is not the polar map", fontsize=13)
    ax1.grid(alpha=0.2)
    ax1.legend(loc="lower right", frameon=False, fontsize=9)
    ax1.text(1.2e-5, 1.18, "near-linear", fontsize=10.5, color="#2166ac")
    ax1.text(0.02, 1.18, "normalized / oscillating", fontsize=10.5, color="#8b1a1a")

    ax2.loglog(xs, np.abs(d), color="#333333", linewidth=2.4)
    ax2.axhline(1.0, color="#666666", linestyle="--", linewidth=1.2)
    ax2.axvline(0.005, color="#666666", linestyle=":", linewidth=1.4)
    ax2.axvspan(1e-5, 0.005, color="#4c78a8", alpha=0.08)
    ax2.axvspan(0.005, 1.0, color="#d62728", alpha=0.05)
    ax2.set_xlim(1e-5, 1.0); ax2.set_ylim(0.3, 1000)
    ax2.set_xlabel(r"$x=\sigma(D)/\|D\|_F$")
    ax2.set_ylabel("local amplification  $|p'(x)|$")
    ax2.set_title("Same absolute perturbation, different amplification", fontsize=13)
    ax2.grid(alpha=0.2, which="both")
    ax2.text(1.2e-5, 520, "near-linear: $|p'|\\approx 485$", fontsize=10.5,
             color="#2166ac")
    ax2.text(0.02, 2.2, "normalized: $|p'|=O(1)$", fontsize=10.5,
             color="#8b1a1a")
    fig.suptitle("Newton–Schulz: a non-uniform singular-value map", fontsize=15, y=0.98)
    fig.text(0.5, 0.02,
             "5-step NS on D = G + mu*M; the derivative is the error amplification for a perturbation "
             "of size dx in normalized units.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.13, wspace=0.24)
    fig.savefig(OUT / "fig_ns_map_amplification.png", dpi=200)
    plt.close(fig)


def fig_quant_grids() -> None:
    _, _, r = load_v()
    flat = r.reshape(-1)
    blocks = flat.reshape(-1, BLOCK)
    # pick a block with a large max/p98 ratio for illustration
    ratios = blocks.abs().amax(1) / torch.quantile(blocks.abs(), 0.98, dim=1).clamp_min(1e-30)
    idx = int(torch.argmax(ratios))
    blk = blocks[idx].numpy()
    s_max = float(np.abs(blk).max())
    s_p98 = float(np.quantile(np.abs(blk), 0.98))

    def q_zero_rate(values, scale):
        q = np.round(values / scale * 3).clip(-3, 3) / 3
        return float((q == 0).mean())

    z_max = q_zero_rate(blk, s_max)
    z_p98 = q_zero_rate(blk, s_p98)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    for ax, scale, z, title, rng in (
        (ax1, s_max, z_max, "scale = block max", s_max),
        (ax2, s_p98, z_p98, "scale = p98", s_p98),
    ):
        ax.hist(blk, bins=120, range=(-rng, rng), color="#4c78a8", alpha=0.55)
        for level in (-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1):
            ax.axvline(level * scale, color="#d62728", linewidth=1.2, alpha=0.8)
        ax.set_xlim(-rng, rng)
        ax.set_xlabel("residual value")
        ax.set_ylabel("count")
        ax.set_title(f"{title}   (zero-mapped {z*100:.1f}%)", fontsize=12.5)
        ax.grid(alpha=0.2)
        ax.text(0.02, 0.95, "levels = k·scale/3", transform=ax.transAxes,
                fontsize=9.5, color="#8b1a1a", va="top")
        if scale == s_p98:
            ax.text(0.98, 0.95, "beyond p98: clipped", transform=ax.transAxes,
                    fontsize=9.0, color="#555555", ha="right", va="top")
    fig.suptitle("Range sets the density of representable values", fontsize=15, y=0.98)
    fig.text(0.5, 0.02,
             f"One residual block (2048 values); block max = {s_max:.2e}, p98 = {s_p98:.2e}; "
             "INT3 levels shown.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.13, wspace=0.2)
    fig.savefig(OUT / "fig_quant_grids.png", dpi=200)
    plt.close(fig)


def fig_range_topk() -> None:
    m, low, r = load_v()
    am, al, ar = m.abs().reshape(-1).numpy(), low.abs().reshape(-1).numpy(), r.abs().reshape(-1).numpy()
    # left: scatter |M| vs |M_k| (log-log), sample for visibility
    gen = np.random.default_rng(0)
    take = gen.choice(am.size, size=min(30000, am.size), replace=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    ax1.loglog(am[take], al[take], ".", markersize=2, alpha=0.2, color="#4c78a8")
    lim = max(float(am.max()), 1e-6)
    ax1.plot([1e-6, lim], [1e-6, lim], "--", color="#666666", linewidth=1.2)
    ax1.set_xlim(1e-6, lim)
    ax1.set_ylim(1e-6, lim)
    ax1.set_xlabel("|M| element")
    ax1.set_ylabel("|M_k| at the same position")
    ax1.set_title("Top-8 captures the large values", fontsize=13)
    ax1.grid(alpha=0.2, which="both")
    ax1.text(0.03, 0.93, "points near the diagonal:\nlarge values live in M_k",
             transform=ax1.transAxes, fontsize=9.5, color="#333333", va="top")

    bm = m.reshape(-1).reshape(-1, BLOCK).abs()
    br = r.reshape(-1).reshape(-1, BLOCK).abs()
    pm = torch.quantile(bm, 0.98, dim=1)
    pr = torch.quantile(br, 0.98, dim=1)
    ratios = (pr / pm).numpy()
    ax2.hist(ratios, bins=18, color="#d62728", alpha=0.6, edgecolor="white")
    ax2.axvline(1.0, color="#666666", linestyle="--", linewidth=1.2,
                label="no range reduction")
    ax2.axvline(float(np.median(ratios)), color="#8b1a1a", linewidth=1.5,
                label=f"median = {np.median(ratios):.2f}")
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("block p98(|M - M_k|) / p98(|M|)")
    ax2.set_ylabel("block count")
    ax2.set_title("Removing top-8 lowers the block range", fontsize=13)
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("Top-k contains the values that set the quantization range", fontsize=15, y=0.98)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.12, wspace=0.25)
    fig.savefig(OUT / "fig_range_topk.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_ns_two_panel()
    fig_quant_grids()
    fig_range_topk()
    print("wrote extra figures to", OUT)


if __name__ == "__main__":
    main()
