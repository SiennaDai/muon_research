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
    m, low, r = load_v()
    bm = m.reshape(-1).reshape(-1, BLOCK).abs()
    br = r.reshape(-1).reshape(-1, BLOCK).abs()
    ratios = br.amax(1) / bm.amax(1).clamp_min(1e-30)
    idx = int((ratios - ratios.median()).abs().argmin())
    full = m.reshape(-1).reshape(-1, BLOCK)[idx].numpy()
    resid = r.reshape(-1).reshape(-1, BLOCK)[idx].numpy()
    s_full = float(np.abs(full).max())
    s_res = float(np.abs(resid).max())

    def q_zero_rate(values, scale):
        q = np.round(values / scale * 3).clip(-3, 3) / 3
        return float((q == 0).mean())

    z_full = q_zero_rate(full, s_full)
    z_res = q_zero_rate(resid, s_res)
    xr = 0.36 * s_full
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    for ax, values, scale, z, title in (
        (ax1, full, s_full, z_full, "quantize full M"),
        (ax2, resid, s_res, z_res, "quantize M - M_k (top-8 removed)"),
    ):
        ax.hist(values, bins=120, range=(-xr, xr), color="#4c78a8", alpha=0.55)
        for level in (-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1):
            v = level * scale
            if abs(v) <= xr:
                ax.axvline(v, color="#d62728", linewidth=1.3, alpha=0.85)
        ax.set_xlim(-xr, xr)
        ax.set_xlabel("value")
        ax.set_ylabel("count")
        ax.set_title(f"{title}\n(block max {scale:.2e}, zero-mapped {z*100:.1f}%)",
                     fontsize=12)
        ax.grid(alpha=0.2)
        ax.text(0.02, 0.95, "red: INT3 levels", transform=ax.transAxes,
                fontsize=9.5, color="#8b1a1a", va="top")
    fig.suptitle("Same 3-bit budget: removing top-8 densifies the grid near zero", fontsize=15, y=0.98)
    fig.text(0.5, 0.02,
             f"One block (2048 values, block max ratio {s_res/s_full:.2f}); "
             "x-axis zoomed to ±0.36 of the full block max; INT3 levels = k*scale/3. "
             "INT3 is a uniform probe; the production codec uses a learned 2D VQ codebook.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.14, wspace=0.2)
    fig.savefig(OUT / "fig_quant_grids.png", dpi=200)
    plt.close(fig)


def fig_range_topk() -> None:
    m, low, r = load_v()
    u, sv, vh = torch.linalg.svd(m, full_matrices=False)
    ks = (0, 1, 2, 4, 8, 16)
    med, gmax = [], []
    for k in ks:
        rr = m if k == 0 else m - (u[:, :k] * sv[:k]) @ vh[:k]
        blocks = rr.reshape(-1).reshape(-1, BLOCK).abs()
        mx = blocks.amax(1)
        med.append(float(mx.median()))
        gmax.append(float(rr.abs().max()))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    xs = np.arange(len(ks))
    ax1.plot(xs, med, "-o", color="#4c78a8", linewidth=2.2, markersize=7,
             label="median block max")
    ax1.plot(xs, gmax, "-s", color="#d62728", linewidth=1.8, markersize=6,
             label="global max")
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel("rank k kept exactly")
    ax1.set_ylabel("max |M - M_k| (log scale)")
    ax1.set_title("The largest few values set the range", fontsize=13)
    ax1.grid(alpha=0.2, which="both")
    ax1.legend(frameon=False, fontsize=10)
    ax1.annotate("k = 0 -> 1 drops the max by ~55%", (0.5, med[0] ** 0.5 * med[1] ** 0.5),
                 xytext=(0.4, med[0] * 0.75), fontsize=9.5, color="#555555")
    ax1.text(0.03, 0.08, "k = 0 is the full matrix", transform=ax1.transAxes,
             fontsize=9.0, color="#777777")

    bm = m.reshape(-1).reshape(-1, BLOCK).abs()
    br = r.reshape(-1).reshape(-1, BLOCK).abs()
    ratios = (br.amax(1) / bm.amax(1)).numpy()
    ax2.hist(ratios, bins=18, color="#d62728", alpha=0.6, edgecolor="white")
    ax2.axvline(1.0, color="#666666", linestyle="--", linewidth=1.2,
                label="no range reduction")
    ax2.axvline(float(np.median(ratios)), color="#8b1a1a", linewidth=1.5,
                label=f"median = {np.median(ratios):.2f}")
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("block max(|M - M_8|) / max(|M|)")
    ax2.set_ylabel("block count")
    ax2.set_title("Top-8 lowers the block max", fontsize=13)
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(frameon=False, fontsize=9.5)
    fig.suptitle("Top-k contains the values that pull up the quantization range", fontsize=15, y=0.98)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.12, wspace=0.25)
    fig.savefig(OUT / "fig_range_topk.png", dpi=200)
    plt.close(fig)




def fig_value_heavy_tail() -> None:
    m, _, _ = load_v()
    vals = m.abs().reshape(-1).numpy()
    vals = vals[vals > 0]
    lo, hi = max(vals.min(), 1e-8), vals.max()
    bins = np.logspace(np.log10(lo), np.log10(hi), 42)
    counts, edges = np.histogram(vals, bins=bins)
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = edges[1:] - edges[:-1]
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.bar(centers, counts, width=widths * 0.92, color="#4c78a8", alpha=0.85,
           align="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("|value| (log bins)")
    ax.set_ylabel("element count (log scale)")
    ax.set_title("The momentum matrix is heavy-tailed", pad=14)
    ax.grid(alpha=0.2, which="both")
    top = np.quantile(vals, 0.99)
    frac = float((vals >= top).mean())
    ax.axvline(top, color="#d62728", linestyle="--", linewidth=1.4)
    ax.text(top * 0.82, counts.max() * 0.55,
            f"top 1%: |value| >= {top:.2e}\n({frac*100:.1f}% of elements)",
            fontsize=10, color="#8b1a1a", va="top", ha="right")
    ax.text(0.03, 0.06,
            f"max = {vals.max():.2e}; median = {np.median(vals):.2e}; "
            f"max / median = {vals.max()/np.median(vals):.0f}x",
            transform=ax.transAxes, fontsize=9.5, color="#555555")
    fig.text(0.5, 0.02,
             "V matrix (384x384, seed0/update 4096). A few large values sit far above the bulk; "
             "they are what set the block quantization range.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.12)
    fig.savefig(OUT / "fig_value_heavy_tail.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_ns_two_panel()
    fig_quant_grids()
    fig_range_topk()
    fig_value_heavy_tail()
    print("wrote extra figures to", OUT)


if __name__ == "__main__":
    main()
