#!/usr/bin/env python3
"""Three observational figures for the single-step error analysis.

1. fig_head_tail_sensitivity.png
   Equal-energy head/tail perturbations: update angle (direction fidelity).
2. fig_tail_zeroing.png
   Zero-mapping rate under direct INT3 -> residual -> p98 -> 2-D VQ, plus
   FP32 / quantized / zero-mask heatmaps of one representative V matrix.
3. fig_head_tail_writeback.png
   Restore head/middle/tail error after production INT4: update relative L2.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path("/mnt/d/muon_research")
BENCH = Path("/mnt/d/experiments/lowp-optimizer-bench")
SNAP_ROOT = Path("/mnt/d/experiments/structural_emergence_output/structural_emergence")
OUT = ROOT / "results" / "lowp_first_batch" / "figures"
CTRL = BENCH / "reports/muon_controlled_spectral_perturbation"
CONTRIB = BENCH / "reports/muon_spectral_contribution_corrected"
BLOCK = 2048

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
    "legend.fontsize": 11, "axes.spines.top": False, "axes.spines.right": False,
})


def fig_sensitivity() -> None:
    def angles(path, band, eps=0.01):
        rows = list(csv.DictReader((CTRL / path).open()))
        vals = [float(r["update_cosine"]) for r in rows
                if abs(float(r["epsilon"]) - eps) < 1e-9 and r["band"] == band]
        return [math.degrees(math.acos(max(-1.0, min(1.0, c)))) for c in vals]
    rot_a = {b: st.mean(angles("subspace_rotation_only.csv", b)) for b in ("head", "tail")}
    sv_a = {b: st.mean(angles("singular_value_only.csv", b)) for b in ("head", "tail")}

    fig, ax = plt.subplots(figsize=(9.6, 7.2))
    xs = [0, 1]
    w = 0.34
    head = [rot_a["head"], sv_a["head"]]
    tail = [rot_a["tail"], sv_a["tail"]]
    ax.bar([x - w / 2 for x in xs], head, width=w, color="#4c78a8", label="head")
    ax.bar([x + w / 2 for x in xs], tail, width=w, color="#d62728", label="tail")
    for x, v in zip(xs, head):
        ax.text(x - w / 2, v + 0.12, f"{v:.2f}°", ha="center", fontsize=11)
    for x, v in zip(xs, tail):
        ax.text(x + w / 2, v + 0.12, f"{v:.2f}°", ha="center", fontsize=11)
    ratios = [tail[0] / head[0], tail[1] / head[1]]
    for x, r in zip(xs, ratios):
        ax.text(x, max(head[x], tail[x]) + 0.45, f"{r:.1f}×", ha="center",
                fontsize=13, color="#8b1a1a", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(["subspace rotation", "singular-value change"], fontsize=13)
    ax.set_ylabel("update angle (degrees)")
    ax.set_title("Update direction sensitivity: tail vs head", pad=14)
    ax.set_ylim(0, 6.8)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.5, 0.02,
             "relative L2: rotation 0.005 / 0.028; singular value 0.011 / 0.108; "
             "ε = 0.01, 7 representative tensors",
             ha="center", fontsize=9.5, color="#555555")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.15)
    fig.savefig(OUT / "fig_head_tail_sensitivity.png", dpi=200)
    plt.close(fig)


def example_quantization():
    seed, update, layer = "seed0", 4096, 0
    snap = SNAP_ROOT / seed / "snapshots" / f"update_{update:06d}"
    manifest = json.loads(snap.with_suffix(".manifest.json").read_text())
    tensors = torch.load(snap.with_suffix(".pt"), map_location="cpu",
                         weights_only=False)["tensors"]
    name = f"transformer.h.{layer}.attn.c_attn.weight"
    m = tensors[manifest["parameters"][name]["roles"]
                ["M_t_candidate"]["tensor_id"]].float()[768:1152]

    def scales(flat, kind):
        blocks = flat.reshape(-1, BLOCK).abs()
        if kind == "max":
            s = blocks.amax(1)
        else:
            k = min(BLOCK, max(1, int(round(0.98 * (BLOCK - 1))) + 1))
            s = torch.kthvalue(blocks, k, dim=1).values
        return s.clamp_min(1e-30)

    def q3(x, kind):
        flat = x.reshape(-1)
        s = scales(flat, kind)
        q = torch.round(flat / s.repeat_interleave(BLOCK)[:flat.numel()] * 3).clamp(-3, 3) / 3
        hat = (q * s.repeat_interleave(BLOCK)[:flat.numel()]).reshape(x.shape)
        return hat, float((hat == 0).float().mean())

    qh, z_direct = q3(m, "max")
    u, sg, vh = torch.linalg.svd(m, full_matrices=False)
    low = (u[:, :8] * sg[:8]) @ vh[:8]
    res = m - low
    rh, z_res = q3(res, "max")
    rp, z_p98 = q3(res, "p98")

    blob = torch.load(BENCH / "reports/muon_vector_int3_robustness/calibration_codebooks.pt",
                      map_location="cpu", weights_only=False)
    cb = blob["codebooks"]["s1_k8_w64_t8_v1200"].float()
    flat = res.reshape(-1)
    s = scales(flat, "p98")
    ps = s.repeat_interleave(BLOCK // 2)[:flat.numel() // 2]
    groups = flat.reshape(-1, 2)
    x = (groups / ps[:, None]).clamp(-1, 1)
    idx = torch.cdist(x, cb).argmin(dim=1)
    hat2 = (cb[idx] * ps[:, None]).reshape(res.shape)
    zero_idx = int((cb.abs().sum(dim=1) == 0).nonzero()[0])
    z_vq = float((idx == zero_idx).float().mean())

    return m, qh, z_direct, z_res, z_p98, z_vq, hat2, res


def fig_zeroing() -> None:
    m, qh, z_direct, z_res, z_p98, z_vq, hat2, res = example_quantization()
    fig = plt.figure(figsize=(12.8, 7.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1],
                          wspace=0.18, hspace=0.30)

    ax0 = fig.add_subplot(gs[:, 0])
    labels = ["direct\nINT3", "residual\nmax", "residual\np98", "2D VQ\nrank 8"]
    vals = [z_direct * 100, z_res * 100, z_p98 * 100, z_vq * 100]
    colors = ["#b22222", "#e07b39", "#e6b800", "#2a9d8f"]
    ax0.bar(range(4), vals, color=colors, width=0.62)
    for i, v in enumerate(vals):
        ax0.text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=11)
    ax0.set_xticks(range(4))
    ax0.set_xticklabels(labels, fontsize=10)
    ax0.set_ylim(0, 95)
    ax0.set_ylabel("zero-mapping rate (%)")
    ax0.set_title("Near-zero values collapse to zero", fontsize=12.5)
    ax0.grid(axis="y", alpha=0.22)

    vmax = float(torch.quantile(m.abs().reshape(-1), 0.99))
    panels = (
        (m.numpy(), "RdBu_r", "M (FP32)", -vmax, vmax),
        (qh.numpy(), "RdBu_r", f"Q(M), INT3 ({z_direct*100:.0f}% zeros)", -vmax, vmax),
        ((qh == 0).float().numpy(), "Greys", "zero mask (black = 0)", 0, 1),
        ((qh - m).abs().numpy(), "magma", "|Q(M) − M|", None, None),
    )
    for k, (data, cmap, title, vmin, vmax_) in enumerate(panels):
        ax = fig.add_subplot(gs[k // 2, 1 + k % 2])
        if vmin is None:
            ax.imshow(data, cmap=cmap, interpolation="nearest")
        else:
            ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax_, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Direct quantization destroys the small values "
                 "(V matrix 384×384, seed0 / update 4096)", fontsize=14.5, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.08)
    fig.savefig(OUT / "fig_tail_zeroing.png", dpi=200)
    plt.close(fig)


def fig_writeback() -> None:
    rows = list(csv.DictReader((CONTRIB / "band_restoration_metrics.csv").open()))
    order = ["none", "head", "middle", "tail", "all"]
    labels = ["quantized\n(no write-back)", "write back\nhead", "write back\nmiddle",
              "write back\ntail", "write back\nall"]
    colors = ["#7f7f7f", "#4c78a8", "#9467bd", "#d62728", "#2a9d8f"]
    means, cosines = [], []
    for g in order:
        sub = [r for r in rows if r["restore_group"] == g]
        means.append(st.mean(float(r["update_relative_l2"]) for r in sub))
        cosines.append(st.mean(float(r["update_cosine"]) for r in sub))
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    reductions = [means[0] - v for v in means]
    ax.bar(range(5), reductions, color=colors, width=0.62)
    for i, r in enumerate(reductions):
        ax.text(i, r + 0.0012, f"{r*1000:.1f}e-3", ha="center", fontsize=11)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 0.054)
    ax.set_ylabel("reduction in update relative L2\n(vs no write-back; higher is better)")
    ax.set_title("Write-back after production INT4: head vs tail", pad=14)
    ax.grid(axis="y", alpha=0.22)
    ax.text(0.02, 0.95,
            "absolute relL2: " + " / ".join(f"{v:.4f}" for v in means) +
            "\nupdate cosine: " + " / ".join(f"{c:.3f}" for c in cosines) +
            "\n300 tensors, 2 seeds; write-back groups are non-additive",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.5,
            color="#555555")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.15)
    fig.savefig(OUT / "fig_head_tail_writeback.png", dpi=200)
    plt.close(fig)
    print("writeback means", [round(v, 4) for v in means],
          "cos", [round(v, 4) for v in cosines])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_sensitivity()
    fig_zeroing()
    fig_writeback()
    print("wrote 3 figures to", OUT)


if __name__ == "__main__":
    main()
