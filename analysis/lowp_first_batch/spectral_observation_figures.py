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
    vmax = float(torch.quantile(m.abs().reshape(-1), 0.995))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_white_red",
                                            ["#2166ac", "#f7f7f7", "#b2182b"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 6.6))
    im = ax1.imshow(m.abs().numpy(), cmap=cmap, vmin=0, vmax=vmax,
                    interpolation="nearest")
    ax2.imshow(qh.abs().numpy(), cmap=cmap, vmin=0, vmax=vmax,
               interpolation="nearest")
    for ax, title in ((ax1, "before: M (FP32)"), (ax2, "after: Q(M) (INT3)")):
        ax.set_title(title, fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes([0.905, 0.17, 0.016, 0.64])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("|value|", fontsize=12)
    fig.suptitle("Quantization before/after (shared magnitude scale)", fontsize=15, y=0.97)
    fig.text(0.5, 0.02,
             "V matrix 384×384, seed0 / update 4096; |·|; shared scale [0, p99.5]",
             ha="center", fontsize=9.5, color="#555555")
    fig.subplots_adjust(left=0.04, right=0.88, top=0.87, bottom=0.10, wspace=0.06)
    fig.savefig(OUT / "fig_tail_zeroing.png", dpi=200)
    plt.close(fig)


def fig_writeback() -> None:
    path = ROOT / "results/lowp_first_batch/zero_mask_writeback/writeback_int3.csv"
    rows = list(csv.DictReader(path.open()))
    order = ["none", "zero", "nonzero"]
    labels = ["no write-back\n(INT3)", "write back\nzero-mapped", "write back\nnon-zero"]
    colors = ["#7f7f7f", "#d62728", "#4c78a8"]
    means, cosines, fracs = [], [], []
    for g in order:
        sub = [r for r in rows if r["variant"] == g]
        means.append(st.mean(float(r["rel_U"]) for r in sub))
        cosines.append(st.mean(float(r["cos_U"]) for r in sub))
        fracs.append(st.mean(float(r["restored_fraction"]) for r in sub))
    all_sub = [r for r in rows if r["variant"] == "all"]
    all_mean = st.mean(float(r["rel_U"]) for r in all_sub)
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    reductions = [(means[0] - v) * 1000 for v in means]
    ax.bar(range(3), reductions, color=colors, width=0.55)
    for i, r in enumerate(reductions):
        ax.text(i, r + 6.0, f"{r:.1f}", ha="center", fontsize=12)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 285)
    ax.set_ylabel("reduction in post-NS update relative L2 (×10$^{-3}$)\n"
                  "(vs no write-back; higher is better)")
    ax.set_title("Write-back after direct INT3: zero-mapped vs non-zero", pad=14)
    ax.grid(axis="y", alpha=0.22)
    eff_zero = reductions[1] / (fracs[1] * 100)
    eff_non = reductions[2] / (fracs[2] * 100)
    fig.text(0.5, 0.075,
             "post-NS relL2 (U = NS(G+μM)): " + " / ".join(f"{v:.4f}" for v in means) +
             ";   update cosine: " + " / ".join(f"{c:.3f}" for c in cosines),
             ha="center", fontsize=8.8, color="#555555")
    fig.text(0.5, 0.045,
             f"restored: zero {fracs[1]*100:.1f}% / non-zero {fracs[2]*100:.1f}% of elements;   "
             f"per 1% restored: zero {eff_zero:.2f} / non-zero {eff_non:.2f}",
             ha="center", fontsize=8.8, color="#555555")
    fig.text(0.5, 0.015,
             f"zero + non-zero = {reductions[1]+reductions[2]:.1f}e-3, "
             f"{100*(reductions[1]+reductions[2])/((means[0]-all_mean)*1000):.0f}% of all-write-back "
             f"({(means[0]-all_mean)*1000:.1f}e-3); non-additive",
             ha="center", fontsize=8.8, color="#555555")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.9, bottom=0.22)
    fig.savefig(OUT / "fig_head_tail_writeback.png", dpi=200)
    plt.close(fig)
    print("writeback means", [round(v, 4) for v in means],
          "cos", [round(v, 4) for v in cosines],
          "fracs", [round(v, 3) for v in fracs],
          "eff", round(eff_zero, 2), round(eff_non, 2))




def fig_ns_region() -> None:
    import numpy as np
    path = ROOT / "results/lowp_first_batch/ns_region_writeback/ns_region.csv"
    rows = list(csv.DictReader(path.open()))
    by = {v: [r for r in rows if r["variant"] == v]
          for v in ("none", "linear", "normal", "all")}
    means = {v: st.mean(float(r["rel_U"]) for r in by[v]) for v in by}
    cos = {v: st.mean(float(r["cos_U"]) for r in by[v]) for v in by}
    lin_mode = st.mean(float(r["linear_mode_fraction"]) for r in by["none"])
    lin_energy = st.mean(float(r["linear_energy_fraction"]) for r in by["none"])
    red_lin = means["none"] - means["linear"]
    red_nor = means["none"] - means["normal"]
    red_all = means["none"] - means["all"]
    share_lin = red_lin / (red_lin + red_nor)
    share_nor = red_nor / (red_lin + red_nor)
    per_energy = (share_lin / lin_energy) / (share_nor / (1 - lin_energy))

    a, b, c = 3.4445, -4.7750, 2.0315
    def pmap(x):
        y = x.copy()
        for _ in range(5):
            y = a * y + b * y ** 3 + c * y ** 5
        return y

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 7.2), gridspec_kw={"width_ratios": [1.08, 1]})
    xs = np.logspace(-5, 0, 500)
    ax1.plot(xs, pmap(xs), color="#333333", linewidth=2.0, zorder=3)
    ax1.plot(xs, a ** 5 * xs, "--", color="#4c78a8", linewidth=1.2,
             label="linear limit 485x")
    ax1.axvline(0.005, color="#666666", linestyle=":", linewidth=1.4)
    ax1.axvspan(1e-5, 0.005, color="#4c78a8", alpha=0.08, zorder=0)
    ax1.axvspan(0.005, 1.0, color="#d62728", alpha=0.06, zorder=0)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-5, 1.0)
    ax1.set_ylim(0, 1.35)
    ax1.set_xlabel(r"$x=\sigma(D)/\|D\|_F$")
    ax1.set_ylabel("NS output  $p(x)$")
    ax1.set_title("NS map and the two regions", fontsize=13)
    ax1.grid(alpha=0.2)
    ax1.text(1.2e-5, 1.18, f"near-linear\n{lin_mode*100:.1f}% modes, "
             f"{lin_energy*100:.2f}% energy", fontsize=9.5, color="#2166ac")
    ax1.text(0.012, 1.18, f"normalized\n{(1-lin_mode)*100:.1f}% modes, "
             f"{(1-lin_energy)*100:.2f}% energy", fontsize=9.5, color="#8b1a1a")
    ax1.legend(loc="lower right", frameon=False, fontsize=9)

    xs_e = [lin_energy * 100, (1 - lin_energy) * 100]
    ys_g = [share_lin * 100, share_nor * 100]
    colors = ["#4c78a8", "#d62728"]
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.03, 200)
    ax2.set_ylim(0.5, 150)
    line = np.logspace(np.log10(0.5), np.log10(150), 50)
    ax2.plot(line, line, "--", color="#666666", linewidth=1.2)
    ax2.fill_between(line, line, 150, color="#d62728", alpha=0.05)
    ax2.fill_between(line, 0.5, line, color="#7f7f7f", alpha=0.05)
    for xi, yi, c in zip(xs_e, ys_g, colors):
        ax2.plot([xi, xi], [xi, yi], ":", color=c, linewidth=1.2)
        ax2.scatter([xi], [yi], s=190, color=c, edgecolor="white",
                    linewidth=1.2, zorder=4)
    ax2.annotate(f"near-linear\n{lin_energy*100:.2f}% energy\n"
                 f"{share_lin*100:.1f}% gain\n{per_energy:.0f}x",
                 (xs_e[0], ys_g[0]), xytext=(10, -4), textcoords="offset points",
                 fontsize=9.5, color="#2166ac")
    ax2.annotate(f"normalized\n{(1-lin_energy)*100:.2f}% energy\n"
                 f"{share_nor*100:.1f}% gain\n"
                 f"{share_nor/(1-lin_energy):.2f}x",
                 (xs_e[1], ys_g[1]), xytext=(-14, -44), textcoords="offset points",
                 ha="right", va="top", fontsize=9.5, color="#8b1a1a")
    ax2.set_xlabel("share of error energy (%)")
    ax2.set_ylabel("share of individual write-back gain (%)")
    ax2.set_title("Destruction power per unit error energy", fontsize=13)
    ax2.grid(alpha=0.2, which="both")
    ax2.text(2.2, 2.2, "proportional", fontsize=8.5, color="#777777",
             rotation=45, ha="left", va="bottom")
    fig.text(0.5, 0.075,
             f"absolute reductions (post-NS relL2): near-linear {red_lin*1000:.1f}e-3, "
             f"normalized {red_nor*1000:.1f}e-3;  per-unit-energy gain ratio {per_energy:.0f}x",
             ha="center", fontsize=8.8, color="#555555")
    fig.text(0.5, 0.042,
             f"individual gains sum to {(red_lin+red_nor)*1000:.1f}e-3 = "
             f"{100*(red_lin+red_nor)/red_all:.0f}% of all-write-back {red_all*1000:.1f}e-3; "
             f"cross term {(red_all-red_lin-red_nor)*1000:.1f}e-3 "
             f"({100*(red_all-red_lin-red_nor)/red_all:.0f}%)",
             ha="center", fontsize=8.8, color="#555555")
    fig.text(0.5, 0.010,
             "x = sigma(D)/||D||_F; D = G + mu*M; 5-step NS map oscillates around 1 for x >~ 0.01",
             ha="center", fontsize=8.5, color="#777777")
    fig.suptitle("NS-region write-back: destruction power per unit error energy",
                 fontsize=15, y=0.98)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.21, wspace=0.25)
    fig.savefig(OUT / "fig_ns_region_writeback.png", dpi=200)
    plt.close(fig)
    print("ns region", {k: round(v, 4) for k, v in means.items()},
          "cos", {k: round(v, 4) for k, v in cos.items()},
          "share", round(share_lin, 3), round(share_nor, 3),
          "per_energy", round(per_energy, 1))




def fig_ns_separation() -> None:
    path = ROOT / "results/lowp_first_batch/ns_region_separation/separation.csv"
    rows = list(csv.DictReader(path.open()))
    by = {v: [r for r in rows if r["variant"] == v]
          for v in ("baseline", "pre_lin", "post_lin", "pre_nor", "post_nor", "all")}
    mean = {v: st.mean(float(r["rel_U"]) for r in by[v]) for v in by}
    base = mean["baseline"]
    red = {v: (base - mean[v]) * 1000 for v in by}
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ys = [1, 0]
    vals = [("Exp1 vs Exp4: quantize region 1, keep region 2 exact",
             red["pre_nor"], red["post_nor"], "Exp1", "Exp4"),
            ("Exp2 vs Exp3: quantize region 2, keep region 1 exact",
             red["pre_lin"], red["post_lin"], "Exp2", "Exp3")]
    for i, (y, (name, pre, post, lp, lpost)) in enumerate(zip(ys, vals)):
        ax.plot([pre, post], [y, y], color="#bbbbbb", linewidth=2.2, zorder=1)
        ax.scatter([pre], [y], color="#4c78a8", s=190, edgecolor="white",
                   linewidth=1.2, zorder=3,
                   label="pre-separation" if i == 0 else None)
        ax.scatter([post], [y], color="#e07b39", s=190, edgecolor="white",
                   linewidth=1.2, zorder=3,
                   label="post write-back" if i == 0 else None)
        ax.annotate(f"{lp}  {pre:.1f}", (pre, y), xytext=(0, 11),
                    textcoords="offset points", ha="center", fontsize=10.5,
                    color="#2166ac")
        ax.annotate(f"{lpost}  {post:.1f}", (post, y), xytext=(0, 11),
                    textcoords="offset points", ha="center", fontsize=10.5,
                    color="#8b4a1a")
        ax.text(3.2, y + 0.16, name, fontsize=10.5, color="#333333")
        gap = pre - post
        mid = (pre * post) ** 0.5
        ax.text(mid, y - 0.18, f"pre − post = {gap:+.1f}e-3",
                ha="center", va="top", fontsize=9.5, color="#555555")
    ax.set_xscale("log")
    ax.set_xlim(3, 1100)
    ax.set_ylim(-0.55, 1.55)
    ax.set_yticks(ys)
    ax.set_yticklabels(["pair A", "pair B"], fontsize=11)
    ax.set_xlabel("reduction in post-NS update relL2 (×10$^{-3}$, log scale)")
    ax.set_title("Pre-separation vs post write-back by NS region", pad=14)
    ax.grid(axis="x", alpha=0.22, which="both")
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=10)
    fig.text(0.5, 0.065,
             f"baseline relL2 = {base:.4f} (post-NS); all-exact = 0.",
             ha="center", fontsize=9.0, color="#555555")
    fig.text(0.5, 0.028,
             "region 1 = near-linear (25% modes, 0.06% energy); region 2 = normalized "
             "(75% modes, 99.9% energy); mechanism probe, not a bit-matched codec.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.16, right=0.97, top=0.9, bottom=0.15)
    fig.savefig(OUT / "fig_ns_region_separation.png", dpi=200)
    plt.close(fig)
    print("ns separation", {k: round(v, 1) for k, v in red.items()})




def fig_ns_factorial() -> None:
    import numpy as np
    path = ROOT / "results/lowp_first_batch/ns_region_separation/separation.csv"
    rows = list(csv.DictReader(path.open()))
    by = {v: [r for r in rows if r["variant"] == v]
          for v in ("baseline", "separate", "pre_nor", "post_nor")}
    mean = {v: st.mean(float(r["rel_U"]) for r in by[v]) for v in by}
    base = mean["baseline"]
    red = {v: (base - mean[v]) * 1000 for v in by}
    grid = np.array([[red["baseline"], red["post_nor"]],
                     [red["separate"], red["pre_nor"]]])
    names = [["baseline", "Exp4"], ["separate", "Exp1"]]
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    im = ax.imshow(grid, cmap="YlOrRd", vmin=0, vmax=760, aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["region 2 quantized", "region 2 exact"], fontsize=12)
    ax.xaxis.tick_top()
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["region 1\nshared scale", "region 1\nown scale"], fontsize=12)
    ax.tick_params(length=0)
    for i in range(2):
        for j in range(2):
            v = grid[i, j]
            color = "white" if v > 400 else "#1a1a1a"
            ax.text(j, i, f"{names[i][j]}\n{v:.1f}e-3", ha="center", va="center",
                    fontsize=13, color=color)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("reduction in post-NS relL2 (×10$^{-3}$)", fontsize=11)
    ax.set_title("Both conditions are necessary", pad=42, fontsize=15)
    fig.text(0.5, 0.06,
             "A (region 2 exact) at shared scale: +102.2e-3; at own scale: +720.4e-3.  "
             "B (own scale) at quantized: +3.1e-3; at exact: +621.3e-3.  "
             f"Interaction: +618.2e-3.",
             ha="center", fontsize=9.0, color="#555555")
    fig.text(0.5, 0.025,
             f"baseline relL2 = {base:.4f}; angle: baseline 59.3°, Exp4 53.6°, "
             "separate 59.0°, Exp1 17.6°; direct INT3, 300 matrices.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.19, right=0.98, top=0.78, bottom=0.17)
    fig.savefig(OUT / "fig_ns_region_factorial.png", dpi=200)
    plt.close(fig)
    print("factorial", {k: round(v, 1) for k, v in red.items()})




def fig_ns_map() -> None:
    import numpy as np
    path = ROOT / "results/lowp_first_batch/ns_region_writeback/ns_region.csv"
    rows = list(csv.DictReader(path.open()))
    base_rows = [r for r in rows if r["variant"] == "none"]
    lin_mode = st.mean(float(r["linear_mode_fraction"]) for r in base_rows)
    lin_energy = st.mean(float(r["linear_energy_fraction"]) for r in base_rows)
    a, b, c = 3.4445, -4.7750, 2.0315
    def pmap(x):
        y = x.copy()
        for _ in range(5):
            y = a * y + b * y ** 3 + c * y ** 5
        return y
    xs = np.logspace(-5, 0, 600)
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.plot(xs, pmap(xs), color="#333333", linewidth=2.4, zorder=3)
    ax.plot(xs, a ** 5 * xs, "--", color="#4c78a8", linewidth=1.4,
            label=r"linear limit  $a^5 x \approx 485x$")
    ax.axvline(0.005, color="#666666", linestyle=":", linewidth=1.6)
    ax.axvspan(1e-5, 0.005, color="#4c78a8", alpha=0.08, zorder=0)
    ax.axvspan(0.005, 1.0, color="#d62728", alpha=0.06, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1.0)
    ax.set_ylim(0, 1.35)
    ax.set_xlabel(r"$x=\sigma(D)/\|D\|_F$", fontsize=14)
    ax.set_ylabel("NS output singular value  $p(x)$", fontsize=14)
    ax.set_title("Newton–Schulz maps singular values non-uniformly", pad=14)
    ax.grid(alpha=0.2)
    ax.text(1.2e-5, 1.18, f"near-linear\n{lin_mode*100:.1f}% of modes, "
             f"{lin_energy*100:.2f}% of energy", fontsize=10.5, color="#2166ac")
    ax.text(0.012, 1.18, f"normalized\n{(1-lin_mode)*100:.1f}% of modes, "
             f"{(1-lin_energy)*100:.2f}% of energy", fontsize=10.5, color="#8b1a1a")
    ax.text(5e-5, 0.62, r"local slope $p'(x) \approx 485$", fontsize=10.5,
            color="#2166ac", rotation=0)
    ax.text(0.06, 0.12, "local slope $p'(x) = O(1)$", fontsize=10.5,
            color="#8b1a1a")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    fig.text(0.5, 0.055,
             "5-step NS map on D = G + mu*M; x = sigma(D)/||D||_F.",
             ha="center", fontsize=9.0, color="#555555")
    fig.text(0.5, 0.022,
             "Near-linear below x ~ 0.005; O(1) above; the finite-step curve oscillates around 1 for x >~ 0.01.",
             ha="center", fontsize=9.0, color="#555555")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.91, bottom=0.16)
    fig.savefig(OUT / "fig_ns_map.png", dpi=200)
    plt.close(fig)
    print("wrote fig_ns_map.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_sensitivity()
    fig_zeroing()
    fig_ns_region()
    fig_ns_separation()
    fig_ns_factorial()
    fig_ns_map()
    print("wrote 3 figures to", OUT)


if __name__ == "__main__":
    main()
