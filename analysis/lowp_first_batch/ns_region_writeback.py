#!/usr/bin/env python3
"""Write-back split by NS behavior: near-linear vs normalized region.

For each matrix:
  D = G + mu M, SVD(D) = U S V^T, x_i = s_i / ||D||_F
  near-linear region: x_i < 0.005   (NS still amplifies; p(x)/x near 485)
  normalized region : x_i >= 0.005  (NS output is O(1), p in 0.7..1.2)
The quantization error E = M - Q3(M) is projected onto D's singular vectors:
  E_region = U_r (U_r^T E V_r) V_r^T
Variants: none / linear / normal / all.  Metric: post-NS update relL2 / cosine.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path("/mnt/d/muon_research")
BENCH = Path("/mnt/d/experiments/lowp-optimizer-bench")
sys.path.insert(0, str(BENCH / "src"))
from optim.muon_reference import zeropower_newton_schulz  # noqa: E402

SNAP_ROOT = Path("/mnt/d/experiments/structural_emergence_output/structural_emergence")
OUT = ROOT / "results" / "lowp_first_batch" / "ns_region_writeback"
MU = 0.95
UPDATES = (128, 512, 1024, 2048, 4096)
X_SPLIT = 0.005


def ns(x: torch.Tensor) -> torch.Tensor:
    return zeropower_newton_schulz(
        x, steps=5, coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7).float()


def q3(m: torch.Tensor) -> torch.Tensor:
    flat = m.reshape(-1)
    blocks = flat.reshape(-1, 2048).abs()
    s = blocks.amax(dim=1).clamp_min(1e-30)
    q = torch.round(flat / s.repeat_interleave(2048)[:flat.numel()] * 3).clamp(-3, 3) / 3
    return (q * s.repeat_interleave(2048)[:flat.numel()]).reshape(m.shape)


def metrics(m_hat: torch.Tensor, g: torch.Tensor, u_ref: torch.Tensor) -> dict:
    u_hat = ns(g + MU * m_hat)
    rn = float(u_ref.norm())
    un = float(u_hat.norm())
    return {"rel_U": float((u_hat - u_ref).norm()) / rn,
            "cos_U": float((u_hat * u_ref).sum() / (rn * un))}


def main() -> None:
    rows = []
    for seed in ("seed0", "seed1"):
        for update in UPDATES:
            snap = SNAP_ROOT / seed / "snapshots" / f"update_{update:06d}"
            manifest = json.loads(snap.with_suffix(".manifest.json").read_text())
            tensors = torch.load(snap.with_suffix(".pt"), map_location="cpu",
                                 weights_only=False)["tensors"]
            for name in manifest["parameters"]:
                m = tensors[manifest["parameters"][name]["roles"]
                            ["M_t_candidate"]["tensor_id"]].float()
                if m.ndim != 2:
                    continue
                g = tensors[manifest["parameters"][name]["roles"]
                            ["G"]["tensor_id"]].float()
                u = tensors[manifest["parameters"][name]["roles"]
                            ["U"]["tensor_id"]].float()
                q = q3(m)
                e = m - q
                d = g + MU * m
                ud, sd, vd = torch.linalg.svd(d, full_matrices=False)
                x = sd / (d.norm() + 1e-30)
                lin = x < X_SPLIT
                nor = ~lin
                def block(mask):
                    if not bool(mask.any()):
                        return torch.zeros_like(e)
                    uu = ud[:, mask]
                    vv = vd[mask, :]
                    return uu @ (uu.T @ e @ vv.T) @ vv
                e_lin = block(lin)
                e_nor = block(nor)
                variants = {
                    "none": q,
                    "linear": q + e_lin,
                    "normal": q + e_nor,
                    "all": m,
                }
                for variant, mh in variants.items():
                    met = metrics(mh, g, u)
                    rows.append({
                        "seed": seed, "update": update,
                        "layer": int(name.split(".")[2]), "matrix": name,
                        "variant": variant,
                        "linear_mode_fraction": float(lin.float().mean()),
                        "linear_energy_fraction":
                            float((sd[lin] ** 2).sum() / (sd ** 2).sum()),
                        **met,
                    })
            del tensors
            print(seed, update, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "ns_region.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    print(f"{'variant':7s} {'n':>4s} {'relL2':>8s} {'cos':>8s}")
    for v in ("none", "linear", "normal", "all"):
        items = groups[v]
        print(f"{v:7s} {len(items):4d} "
              f"{st.mean(float(x['rel_U']) for x in items):8.4f} "
              f"{st.mean(float(x['cos_U']) for x in items):8.4f}")
    base = st.mean(float(x["rel_U"]) for x in groups["none"])
    for v in ("linear", "normal"):
        red = base - st.mean(float(x["rel_U"]) for x in groups[v])
        print(v, "reduction", round(red, 4),
              "mode frac", round(st.mean(float(x["linear_mode_fraction"]) for x in groups[v]), 3),
              "energy frac", round(st.mean(float(x["linear_energy_fraction"]) for x in groups[v]), 3))
    print("wrote", OUT / "ns_region.csv")


if __name__ == "__main__":
    main()
