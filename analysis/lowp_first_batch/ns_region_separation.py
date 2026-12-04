#!/usr/bin/env python3
"""2x2 comparison: NS-region pre-separation vs post write-back.

Regions are defined on D = G + mu M by x_i = s_i / ||D||_F:
  near-linear: x < 0.005
  normalized : x >= 0.005
Variants:
  baseline   Q3(M)
  pre_lin    M_lin + Q3(M - M_lin)
  pre_nor    M_nor + Q3(M - M_nor)
  post_lin   Q3(M) + E_lin
  post_nor   Q3(M) + E_nor
  all        M
where M_X is the projection of M onto region X in D's singular basis and
E_X is the projection of E = M - Q3(M).  Metric: post-NS update relL2 / cosine.
"""
from __future__ import annotations

import csv
import json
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
OUT = ROOT / "results" / "lowp_first_batch" / "ns_region_separation"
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

                def proj(mat, mask):
                    if not bool(mask.any()):
                        return torch.zeros_like(mat)
                    uu = ud[:, mask]
                    vv = vd[mask, :]
                    return uu @ (uu.T @ mat @ vv.T) @ vv

                m_lin = proj(m, lin)
                m_nor = proj(m, nor)
                e_lin = proj(e, lin)
                e_nor = proj(e, nor)
                variants = {
                    "baseline": q,
                    "separate": q3(m_lin) + q3(m_nor),
                    "pre_lin": m_lin + q3(m - m_lin),
                    "pre_nor": m_nor + q3(m - m_nor),
                    "post_lin": q + e_lin,
                    "post_nor": q + e_nor,
                    "all": m,
                }
                for variant, mh in variants.items():
                    rows.append({
                        "seed": seed, "update": update,
                        "layer": int(name.split(".")[2]), "matrix": name,
                        "variant": variant,
                        "lin_mode_fraction": float(lin.float().mean()),
                        "lin_energy_fraction":
                            float((sd[lin] ** 2).sum() / (sd ** 2).sum()),
                        **metrics(mh, g, u),
                    })
            del tensors
            print(seed, update, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "separation.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    print(f"{'variant':9s} {'n':>4s} {'relL2':>8s} {'cos':>8s}")
    for v in ("baseline", "separate", "pre_lin", "post_lin", "pre_nor", "post_nor", "all"):
        items = groups[v]
        print(f"{v:9s} {len(items):4d} "
              f"{st.mean(float(x['rel_U']) for x in items):8.4f} "
              f"{st.mean(float(x['cos_U']) for x in items):8.4f}")
    print("wrote", OUT / "separation.csv")


if __name__ == "__main__":
    main()
