#!/usr/bin/env python3
"""How does the head/normalized-region quantization error affect the NS output?

For each matrix:
  D = G + mu M, SVD(D), x = s/||D||_F
  near-linear: x < 0.005; normalized: x >= 0.005
  E = M - Q3(M); E_head = projection of E on normalized D modes
                 E_tail = projection on near-linear D modes
Variants: reference M, M+E_head, M+E_tail, M+E.
Metrics: post-NS relL2 / cosine / angle.
For the head-only variant, project the output error dU = U_head - U_ref onto
D's singular basis and report the energy in lin-lin, nor-nor and cross blocks.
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
OUT = ROOT / "results" / "lowp_first_batch" / "head_error_influence"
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


def metrics(u_hat: torch.Tensor, u_ref: torch.Tensor) -> dict:
    rn = float(u_ref.norm())
    un = float(u_hat.norm())
    cos = float((u_hat * u_ref).sum() / (rn * un))
    return {"rel_U": float((u_hat - u_ref).norm()) / rn, "cos_U": cos,
            "angle_deg": math.degrees(math.acos(max(-1.0, min(1.0, cos))))}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--definition", default="sensitivity",
                    choices=("sensitivity", "nsregions"))
    args = ap.parse_args()
    definition = args.definition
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
                u_ref = tensors[manifest["parameters"][name]["roles"]
                                ["U"]["tensor_id"]].float()
                q = q3(m)
                e = m - q
                d = g + MU * m
                if definition == "sensitivity":
                    basis = m
                    ud, sd, vd = torch.linalg.svd(basis, full_matrices=False)
                    energy = sd ** 2
                    cum = torch.cumsum(energy, 0) / energy.sum()
                    k_head = int((cum < 0.90).sum()) + 1
                    k_head = min(max(k_head, 2), sd.numel())
                    nor = torch.zeros_like(sd, dtype=torch.bool)
                    nor[:k_head] = True
                    lin = ~nor
                else:
                    basis = d
                    ud, sd, vd = torch.linalg.svd(basis, full_matrices=False)
                    x = sd / (basis.norm() + 1e-30)
                    lin = x < X_SPLIT
                    nor = ~lin

                def proj(mat, mask):
                    if not bool(mask.any()):
                        return torch.zeros_like(mat)
                    uu = ud[:, mask]
                    vv = vd[mask, :]
                    return uu @ (uu.T @ mat @ vv.T) @ vv

                def proj_cross(mat, mu, mv):
                    if not bool(mu.any()) or not bool(mv.any()):
                        return torch.zeros_like(mat)
                    uu = ud[:, mu]
                    vv = vd[mv, :]
                    return uu @ (uu.T @ mat @ vv.T) @ vv

                e_head = proj(e, nor)
                e_tail = proj(e, lin)
                e_cross = proj_cross(e, lin, nor) + proj_cross(e, nor, lin)
                e_out = e - e_head - e_tail - e_cross
                e_head_frac = float((e_head ** 2).sum() / (e ** 2).sum())
                e_tail_frac = float((e_tail ** 2).sum() / (e ** 2).sum())
                e_cross_frac = float((e_cross ** 2).sum() / (e ** 2).sum())
                e_out_frac = float((e_out ** 2).sum() / (e ** 2).sum())
                variants = {"ref": m, "head": m - e_head,
                            "tail": m - e_tail, "cross": m - e_cross,
                            "outside": m - e_out, "both": m - e}
                u_hats = {}
                for variant, mh in variants.items():
                    u_hats[variant] = ns(g + MU * mh)
                    met = metrics(u_hats[variant], u_ref)
                    rows.append({"seed": seed, "update": update,
                                 "layer": int(name.split(".")[2]),
                                 "matrix": name, "variant": variant,
                                 "e_head_frac": e_head_frac,
                                 "e_tail_frac": e_tail_frac,
                                 "e_cross_frac": e_cross_frac,
                                 "e_out_frac": e_out_frac, **met})
                # output error of the head-only variant, in D's singular basis
                du = u_hats["head"] - u_ref
                spec = ud.T @ du @ vd.T
                def energy(ri, ci):
                    return float((spec[ri][:, ci] ** 2).sum())
                e_ll = energy(lin, lin)
                e_nn = energy(nor, nor)
                e_cross = energy(lin, nor) + energy(nor, lin)
                tot = e_ll + e_nn + e_cross
                rows.append({"seed": seed, "update": update,
                             "layer": int(name.split(".")[2]),
                             "matrix": name, "variant": "head_output_split",
                             "e_head_frac": 0.0, "e_tail_frac": 0.0,
                             "e_cross_frac": 0.0, "e_out_frac": 0.0,
                             "rel_U": e_ll / tot, "cos_U": e_nn / tot,
                             "angle_deg": e_cross / tot})
            del tensors
            print(seed, update, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"head_error_{definition}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    print(f"{'variant':18s} {'relL2':>8s} {'cos':>8s} {'angle':>8s}")
    for v in ("ref", "head", "tail", "cross", "outside", "both"):
        items = groups[v]
        print(f"{v:18s} {st.mean(float(x['rel_U']) for x in items):8.4f} "
              f"{st.mean(float(x['cos_U']) for x in items):8.4f} "
              f"{st.mean(float(x['angle_deg']) for x in items):8.2f}")
    split = groups["head_output_split"]
    print("head-output split: lin-lin", round(st.mean(float(x['rel_U']) for x in split), 4),
          "nor-nor", round(st.mean(float(x['cos_U']) for x in split), 4),
          "cross", round(st.mean(float(x['angle_deg']) for x in split), 4))
    print("error energy: head", round(st.mean(float(x['e_head_frac']) for x in groups['both']), 4),
          "tail", round(st.mean(float(x['e_tail_frac']) for x in groups['both']), 4),
          "cross", round(st.mean(float(x['e_cross_frac']) for x in groups['both']), 4),
          "outside", round(st.mean(float(x['e_out_frac']) for x in groups['both']), 4))
    print("wrote", OUT / f"head_error_{definition}.csv")


if __name__ == "__main__":
    main()
