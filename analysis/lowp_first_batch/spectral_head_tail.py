#!/usr/bin/env python3
"""Clean spectral head/tail quantization: quantize the singular values only.

M = U diag(sigma) V^T; head = leading modes explaining 90% squared energy,
tail = the rest.  U and V stay exact, so the quantization error is diagonal
in the singular basis (no cross-subspace leakage by construction).

Variants:
  baseline   quantize all sigma with one global max scale
  separate   quantize head and tail sigma with their own band max scales
  only_tail  head sigma exact, quantize tail sigma
  only_head  tail sigma exact, quantize head sigma
  all        exact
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
OUT = ROOT / "results" / "lowp_first_batch" / "spectral_head_tail"
MU = 0.95
UPDATES = (128, 512, 1024, 2048, 4096)


def ns(x: torch.Tensor) -> torch.Tensor:
    return zeropower_newton_schulz(
        x, steps=5, coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7).float()


def q3(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (torch.round(x / scale * 3).clamp(-3, 3) / 3 * scale).float()


def metrics(m_hat: torch.Tensor, g: torch.Tensor, u_ref: torch.Tensor) -> dict:
    u_hat = ns(g + MU * m_hat)
    rn = float(u_ref.norm())
    un = float(u_hat.norm())
    cos = float((u_hat * u_ref).sum() / (rn * un))
    return {"rel_U": float((u_hat - u_ref).norm()) / rn, "cos_U": cos,
            "angle_deg": math.degrees(math.acos(max(-1.0, min(1.0, cos))))}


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
                u_ref = tensors[manifest["parameters"][name]["roles"]
                                ["U"]["tensor_id"]].float()
                u, s, vh = torch.linalg.svd(m, full_matrices=False)
                energy = s ** 2
                cum = torch.cumsum(energy, 0) / energy.sum()
                k = min(max(int((cum < 0.90).sum()) + 1, 2), s.numel())
                head = torch.zeros_like(s, dtype=torch.bool)
                head[:k] = True
                tail = ~head
                s_global = float(s.max())
                s_head = float(s[head].max()) if head.any() else s_global
                s_tail = float(s[tail].max()) if tail.any() else s_global
                sh = q3(s[head], s_head)
                st_ = q3(s[tail], s_tail)
                sg = q3(s, s_global)
                variants = {
                    "baseline": sg,
                    "separate": torch.cat([sh, st_]),
                    "only_tail": torch.cat([s[head], st_]),
                    "only_head": torch.cat([sh, s[tail]]),
                    "all": s,
                }
                for variant, shat in variants.items():
                    m_hat = (u * shat) @ vh
                    rows.append({"seed": seed, "update": update,
                                 "layer": int(name.split(".")[2]),
                                 "matrix": name, "variant": variant,
                                 "head_modes": k, "n_modes": int(s.numel()),
                                 **metrics(m_hat, g, u_ref)})
            del tensors
            print(seed, update, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "spectral_head_tail.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    print(f"{'variant':10s} {'relL2':>8s} {'cos':>8s} {'angle':>8s}")
    for v in ("baseline", "separate", "only_tail", "only_head", "all"):
        items = groups[v]
        print(f"{v:10s} {st.mean(float(x['rel_U']) for x in items):8.4f} "
              f"{st.mean(float(x['cos_U']) for x in items):8.4f} "
              f"{st.mean(float(x['angle_deg']) for x in items):8.2f}")
    items = groups["baseline"]
    print("head modes mean", round(st.mean(float(x["head_modes"]) for x in items), 2),
          "of", round(st.mean(float(x["n_modes"]) for x in items), 1))
    print("wrote", OUT / "spectral_head_tail.csv")


if __name__ == "__main__":
    main()
