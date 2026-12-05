#!/usr/bin/env python3
"""Head/tail region quantization variants (sensitivity definition).

head = smallest leading set of M explaining 90% squared singular energy (min 2)
tail = complement
Variants:
  baseline   Q3(M)
  separate   Q3(M_head) + Q3(M_tail)
  only_tail  M_head + Q3(M_tail)      # quantize region 2 only
  only_head  Q3(M_head) + M_tail      # quantize region 1 only (control)
  all        M
Metric: post-NS update relL2 / cosine / angle.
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
OUT = ROOT / "results" / "lowp_first_batch" / "head_tail_quantization"
MU = 0.95
UPDATES = (128, 512, 1024, 2048, 4096)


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
                m_head = u[:, head] @ (u[:, head].T @ m @ vh[head, :].T) @ vh[head, :]
                m_tail = m - m_head
                variants = {
                    "baseline": q3(m),
                    "separate": q3(m_head) + q3(m_tail),
                    "only_tail": m_head + q3(m_tail),
                    "only_head": q3(m_head) + m_tail,
                    "all": m,
                }
                for variant, mh in variants.items():
                    rows.append({"seed": seed, "update": update,
                                 "layer": int(name.split(".")[2]),
                                 "matrix": name, "variant": variant,
                                 "head_modes": k, "n_modes": int(s.numel()),
                                 **metrics(ns(g + MU * mh), u_ref)})
            del tensors
            print(seed, update, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "head_tail_quantization.csv").open("w", newline="") as fh:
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
    print("wrote", OUT / "head_tail_quantization.csv")


if __name__ == "__main__":
    main()
