#!/usr/bin/env python3
"""Write-back comparison: head band vs entries quantized to zero.

Production INT4 dynamic-b2048 on 300 FP32 Muon matrices (2 seeds x updates
128/512/1024/2048/4096 x 6 layers x 5 matrices).  Variants:
  none   quantized state Q(M)
  head   Q(M) + top-10%-active-mode error
  zero   Q(M) + error on entries where Q(M) == 0
  all    M (reference)
Metric: update relative L2 / cosine vs NS(G + mu M).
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
from optim.state_simulation import persist_state  # noqa: E402

SNAP_ROOT = Path("/mnt/d/experiments/structural_emergence_output/structural_emergence")
OUT = ROOT / "results" / "lowp_first_batch" / "zero_mask_writeback"
MU = 0.95
UPDATES = (128, 512, 1024, 2048, 4096)


def ns(x: torch.Tensor) -> torch.Tensor:
    from optim.muon_reference import zeropower_newton_schulz
    return zeropower_newton_schulz(
        x, steps=5, coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7).float()


def quantize(m: torch.Tensor, kind: str = "int3") -> torch.Tensor:
    if kind == "int4":
        return persist_state(m.clone(), "int4_dynamic_momentum", "muon_momentum",
                             quantization_granularity="blockwise",
                             quantization_block_size=2048).float()
    flat = m.reshape(-1)
    blocks = flat.reshape(-1, 2048).abs()
    s = blocks.amax(dim=1).clamp_min(1e-30)
    q = torch.round(flat / s.repeat_interleave(2048)[:flat.numel()] * 3).clamp(-3, 3) / 3
    return (q * s.repeat_interleave(2048)[:flat.numel()]).reshape(m.shape)


def metrics(m_ref: torch.Tensor, m_hat: torch.Tensor, g: torch.Tensor,
            u_ref: torch.Tensor) -> dict:
    u_hat = ns(g + MU * m_hat)
    rn = float(u_ref.norm())
    un = float(u_hat.norm())
    return {
        "rel_U": float((u_hat - u_ref).norm()) / rn,
        "cos_U": float((u_hat * u_ref).sum() / (rn * un)),
        "rel_M": float((m_hat - m_ref).norm() / m_ref.norm()),
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantizer", default="int3", choices=("int3", "int4"))
    args = ap.parse_args()
    kind = args.quantizer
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
                q = quantize(m, kind)
                e = m - q
                zero = (q == 0)
                uu, ss, vv = torch.linalg.svd(m, full_matrices=False)
                active = ss >= 1e-6 * ss[0]
                r = int(active.sum())
                h = max(1, int(math.ceil(0.1 * r)))
                e_head = uu[:, :h] @ (uu[:, :h].T @ e @ vv[:h].T) @ vv[:h]
                variants = {
                    "none": q,
                    "head": q + e_head,
                    "zero": q + e * zero,
                    "all": m,
                }
                base = metrics(m, q, g, u)
                for variant, mh in variants.items():
                    met = metrics(m, mh, g, u)
                    rows.append({
                        "seed": seed, "update": update,
                        "layer": int(name.split(".")[2]), "matrix": name,
                        "variant": variant, "zero_fraction": float(zero.float().mean()),
                        "head_mode_fraction": h / r if r else 0.0,
                        "restored_fraction": float((zero.float().mean() if variant == "zero"
                                                    else (h / r if variant == "head"
                                                          else (1.0 if variant == "all" else 0.0)))),
                        **met,
                    })
            del tensors
            print(seed, update, "done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"writeback_{kind}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    print(f"{'variant':7s} {'n':>4s} {'relL2':>8s} {'cos':>8s} {'relM':>8s}")
    for variant in ("none", "head", "zero", "all"):
        items = groups[variant]
        print(f"{variant:7s} {len(items):4d} "
              f"{st.mean(float(x['rel_U']) for x in items):8.4f} "
              f"{st.mean(float(x['cos_U']) for x in items):8.4f} "
              f"{st.mean(float(x['rel_M']) for x in items):8.4f}")
    print("mean zero fraction", st.mean(float(x["zero_fraction"]) for x in groups["none"]))
    print("wrote", OUT / f"writeback_{kind}.csv")


if __name__ == "__main__":
    main()
