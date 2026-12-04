#!/usr/bin/env python3
"""Per-type rank sweep from a common rank-8 baseline.

For Q/K/V/O/gate/up/down, encode at ranks 0/1/2/4/8/12/16 with the production
codec (BF16 top-k factors + p98 block scale + 64-word 2-D VQ, 6 bit/pair).
Q/K/V are evaluated on the full fused c_attn with the other splits exact.

Outputs the raw per-instance CSV and a per-(type, rank) summary.  The derived
"cost of reducing rank" table is computed by analyze_rank_sweep.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path("/mnt/d/muon_research")
SNAP_ROOT = Path("/mnt/d/experiments/structural_emergence_output/structural_emergence")
BENCH = Path("/mnt/d/experiments/lowp-optimizer-bench")
sys.path.insert(0, str(BENCH / "src"))
from optim.muon_reference import zeropower_newton_schulz  # noqa: E402

CODEBOOK_PATH = BENCH / "reports/muon_vector_int3_robustness/calibration_codebooks.pt"
MU = 0.95
BLOCK = 2048
GROUP = 2
TINY = torch.finfo(torch.float32).tiny
SPLITS = (("Q", slice(0, 384)), ("K", slice(384, 768)), ("V", slice(768, 1152)))
TYPE_SUFFIX = {"O": "attn.c_proj", "gate": "mlp.w1", "up": "mlp.w2",
               "down": "mlp.c_proj"}


def ns(x: torch.Tensor) -> torch.Tensor:
    return zeropower_newton_schulz(
        x, steps=5, coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7
    ).float()


def load_snapshot(seed: str, update: int) -> tuple[dict, dict]:
    snap = SNAP_ROOT / seed / "snapshots" / f"update_{update:06d}"
    manifest = json.loads(snap.with_suffix(".manifest.json").read_text())
    payload = torch.load(snap.with_suffix(".pt"), map_location="cpu",
                         weights_only=False)
    return manifest, payload["tensors"]


def role(manifest: dict, tensors: dict, name: str, key: str) -> torch.Tensor:
    return tensors[manifest["parameters"][name]["roles"][key]["tensor_id"]].float()


def block_scales(flat: torch.Tensor) -> torch.Tensor:
    assert flat.numel() % BLOCK == 0, flat.numel()
    blocks = flat.reshape(-1, BLOCK).abs()
    k = min(BLOCK, max(1, int(round(0.98 * (BLOCK - 1))) + 1))
    return torch.kthvalue(blocks, k, dim=1).values.clamp_min(TINY)


def quantize(x: torch.Tensor, codebook: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    idx = torch.empty(x.shape[0], dtype=torch.long)
    for start in range(0, x.shape[0], chunk):
        end = min(start + chunk, x.shape[0])
        idx[start:end] = torch.cdist(x[start:end], codebook).argmin(dim=1)
    return idx


def encode_residual(res: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    flat = res.reshape(-1)
    groups = flat.reshape(-1, GROUP)
    scales = block_scales(flat)
    pair_scales = scales.repeat_interleave(BLOCK // GROUP)[:groups.shape[0]]
    safe = pair_scales.clamp_min(TINY)
    x = (groups / safe[:, None]).clamp(-1, 1)
    idx = quantize(x, codebook)
    return (codebook[idx] * safe[:, None]).reshape(res.shape)


def bits_per_scalar(shape: tuple[int, int], rank: int) -> float:
    m, n = shape
    factor = 16.0 * rank * (m + n + 1) / (m * n) if rank > 0 else 0.0
    scales = 32.0 * math.ceil(m * n / BLOCK) / (m * n)
    return factor + scales + 3.0


def update_metrics(m_hat: torch.Tensor, g: torch.Tensor, u_ref: torch.Tensor) -> dict:
    u_hat = ns(g + MU * m_hat)
    rn = float(u_ref.norm())
    un = float(u_hat.norm())
    return {
        "rel_U": float((u_hat - u_ref).norm()) / rn if rn > 0 else float("nan"),
        "cos_U": float((u_hat * u_ref).sum() / (rn * un)) if rn > 0 and un > 0 else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/lowp_first_batch/rank_sweep_down")
    ap.add_argument("--seeds", default="seed0,seed1")
    ap.add_argument("--updates", default="1024,4096,8192")
    ap.add_argument("--layers", default="0,1,2,3,4,5")
    ap.add_argument("--ranks", default="0,1,2,4,8,12,16")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = tuple(s.strip() for s in args.seeds.split(","))
    updates = tuple(int(x) for x in args.updates.split(","))
    layers = tuple(int(x) for x in args.layers.split(","))
    ranks = tuple(int(x) for x in args.ranks.split(","))
    if args.smoke:
        seeds, updates, layers, ranks = ("seed0",), (1024,), (0,), (2, 8)
    args.out.mkdir(parents=True, exist_ok=True)

    blob = torch.load(CODEBOOK_PATH, map_location="cpu", weights_only=False)
    codebooks = {
        "seed0": blob["codebooks"]["s1_k8_w64_t8_v1200"].float(),
        "seed1": blob["codebooks"]["s0_k8_w64_t8_v1200"].float(),
    }

    rows = []
    for seed in seeds:
        codebook = codebooks[seed]
        for update in updates:
            manifest, tensors = load_snapshot(seed, update)
            for name in manifest["parameters"]:
                layer = int(name.split(".")[2])
                if layer not in layers:
                    continue
                if "attn.c_attn" in name:
                    m = role(manifest, tensors, name, "M_t_candidate")
                    g = role(manifest, tensors, name, "G")
                    u = role(manifest, tensors, name, "U")
                    for typ, sl in SPLITS:
                        ms = m[sl]
                        uu, ss, vv = torch.linalg.svd(ms, full_matrices=False)
                        for rank in ranks:
                            k = min(rank, ss.numel())
                            if k > 0:
                                low = ((uu[:, :k] * ss[:k]) @ vv[:k]).to(torch.bfloat16).float()
                            else:
                                low = torch.zeros_like(ms)
                            hat = low + encode_residual(ms - low, codebook)
                            full = m.clone()
                            full[sl] = hat
                            rows.append({
                                "seed": seed, "update": update, "layer": layer,
                                "matrix": typ, "rank": rank,
                                "bits": bits_per_scalar(ms.shape, k),
                                "rel_M": float((hat - ms).norm() / ms.norm()),
                                **update_metrics(full, g, u)})
                else:
                    typ = next((t for t, suf in TYPE_SUFFIX.items()
                                if suf in name), None)
                    if typ is None:
                        continue
                    m = role(manifest, tensors, name, "M_t_candidate")
                    g = role(manifest, tensors, name, "G")
                    u = role(manifest, tensors, name, "U")
                    uu, ss, vv = torch.linalg.svd(m, full_matrices=False)
                    for rank in ranks:
                        k = min(rank, ss.numel())
                        if k > 0:
                            low = ((uu[:, :k] * ss[:k]) @ vv[:k]).to(torch.bfloat16).float()
                        else:
                            low = torch.zeros_like(m)
                        hat = low + encode_residual(m - low, codebook)
                        rows.append({
                            "seed": seed, "update": update, "layer": layer,
                            "matrix": typ, "rank": rank,
                            "bits": bits_per_scalar(m.shape, k),
                            "rel_M": float((hat - m).norm() / m.norm()),
                            **update_metrics(hat, g, u)})
            del tensors
            print(f"[{seed} u{update}] done", flush=True)

    path = args.out / "rank_sweep_raw.csv"
    fields = ["seed", "update", "layer", "matrix", "rank", "bits",
              "rel_M", "rel_U", "cos_U"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["matrix"], row["rank"])].append(row)
    summary = []
    for (matrix, rank), items in sorted(groups.items()):
        def med(key):
            vals = [float(r[key]) for r in items if math.isfinite(float(r[key]))]
            return st.median(vals) if vals else float("nan")
        summary.append({"matrix": matrix, "rank": rank, "n": len(items),
                        "bits": med("bits"), "rel_M": med("rel_M"),
                        "rel_U": med("rel_U"), "cos_U": med("cos_U")})
    with (args.out / "rank_sweep_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("wrote", path)


if __name__ == "__main__":
    main()
