#!/usr/bin/env python3
"""M2 range diagnostic on stored FP32 Muon snapshots.

Two measurements for the Top-k separation mechanism:

1. Random-k scale ratio: remove a random rank-k set of singular modes instead
   of the top-k modes; measure the residual/matrix block-scale ratio and the
   update fidelity.  Under the range mechanism the random residual keeps the
   top energy, so its scale ratio stays near 1 and the gain stays near 0.

2. Shared-scale variant B: pre-quantization separation with the residual
   quantized at its own p98 scale (A, production) vs at the full matrix's p98
   scale (B).  B removes the scale advantage while keeping the same quantizer.

Variants (same rank, same 64-word 2-D codebook, 6 bit/pair, block 2048):
  A  top-k exact (BF16) + residual own p98 scale
  B  top-k exact (BF16) + residual full-matrix p98 scale
  C  quantize M, then replace its top-k component with exact top-k
  D  random rank-k modes + residual own p98 scale
  E  direct quantization of M

For fused c_attn, Q/K/V are encoded separately but the update metric is
computed on the full 1152x384 matrix with the other two splits left exact
(leave-one-split-out), so NS is applied to the same matrix shape as training.

Usage:
  python -u analysis/lowp_first_batch/m2_range_diagnostic.py \
      --out results/lowp_first_batch/m2_range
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
RANK = {"Q": 2, "K": 2, "V": 8, "O": 8, "gate": 2, "up": 2, "down": 2}
SPLITS = (("Q", slice(0, 384)), ("K", slice(384, 768)), ("V", slice(768, 1152)))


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


def encode_residual(res: torch.Tensor, codebook: torch.Tensor,
                    scales: torch.Tensor | None = None):
    flat = res.reshape(-1)
    groups = flat.reshape(-1, GROUP)
    if scales is None:
        scales = block_scales(flat)
    pair_scales = scales.repeat_interleave(BLOCK // GROUP)[:groups.shape[0]]
    safe = pair_scales.clamp_min(TINY)
    x = (groups / safe[:, None]).clamp(-1, 1)
    idx = quantize(x, codebook)
    hat = (codebook[idx] * safe[:, None]).reshape(res.shape)
    zero_idx = int((codebook.abs().sum(dim=1) == 0).nonzero()[0])
    zero_rate = float((idx == zero_idx).float().mean())
    return hat, scales, zero_rate


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def update_metrics(m_hat: torch.Tensor, g: torch.Tensor, u_ref: torch.Tensor) -> dict:
    u_hat = ns(g + MU * m_hat)
    rn = float(u_ref.norm())
    un = float(u_hat.norm())
    return {
        "rel_U": float((u_hat - u_ref).norm()) / rn if rn > 0 else float("nan"),
        "cos_U": float((u_hat * u_ref).sum() / (rn * un)) if rn > 0 and un > 0 else float("nan"),
    }


def reconstructions(m: torch.Tensor, codebook: torch.Tensor, rank: int, seed: int) -> dict:
    """Return {variant: (m_hat, scale_ratio, zero_rate)} for one matrix/split."""
    u_full, s_full_vals, vh_full = torch.linalg.svd(m, full_matrices=False)
    k = min(rank, s_full_vals.numel())
    uk, sk, vhk = u_full[:, :k], s_full_vals[:k], vh_full[:k]
    low = bf16((uk * sk) @ vhk)
    res_top = m - low
    s_full = block_scales(m.reshape(-1))
    s_res = block_scales(res_top.reshape(-1))
    ratio = s_res / s_full.clamp_min(TINY)
    out = {}

    hat, _, zr = encode_residual(res_top, codebook, s_res)
    out["A_topk_own"] = (low + hat, float(ratio.median()), zr)

    hat_b, _, zr_b = encode_residual(res_top, codebook, s_full)
    out["B_topk_shared"] = (low + hat_b, float(ratio.median()), zr_b)

    q_m, _, zr_c = encode_residual(m, codebook, s_full)
    proj = uk @ (uk.T @ q_m @ vhk.T) @ vhk
    out["C_post"] = (q_m - proj + low, float(ratio.median()), zr_c)

    gen = torch.Generator().manual_seed(seed)
    ridx = torch.randperm(min(m.shape), generator=gen)[:k].sort().values
    low_r = bf16((u_full[:, ridx] * s_full_vals[ridx]) @ vh_full[ridx])
    res_rand = m - low_r
    s_rand = block_scales(res_rand.reshape(-1))
    ratio_rand = s_rand / s_full.clamp_min(TINY)
    hat_d, _, zr_d = encode_residual(res_rand, codebook, s_rand)
    out["D_random_own"] = (low_r + hat_d, float(ratio_rand.median()), zr_d)

    q_e, _, zr_e = encode_residual(m, codebook, s_full)
    out["E_direct"] = (q_e, 1.0, zr_e)
    return out


def run_matrix(m: torch.Tensor, g: torch.Tensor, u_ref: torch.Tensor,
               codebook: torch.Tensor, rank: int, seed: int) -> list[dict]:
    rows = []
    for variant, (hat, ratio, zr) in reconstructions(m, codebook, rank, seed).items():
        rows.append({"variant": variant,
                     "rel_M": float((hat - m).norm() / m.norm()),
                     "scale_ratio": ratio, "zero_rate": zr,
                     **update_metrics(hat, g, u_ref)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/lowp_first_batch/m2_range")
    ap.add_argument("--seeds", default="seed0,seed1")
    ap.add_argument("--updates", default="1024,4096,8192")
    ap.add_argument("--layers", default="0,1,2,3,4,5")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = tuple(s.strip() for s in args.seeds.split(","))
    updates = tuple(int(x) for x in args.updates.split(","))
    layers = tuple(int(x) for x in args.layers.split(","))
    if args.smoke:
        seeds, updates, layers = ("seed0",), (1024,), (0,)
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
                        m_slice = m[sl]
                        hats = reconstructions(m_slice, codebook, RANK[typ],
                                               2026 + layer * 10 + 1)
                        for variant, (hat, ratio, zr) in hats.items():
                            full = m.clone()
                            full[sl] = hat
                            rows.append({
                                "seed": seed, "update": update, "layer": layer,
                                "matrix": typ, "rank": RANK[typ], "variant": variant,
                                "rel_M": float((hat - m_slice).norm() / m_slice.norm()),
                                "scale_ratio": ratio, "zero_rate": zr,
                                **update_metrics(full, g, u)})
                else:
                    if "attn.c_proj" in name:
                        typ = "O"
                    elif "mlp.w1" in name:
                        typ = "gate"
                    elif "mlp.w2" in name:
                        typ = "up"
                    elif "mlp.c_proj" in name:
                        typ = "down"
                    else:
                        continue
                    for row in run_matrix(role(manifest, tensors, name, "M_t_candidate"),
                                          role(manifest, tensors, name, "G"),
                                          role(manifest, tensors, name, "U"),
                                          codebook, RANK[typ],
                                          2026 + layer * 10 + 1 + len(typ)):
                        rows.append({"seed": seed, "update": update, "layer": layer,
                                     "matrix": typ, "rank": RANK[typ], **row})
            del tensors
            print(f"[{seed} u{update}] done", flush=True)

    path = args.out / "m2_range.csv"
    fields = ["seed", "update", "layer", "matrix", "rank", "variant",
              "rel_M", "rel_U", "cos_U", "scale_ratio", "zero_rate"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["matrix"], row["variant"])].append(row)
    summary = []
    for (matrix, variant), items in sorted(groups.items()):
        def med(key):
            vals = [float(r[key]) for r in items if math.isfinite(float(r[key]))]
            return st.median(vals) if vals else float("nan")
        summary.append({"matrix": matrix, "variant": variant, "n": len(items),
                        "rel_M": med("rel_M"), "rel_U": med("rel_U"),
                        "cos_U": med("cos_U"), "scale_ratio": med("scale_ratio"),
                        "zero_rate": med("zero_rate")})
    with (args.out / "m2_range_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("wrote", path)


if __name__ == "__main__":
    main()
