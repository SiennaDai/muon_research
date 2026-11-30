"""Role x type structural tables from the structural-emergence snapshots.

Writes three CSV files used by the closing materials:

* ``stable_rank_by_update.csv``  -- seed/update/layer/role/type, stable rank
* ``spectral_band_shares.csv``   -- rank-thirds energy shares (seed/role/type)
* ``role_pair_cosine.csv``       -- flattened-cosine medians (role_a/role_b/type)

Usage:
    python analysis/structural_emergence/se_role_type_metrics.py \
        --root /mnt/d/experiments/structural_emergence_output/structural_emergence \
        --out  platform/docs/data
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import torch

ROLES = ("G", "M_t_candidate", "D", "U", "W_before")
TYPES = ("Q", "K", "V", "O", "W1", "W2", "DWN")
PAIRS = (("G", "M_t_candidate"), ("G", "D"), ("G", "U"), ("M_t_candidate", "D"),
         ("M_t_candidate", "U"), ("D", "U"), ("D", "W_before"), ("U", "W_before"),
         ("G", "W_before"), ("M_t_candidate", "W_before"))
NODES = (1, 8, 32, 48, 56, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
BAND_NODES = (1024, 4096, 8192)


def stable_rank(x: torch.Tensor) -> float:
    s = torch.linalg.svdvals(x.float())
    return float(s.pow(2).sum() / s[0].pow(2))


def max_head_share(x: torch.Tensor, axis: str) -> float:
    n = x.shape[0] // 64 if axis == "row" else x.shape[1] // 64
    if axis == "row":
        energy = [float((x[i * 64:(i + 1) * 64] ** 2).sum()) for i in range(n)]
    else:
        energy = [float((x[:, i * 64:(i + 1) * 64] ** 2).sum()) for i in range(n)]
    total = sum(energy)
    return max(energy) / total if total else 0.0


def band_shares(x: torch.Tensor):
    s = torch.linalg.svdvals(x.float()).pow(2)
    n = s.numel()
    k1, k2 = n // 3, 2 * n // 3
    total = float(s.sum())
    return float(s[:k1].sum() / total), float(s[k1:k2].sum() / total), float(s[k2:].sum() / total)


def matrices(ten, man, layer, role):
    def role_value(name):
        return ten[man["parameters"][name]["roles"][role]["tensor_id"]].float()

    attn = role_value(f"transformer.h.{layer}.attn.c_attn.weight")
    out = {"Q": attn[:384], "K": attn[384:768], "V": attn[768:1152],
           "O": role_value(f"transformer.h.{layer}.attn.c_proj.weight"),
           "W1": role_value(f"transformer.h.{layer}.mlp.w1.weight"),
           "W2": role_value(f"transformer.h.{layer}.mlp.w2.weight"),
           "DWN": role_value(f"transformer.h.{layer}.mlp.c_proj.weight")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", default=["seed0", "seed1"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sr_rows, hs_rows, band, cosine = [], [], defaultdict(list), defaultdict(list)
    for seed in args.seeds:
        for update in NODES:
            snap = Path(args.root) / seed / "snapshots" / f"update_{update:06d}"
            man = json.loads(snap.with_suffix(".manifest.json").read_text())
            ten = torch.load(snap.with_suffix(".pt"), map_location="cpu",
                             weights_only=False)["tensors"]
            for layer in range(6):
                mats = {role: matrices(ten, man, layer, role) for role in ROLES}
                for role in ROLES:
                    for typ in TYPES:
                        x = mats[role][typ]
                        sr_rows.append({"seed": seed, "update": update, "layer": layer,
                                        "role": role, "type": typ,
                                        "stable_rank": round(stable_rank(x), 4)})
                        if typ in ("Q", "K", "V", "O"):
                            hs_rows.append({"seed": seed, "update": update, "layer": layer,
                                            "role": role, "type": typ,
                                            "head_max_share": round(max_head_share(
                                                x, "col" if typ == "O" else "row"), 4)})
                        if update in BAND_NODES:
                            band[(seed, role, typ)].append(band_shares(x))
                if update in BAND_NODES:
                    for role_a, role_b in PAIRS:
                        for typ in TYPES:
                            x = mats[role_a][typ].reshape(-1)
                            y = mats[role_b][typ].reshape(-1)
                            cosine[(role_a, role_b, typ)].append(
                                float(torch.dot(x, y) / (x.norm() * y.norm())))
            del ten
            print(f"[metrics] {seed} update {update}", flush=True)

    with (out / "stable_rank_by_update.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sr_rows[0]))
        writer.writeheader()
        writer.writerows(sr_rows)

    with (out / "head_max_share.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(hs_rows[0]))
        writer.writeheader()
        writer.writerows(hs_rows)

    with (out / "spectral_band_shares.csv").open("w", newline="") as fh:
        fh.write("seed,role,type,top,middle,tail\n")
        for (seed, role, typ), values in sorted(band.items()):
            fh.write(f"{seed},{role},{typ},{st.median(v[0] for v in values):.4f},"
                     f"{st.median(v[1] for v in values):.4f},{st.median(v[2] for v in values):.4f}\n")

    with (out / "role_pair_cosine.csv").open("w", newline="") as fh:
        fh.write("role_a,role_b,type,median_cosine\n")
        for (role_a, role_b, typ), values in sorted(cosine.items()):
            fh.write(f"{role_a},{role_b},{typ},{st.median(values):.4f}\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
