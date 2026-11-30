"""Role x type structural metrics from the structural-emergence snapshots.

Writes two CSV tables used in the closing-materials document:

* stable rank  = ||X||_F^2 / sigma_max^2
* head share   = max over 6 head blocks of the energy share (Q/K/V by rows, O by columns)

Roles: G, M_t_candidate, D, U, W_before.  Types: Q, K, V, O, W1, W2, DWN.
Usage:
    python analysis/structural_emergence/se_role_type_metrics.py \
        --root /mnt/d/experiments/structural_emergence_output/structural_emergence \
        --out /tmp/role_type_metrics
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

ROLES = ("G", "M_t_candidate", "D", "U", "W_before")
TYPES = ("Q", "K", "V", "O", "W1", "W2", "DWN")
HEAD_DIM = 64


def stable_rank(x: torch.Tensor) -> float:
    s = torch.linalg.svdvals(x.float())
    return float(s.pow(2).sum() / s[0].pow(2))


def max_head_share(x: torch.Tensor, axis: str) -> float:
    n = x.shape[0] // HEAD_DIM if axis == "row" else x.shape[1] // HEAD_DIM
    if axis == "row":
        energy = [float((x[i * HEAD_DIM:(i + 1) * HEAD_DIM] ** 2).sum()) for i in range(n)]
    else:
        energy = [float((x[:, i * HEAD_DIM:(i + 1) * HEAD_DIM] ** 2).sum()) for i in range(n)]
    total = sum(energy)
    return max(energy) / total if total else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", default=["seed0", "seed1"])
    ap.add_argument("--updates", nargs="+", type=int, default=[1024, 4096, 8192])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for update in args.updates:
            snap = Path(args.root) / seed / "snapshots" / f"update_{update:06d}"
            man = json.loads(snap.with_suffix(".manifest.json").read_text())
            ten = torch.load(snap.with_suffix(".pt"), map_location="cpu",
                             weights_only=False)["tensors"]
            for layer in range(6):
                key_attn = f"transformer.h.{layer}.attn.c_attn.weight"
                key_proj = f"transformer.h.{layer}.attn.c_proj.weight"

                def role(name, r):
                    return ten[man["parameters"][name]["roles"][r]["tensor_id"]].float()

                for r in ROLES:
                    attn = role(key_attn, r)
                    for tag, sub, axis in (("Q", attn[:384], "row"), ("K", attn[384:768], "row"),
                                           ("V", attn[768:1152], "row")):
                        rows.append({"seed": seed, "update": update, "layer": layer,
                                     "role": r, "type": tag,
                                     "stable_rank": stable_rank(sub),
                                     "max_head_share": max_head_share(sub, axis)})
                    proj = role(key_proj, r)
                    rows.append({"seed": seed, "update": update, "layer": layer,
                                 "role": r, "type": "O",
                                 "stable_rank": stable_rank(proj),
                                 "max_head_share": max_head_share(proj, "col")})
                    for tag, pn in (("W1", "mlp.w1.weight"), ("W2", "mlp.w2.weight"),
                                    ("DWN", "mlp.c_proj.weight")):
                        mat = role(f"transformer.h.{layer}.{pn}", r)
                        rows.append({"seed": seed, "update": update, "layer": layer,
                                     "role": r, "type": tag,
                                     "stable_rank": stable_rank(mat),
                                     "max_head_share": ""})
            del ten
            print(f"[metrics] {seed} update {update}", flush=True)

    path = out / "role_type_metrics.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    main()
