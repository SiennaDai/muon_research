#!/usr/bin/env python3
"""Top-k singular energy share per matrix type from stored FP32 snapshots.

Covers Q/K/V/O and the three MLP matrices (gate=w1, up=w2, down=c_proj).
Rows are medians over seed0/1 x updates 1024/4096/8192 x 6 layers (n=36).
"""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

import torch

ROOT = Path("/mnt/d/muon_research")
SNAP_ROOT = Path("/mnt/d/experiments/structural_emergence_output/structural_emergence")
OUT = ROOT / "platform" / "docs" / "data" / "topk_energy_by_type.csv"
TYPES = (
    ("Q", "attn.c_attn", slice(0, 384)),
    ("K", "attn.c_attn", slice(384, 768)),
    ("V", "attn.c_attn", slice(768, 1152)),
    ("O", "attn.c_proj", None),
    ("gate", "mlp.w1", None),
    ("up", "mlp.w2", None),
    ("down", "mlp.c_proj", None),
)
KS = (1, 2, 4, 8, 16)


def main() -> None:
    vals = {t: {k: [] for k in KS} for t, _, _ in TYPES}
    for seed in ("seed0", "seed1"):
        for update in (1024, 4096, 8192):
            snap = SNAP_ROOT / seed / "snapshots" / f"update_{update:06d}"
            manifest = json.loads(snap.with_suffix(".manifest.json").read_text())
            tensors = torch.load(snap.with_suffix(".pt"), map_location="cpu",
                                 weights_only=False)["tensors"]
            for layer in range(6):
                for typ, suffix, sl in TYPES:
                    name = f"transformer.h.{layer}.{suffix}.weight"
                    m = tensors[manifest["parameters"][name]["roles"]
                                ["M_t_candidate"]["tensor_id"]].float()
                    if sl is not None:
                        m = m[sl]
                    s = torch.linalg.svdvals(m).float()
                    p = s ** 2
                    p = p / p.sum()
                    for k in KS:
                        vals[typ][k].append(float(p[:k].sum()))
            del tensors
        print("seed", seed, "done", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["type", *[f"top{k}" for k in KS], "n"])
        for typ, _, _ in TYPES:
            writer.writerow([typ, *[f"{st.median(vals[typ][k]):.6f}" for k in KS],
                             len(vals[typ][2])])
    print("wrote", OUT)
    for typ, _, _ in TYPES:
        print(typ, [round(st.median(vals[typ][k]), 3) for k in KS])


if __name__ == "__main__":
    main()
