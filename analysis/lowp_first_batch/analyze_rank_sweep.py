#!/usr/bin/env python3
"""Derive the cost of reducing rank from the common rank-8 baseline.

Reads rank_sweep_summary.csv and reports, for each type and reduced rank r:
  d_bits = bits(8) - bits(r)
  d_rel  = rel_U(r) - rel_U(8)          (quality loss)
  d_cos  = cos_U(8) - cos_U(r)          (quality loss, direction)
  rel_per_bit = d_rel / d_bits          (lower is cheaper)
  bits_per_rel = d_bits / d_rel         (higher is cheaper)
  loss_per_bit = d_rel * unit_cost / d_bits   (loss-weighted, lower is cheaper)

unit_cost is the M-space mean rel_gap / median rel_U at alpha=0.07
(§5.7): Q 0.0027, K 0.0033, V 0.0147, O 0.0224, gate 0.0145,
up 0.0102, down 0.0374.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "lowp_first_batch" / "rank_sweep_down" / "rank_sweep_summary.csv"
OUT = DATA.parent / "rank_reduction_cost.csv"
UNIT = {"Q": 0.0027, "K": 0.0033, "V": 0.0147, "O": 0.0224,
        "gate": 0.0145, "up": 0.0102, "down": 0.0374}
SHARE = {"Q": 147456 / 1769472, "K": 147456 / 1769472,
         "V": 147456 / 1769472, "O": 147456 / 1769472,
         "gate": 393216 / 1769472, "up": 393216 / 1769472,
         "down": 393216 / 1769472}
TYPES = ("Q", "K", "V", "O", "gate", "up", "down")
BASELINE = 8


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    table = {(r["matrix"], int(r["rank"])): r for r in rows}
    out = []
    for typ in TYPES:
        base = table[(typ, BASELINE)]
        b8 = float(base["bits"])
        r8 = float(base["rel_U"])
        c8 = float(base["cos_U"])
        for rank in (0, 1, 2, 4):
            key = (typ, rank)
            if key not in table:
                continue
            cur = table[key]
            br = float(cur["bits"])
            rr = float(cur["rel_U"])
            cr = float(cur["cos_U"])
            d_bits = b8 - br
            d_rel = rr - r8
            d_cos = c8 - cr
            d_total = d_bits * SHARE[typ]
            d_loss = d_rel * UNIT[typ]
            out.append({
                "matrix": typ, "rank": rank, "bits": br,
                "d_bits": d_bits, "rel_U": rr, "d_rel_U": d_rel,
                "cos_U": cr, "d_cos_U": d_cos,
                "d_rel_per_bit": d_rel / d_bits if d_bits else float("nan"),
                "d_bits_per_rel": d_bits / d_rel if d_rel else float("nan"),
                "d_loss_per_bit": d_loss / d_bits if d_bits else float("nan"),
                "d_bits_per_loss": d_bits / d_loss if d_loss else float("nan"),
                "share": SHARE[typ], "d_total_bits": d_total,
                "d_loss_proxy": d_loss,
                "d_rel_per_total_bit": d_rel / d_total if d_total else float("nan"),
                "d_loss_per_total_bit": d_loss / d_total if d_total else float("nan"),
            })
    with OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print("wrote", OUT)
    print(f"{'type':5s} {'rank':>4s} {'save_bit':>8s} {'d_rel':>7s} {'d_cos':>7s} "
          f"{'rel/bit':>8s} {'loss/bit':>9s} {'tbit':>7s} {'rel/tbit':>9s} {'loss/tbit':>10s}")
    for row in out:
        if row["rank"] in (2, 4):
            print(f"{row['matrix']:5s} {row['rank']:4d} {row['d_bits']:8.3f} "
                  f"{row['d_rel_U']:7.3f} {row['d_cos_U']:7.3f} "
                  f"{row['d_rel_per_bit']:8.3f} {row['d_loss_per_bit']:9.5f} "
                  f"{row['d_total_bits']:7.4f} {row['d_rel_per_total_bit']:9.3f} "
                  f"{row['d_loss_per_total_bit']:10.5f}")


if __name__ == "__main__":
    main()
