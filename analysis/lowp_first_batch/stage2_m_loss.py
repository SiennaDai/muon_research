#!/usr/bin/env python3
"""M-space single-step loss response per matrix type (including MLP).

The 3-bit codec perturbs the momentum M, so the matching loss-sensitivity
experiment perturbs M (not D) with an absolute-matched error:

    M_hat = M + E,  ||E_group|| = alpha * ||M_group||
    D_hat = G + mu * M_hat,  U_hat = NS(D_hat)
    delta = (W_after - W_before) - lr * (U_hat - U_ref)
    rel_gap = |L(M_hat) - L_ref| / |L_ref - L_base|

Groups: Q, K, V, O, W1, W2, DWN, MLP (the three MLP matrices together).
Reuses the Stage 2 node loader, model, data and probe windows.

Usage (Kaggle GPU):
    python -u analysis/lowp_first_batch/stage2_m_loss.py \
        --ckpt-root /kaggle/input/datasets/siennadai/fp32-muon-ckpt-1536/structural_concentration_ckpt \
        --data-root /kaggle/input/datasets/siennadai/lowp-benchmark-slimpajama-8x-v1/slimpajama_8x \
        --out /kaggle/working/stage2_m_loss
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

import stage2_loss as S  # noqa: E402  (same directory)
from config.recipe import load_recipe  # noqa: E402
from data.frozen_tokens import FrozenWindows, load_manifest  # noqa: E402
from train_platform import build_model, learning_rate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PARAMS = {
    "QKV": "transformer.h.{layer}.attn.c_attn.weight",
    "O": "transformer.h.{layer}.attn.c_proj.weight",
    "W1": "transformer.h.{layer}.mlp.w1.weight",
    "W2": "transformer.h.{layer}.mlp.w2.weight",
    "DWN": "transformer.h.{layer}.mlp.c_proj.weight",
}
Q_ROWS, K_ROWS, V_ROWS = slice(0, 384), slice(384, 768), slice(768, 1152)
GROUPS = ("Q", "K", "V", "O", "W1", "W2", "DWN", "MLP")


def eval_delta(model, x, y, layer, deltas):
    originals = {}
    for kind, pattern in PARAMS.items():
        p = model.get_parameter(pattern.format(layer=layer))
        originals[p] = p.detach().clone()
        with torch.no_grad():
            p.add_(deltas[kind].to(p.device))
    with torch.no_grad():
        loss = float(model(x, y)["loss"])
    for p, orig in originals.items():
        with torch.no_grad():
            p.copy_(orig)
    return loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="seed0,seed1")
    ap.add_argument("--nodes", default="784,1312")
    ap.add_argument("--layers", default="0,3")
    ap.add_argument("--alphas", default="0.03,0.07")
    ap.add_argument("--noise-seeds", type=int, default=3)
    ap.add_argument("--probe-windows", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds = tuple(s.strip() for s in args.seeds.split(",") if s.strip())
    nodes = tuple(int(x) for x in args.nodes.split(","))
    layers = tuple(int(x) for x in args.layers.split(","))
    alphas = tuple(float(x) for x in args.alphas.split(","))
    if args.smoke:
        seeds, nodes, layers = ("seed0",), (784,), (0,)
        alphas = (0.07,)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["seed", "node", "layer", "group", "alpha", "noise",
              "rel_gap", "rel_M", "rel_U", "cos_U", "L_base", "L_ref", "L_q"]

    device = torch.device("cuda:0")
    S.set_math()
    rows = []
    for seed in seeds:
        cfg = load_recipe(ROOT / f"platform/recipes/structural_emergence_30m_fp32_muon_s{seed[-1]}.json")
        manifest = load_manifest(Path(args.data_root) / "manifest.json")
        val = FrozenWindows(manifest, "validation", 256)
        model = build_model(cfg, device)
        lr_peak = float(cfg["optimizer"]["lr"])
        mu = float(cfg["optimizer"]["muon_momentum"])
        total = int(cfg["derived"]["schedule_total_updates"])
        warmup = int(cfg["schedule"]["warmup_updates"])
        ratio = float(cfg["schedule"]["final_lr_ratio"])
        schedule = cfg["schedule"]["name"]

        for node in nodes:
            ckpt, get = S.load_node(Path(args.ckpt_root), seed, node)
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()
            pairs = [val.window(i) for i in range(args.probe_windows)]
            x = torch.stack([p[0] for p in pairs]).to(device)
            y = torch.stack([p[1] for p in pairs]).to(device)
            with torch.no_grad():
                l_base = float(model(x, y)["loss"])
            lr = learning_rate(node, total, lr_peak, warmup, ratio, schedule)

            for layer in layers:
                roles = {}
                for kind, pattern in PARAMS.items():
                    name = pattern.format(layer=layer)
                    roles[kind] = {r: get(name, r) for r in
                                   ("W_before", "W_after", "G", "M_t_candidate", "U")}
                u_ref = {k: S.ns(roles[k]["G"] + mu * roles[k]["M_t_candidate"])
                         for k in PARAMS}
                delta_ref = {k: roles[k]["W_after"] - roles[k]["W_before"]
                             for k in PARAMS}
                l_ref = eval_delta(model, x, y, layer, delta_ref)
                d_l_ref = l_ref - l_base

                def blocks_for(group):
                    if group == "Q":
                        return [("QKV", Q_ROWS)]
                    if group == "K":
                        return [("QKV", K_ROWS)]
                    if group == "V":
                        return [("QKV", V_ROWS)]
                    if group == "MLP":
                        return [("W1", None), ("W2", None), ("DWN", None)]
                    return [(group, None)]

                for group in GROUPS:
                    blocks = blocks_for(group)
                    target = math.sqrt(sum(
                        float(roles[kind]["M_t_candidate"][sl].norm() ** 2
                              if sl is not None else roles[kind]["M_t_candidate"].norm() ** 2)
                        for kind, sl in blocks))
                    for alpha in alphas:
                        for noise in range(args.noise_seeds):
                            gen = torch.Generator(device="cpu")
                            gen.manual_seed(4000 * (noise + 1) + layer + 17 * GROUPS.index(group))
                            per_block = alpha * target / math.sqrt(len(blocks))
                            m_hat = {k: roles[k]["M_t_candidate"].clone() for k in PARAMS}
                            for kind, sl in blocks:
                                base = m_hat[kind]
                                block = base[sl] if sl is not None else base
                                e = torch.randn(block.shape, generator=gen,
                                                device=block.device, dtype=block.dtype)
                                en = float(e.norm())
                                if en > 0:
                                    delta_e = e * (per_block / en)
                                    if sl is not None:
                                        base[sl] = block + delta_e
                                    else:
                                        m_hat[kind] = block + delta_e
                            u_hat = {k: S.ns(roles[k]["G"] + mu * m_hat[k]) for k in PARAMS}
                            delta_q = {k: delta_ref[k] - lr * (u_hat[k] - u_ref[k])
                                       for k in PARAMS}
                            l_q = eval_delta(model, x, y, layer, delta_q)
                            keys = sorted({kind for kind, _ in blocks})
                            num = sum(float((u_hat[k] - u_ref[k]).norm() ** 2) for k in keys)
                            den = sum(float(u_ref[k].norm() ** 2) for k in keys)
                            num2 = sum(float(u_hat[k].norm() ** 2) for k in keys)
                            cos_num = sum(float((u_hat[k] * u_ref[k]).sum()) for k in keys)
                            rel_u = math.sqrt(num / den) if den else 0.0
                            cos_u = cos_num / (math.sqrt(num2 * den) + 1e-30) if den else 0.0
                            rel_gap = abs(l_q - l_ref) / abs(d_l_ref) if d_l_ref != 0 else float("nan")
                            rows.append({"seed": seed, "node": node, "layer": layer,
                                         "group": group, "alpha": alpha, "noise": noise,
                                         "rel_gap": rel_gap, "rel_M": alpha,
                                         "rel_U": rel_u, "cos_U": cos_u,
                                         "L_base": l_base, "L_ref": l_ref, "L_q": l_q})
                print(f"[m-loss] {seed} node {node} layer {layer} done", flush=True)
            del ckpt, get

    path = out / "m_loss.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(
        {"rows": len(rows), "groups": GROUPS, "alphas": list(alphas),
         "noise_seeds": args.noise_seeds, "seeds": list(seeds),
         "nodes": list(nodes), "layers": list(layers)}, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
