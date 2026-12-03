#!/usr/bin/env python3
"""M-space single-step loss response per matrix type (including MLP).

The 3-bit codec perturbs the momentum M, so the matching loss-sensitivity
experiment perturbs M (not D) with an absolute-matched error:

    M_hat = M + E,  ||E_group|| = alpha * ||M_group||
    D_hat = G + mu * M_hat,  U_hat = NS(D_hat)
    delta = (W_after - W_before) - lr * (U_hat - U_ref)
    rel_gap = |L(M_hat) - L_ref| / |L_ref - L_base|

Groups: Q, K, V, O, W1, W2, DWN, MLP (the three MLP matrices together).

The Stage 4 node checkpoints store roles for QKV/O only; the MLP roles are
reconstructed by replaying the node's exact update micro-batches from the
pre-update model and the persisted Muon momentum (the same replay used by
Stage 5 Module B, validated there against the stored QKV/O roles).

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
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "structural_emergence"))

import stage2_loss as S  # noqa: E402  (same directory; also sets platform/src)
from se_stage5_hessian import HessianEngine, reconstruct_update  # noqa: E402
from config.recipe import load_recipe  # noqa: E402
from data.frozen_tokens import FrozenWindows, load_manifest  # noqa: E402
from train_platform import build_model, learning_rate  # noqa: E402

PARAMS = {
    "QKV": "transformer.h.{layer}.attn.c_attn.weight",
    "O": "transformer.h.{layer}.attn.c_proj.weight",
    "W1": "transformer.h.{layer}.mlp.w1.weight",
    "W2": "transformer.h.{layer}.mlp.w2.weight",
    "DWN": "transformer.h.{layer}.mlp.c_proj.weight",
}
Q_ROWS, K_ROWS, V_ROWS = slice(0, 384), slice(384, 768), slice(768, 1152)
GROUPS = ("Q", "K", "V", "O", "W1", "W2", "DWN", "MLP")


def set_train_backend() -> None:
    """Replay G with the same attention backend used for training."""
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)


def replay_roles(engine, checkpoint, cfg, sidecar, train, device, node):
    """Reconstruct G, M_t, U and dW for every Muon matrix at this node."""
    def batch(ids, split):
        pairs = [train.window(i) for i in ids]
        return (torch.stack([p[0] for p in pairs]).to(device),
                torch.stack([p[1] for p in pairs]).to(device))

    dw, g_opt, _, _ = reconstruct_update(
        engine, checkpoint, cfg, sidecar["micro_batch_window_ids"], batch, node)
    mu = float(cfg["optimizer"].get("muon_momentum", 0.95))
    nesterov = bool(cfg["optimizer"].get("muon_nesterov", True))
    momentum = checkpoint.get("muon_momentum", {})
    state = {}
    with torch.no_grad():
        for name in engine.muon_names:
            g = g_opt[name]
            prev = momentum.get(name)
            prev = prev.to(g.device) if prev is not None else torch.zeros_like(g)
            m_t = mu * prev.to(g.dtype) + g
            direction = g + mu * m_t if nesterov else m_t
            state[name] = {"G": g.float(), "M": m_t.float(),
                           "U": S.ns(direction), "dW": dw[name].float()}
    return state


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
    replay_checks = []
    for seed in seeds:
        cfg = load_recipe(ROOT / f"platform/recipes/structural_emergence_30m_fp32_muon_s{seed[-1]}.json")
        manifest = load_manifest(Path(args.data_root) / "manifest.json")
        train = FrozenWindows(manifest, "train", 256)
        val = FrozenWindows(manifest, "validation", 256)
        model = build_model(cfg, device)
        engine = HessianEngine(model, device)
        engine.muon_names = tuple(name for name, p in model.named_parameters()
                                  if p.ndim == 2 and name.startswith("transformer.h."))
        assert len(engine.muon_names) == 30, len(engine.muon_names)
        lr_peak = float(cfg["optimizer"]["lr"])
        mu = float(cfg["optimizer"]["muon_momentum"])
        total = int(cfg["derived"]["schedule_total_updates"])
        warmup = int(cfg["schedule"]["warmup_updates"])
        ratio = float(cfg["schedule"]["final_lr_ratio"])
        schedule = cfg["schedule"]["name"]

        for node in nodes:
            ckpt, get = S.load_node(Path(args.ckpt_root), seed, node)
            model.load_state_dict(ckpt["model"], strict=True)
            sidecar = json.loads(
                (Path(args.ckpt_root) / seed / "node_checkpoints"
                 / f"pre_u{node:06d}.json").read_text())

            # Recompute G/M/U (including MLP) under the training backend.
            model.train()
            set_train_backend()
            state = replay_roles(engine, ckpt, cfg, sidecar, train, device, node)

            # Validate the replayed QKV/O gradient against the stored role.
            for layer in layers:
                for kind in ("QKV", "O"):
                    name = PARAMS[kind].format(layer=layer)
                    try:
                        stored = get(name, "G").to(device)
                    except KeyError:
                        continue
                    err = float((state[name]["G"] - stored).norm() / stored.norm())
                    replay_checks.append({"seed": seed, "node": node,
                                          "parameter": name, "g_rel_error": err})
                    if err > 1e-3:
                        raise SystemExit(
                            f"replay G mismatch {name}: {err:.3e}")

            # Evaluation uses math SDPA for all losses (reference and probe).
            S.set_math()
            model.eval()
            pairs = [val.window(i) for i in range(args.probe_windows)]
            x = torch.stack([p[0] for p in pairs]).to(device)
            y = torch.stack([p[1] for p in pairs]).to(device)
            with torch.no_grad():
                l_base = float(model(x, y)["loss"])
            lr = learning_rate(node, total, lr_peak, warmup, ratio, schedule)

            for layer in layers:
                names = {kind: PARAMS[kind].format(layer=layer) for kind in PARAMS}
                roles = {kind: state[names[kind]] for kind in PARAMS}
                u_ref = {k: roles[k]["U"] for k in PARAMS}
                delta_ref = {k: roles[k]["dW"] for k in PARAMS}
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
                        float(roles[kind]["M"][sl].norm() ** 2
                              if sl is not None else roles[kind]["M"].norm() ** 2)
                        for kind, sl in blocks))
                    for alpha in alphas:
                        for noise in range(args.noise_seeds):
                            gen = torch.Generator(device="cpu")
                            gen.manual_seed(4000 * (noise + 1) + layer + 17 * GROUPS.index(group))
                            per_block = alpha * target / math.sqrt(len(blocks))
                            m_hat = {k: roles[k]["M"].clone() for k in PARAMS}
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
            del ckpt, get, state

    path = out / "m_loss.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if replay_checks:
        with (out / "replay_checks.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["seed", "node", "parameter",
                                                    "g_rel_error"])
            writer.writeheader()
            writer.writerows(replay_checks)
    (out / "summary.json").write_text(json.dumps(
        {"rows": len(rows), "groups": GROUPS, "alphas": list(alphas),
         "noise_seeds": args.noise_seeds, "seeds": list(seeds),
         "nodes": list(nodes), "layers": list(layers),
         "max_replay_g_rel_error": max((c["g_rel_error"] for c in replay_checks),
                                       default=None)}, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
