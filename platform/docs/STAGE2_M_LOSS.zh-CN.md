# M 空间逐类型 loss 响应 Runbook（含 MLP）

> 目的：为 rank 分配提供“loss 响应”证据。方法压缩的是动量 `M`，所以扰动也施加在 `M` 上：
>
> ```
> M_hat = M + E,        ‖E_group‖ = α · ‖M_group‖
> D_hat = G + μ · M_hat
> U_hat = NS(D_hat)
> delta = (W_after − W_before) − lr · (U_hat − U_ref)
> rel_gap = |L(M_hat) − L_ref| / |L_ref − L_base|
> ```
>
> 分组：Q / K / V / O / W1 / W2 / DWN / MLP（三个 MLP 矩阵一起）。
> 这是纯分析：不训练、不写回 checkpoint。

## 1. 冻结事实

| 项目 | 固定值 |
|---|---|
| 代码仓库 | `https://github.com/SiennaDai/muon_research` |
| 代码 commit | **`60c9bbd`** |
| 脚本 | `analysis/lowp_first_batch/stage2_m_loss.py` |
| Checkpoint 数据集 | `siennadai/fp32-muon-ckpt-1536`（根目录 `structural_concentration_ckpt`） |
| 数据 | `siennadai/lowp-benchmark-slimpajama-8x-v1`（目录 `slimpajama_8x`，fingerprint `ba3ac44…`） |
| Seeds / 节点 / 层 | seed0,seed1 / 784,1312 / L0,L3 |
| α | 0.03, 0.07 |
| noise seeds | 3 |
| probe | validation windows 0–7（2048 token） |
| 预期行数 | 2 × 2 × 2 × 8 × 2 × 3 = **384**（smoke 24） |

## 2. Notebook 设置

1. 新建 Kaggle Notebook，Accelerator **GPU T4**（一张），开启 Internet。
2. Add Input：`siennadai/fp32-muon-ckpt-1536`、`siennadai/lowp-benchmark-slimpajama-8x-v1`。
3. 顺序运行 Cell 1–4，预计 **10–20 分钟**。

## 3. Cell 1 — 拉取代码

```python
import os, subprocess

REPOSITORY = "https://github.com/SiennaDai/muon_research.git"
GIT_REF = "60c9bbd"
CHECKOUT = "/kaggle/working/muon_research"

if not os.path.isdir(os.path.join(CHECKOUT, ".git")):
    subprocess.run(["git", "clone", REPOSITORY, CHECKOUT], check=True)
subprocess.run(["git", "-C", CHECKOUT, "fetch", "origin", "main"], check=True)
subprocess.run(["git", "-C", CHECKOUT, "checkout", "--detach", GIT_REF], check=True)
print(subprocess.run(["git", "-C", CHECKOUT, "rev-parse", "HEAD"],
                     capture_output=True, text=True, check=True).stdout)
```

## 4. Cell 2 — 路径预检

```python
import glob
from pathlib import Path

def resolve(name, suffix=""):
    for base in (Path("/kaggle/input/datasets/siennadai"), Path("/kaggle/input/siennadai")):
        p = base / name
        if p.is_dir():
            return p / suffix if suffix else p
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise SystemExit(f"not found: {name}")
    return Path(hits[0]) / suffix if suffix else Path(hits[0])

CKPT = resolve("fp32-muon-ckpt-1536", "structural_concentration_ckpt")
DATA = resolve("lowp-benchmark-slimpajama-8x-v1", "slimpajama_8x")
for p in (CKPT / "seed0" / "node_checkpoints" / "pre_u000784_roles.pt",
          DATA / "manifest.json"):
    assert p.exists(), p
    print("ok:", p)
print("CKPT", CKPT)
print("DATA", DATA)
```

## 5. Cell 3 — 冒烟（24 行）

```python
import subprocess

cmd = [
    "python", "-u", "analysis/lowp_first_batch/stage2_m_loss.py",
    "--ckpt-root", str(CKPT),
    "--data-root", str(DATA),
    "--out", "/kaggle/working/stage2_m_loss_smoke",
    "--smoke",
]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, cwd="/kaggle/working/muon_research", check=True)
```

冒烟检查：`m_loss.csv` 24 行；`rel_gap` 全为有限值；`L_ref` 与 `L_base` 的差非零。

## 6. Cell 4 — 全量（384 行）

```python
import subprocess

cmd = [
    "python", "-u", "analysis/lowp_first_batch/stage2_m_loss.py",
    "--ckpt-root", str(CKPT),
    "--data-root", str(DATA),
    "--out", "/kaggle/working/stage2_m_loss",
]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, cwd="/kaggle/working/muon_research", check=True)
```

## 7. 结果解读（跑完之后）

- 图：`rel_gap` 对矩阵类型（Q/K/V/O/MLP）的柱状图，α=0.07，24 个实例中位数；
- 判据：如果 MLP 的 `rel_gap` 明显低于 VO，则支持“MLP rank 2”；如果接近 VO，
  则需要重新审视 MLP 的 rank 配置；
- 同时给出 α=0.03 的版本，检查单调性。

## 8. 跑完之后

```bash
kaggle kernels output siennadai/<kernel> -p /tmp/kout-mloss \
  --file-pattern '(m_loss\.csv|summary\.json)$'
```
