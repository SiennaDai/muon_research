# 结题补充材料（第二轮需求）

> 对应四项补充需求：统一曲线 CSV、全景结构指标、rank 配置依据、最终 codec 配置。
> 数据文件位于 `platform/docs/data/`，图表位于 `results/structural_emergence_analysis/`。

---

## 1. 五种方法 × 两个 seed 的统一曲线

文件：`platform/docs/data/curves_all.csv`（330 行）

字段：`method,seed,update,validation_nll`；method ∈ {FP32, VQ-3.49, INT4, C, C3}，seed ∈ {0,1}，update ∈ {0,128,…,4096}，每条曲线 33 个点。

| method | bits/scalar | seed 0 final | seed 1 final | 均值 |
|---|---:|---:|---:|---:|
| FP32 | 32.0 | 4.6844 | 4.6808 | 4.6826 |
| VQ-3.49 | 3.4886 | 4.7584 | 4.7869 | 4.7727 |
| INT4 | 4.25 | 4.7746 | 4.7947 | 4.7846 |
| C | 3.2315 | 4.7756 | 4.7536 | 4.7646 |
| C3 | 2.7313 | 4.8061 | 4.7949 | 4.8005 |

数据来源：FP32（`muon_update_fidelity_formal_s0_s1_results/.../fp32_muon_snapshot_s{0,1}`）、VQ-3.49 与 INT4（`recursive_muon_structural_4096_s{0,1}_results/...`）、C 与 C3（Kaggle `siennadai/c-c3-4096`、`siennadai/cc3seed1`）。

---

## 2. 全景结构指标

角色定义：`G` 梯度、`M_t` 动量候选、`D = G + μM_t`、`U = NS(D)`、`W_before` 该步更新前的参数；
`W1/W2/DWN` 为 mlp.w1、mlp.w2、mlp.c_proj。

### 2.1 Stable rank（角色 × 类型）

`‖X‖_F² / σ_max²`，18 个节点（update 1–8192）× 6 层 × 2 seed 的中位数。

| 角色 | Q | K | V | O | W1 | W2 | DWN |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 2.0 | 1.9 | 1.4 | 1.4 | 2.4 | 2.4 | 2.3 |
| M_t | 1.7 | 1.8 | 1.8 | 1.9 | 3.2 | 3.2 | 3.6 |
| D | 1.6 | 1.8 | 1.7 | 1.7 | 2.9 | 3.0 | 3.2 |
| U | 24.2 | 21.4 | 163.1 | 172.2 | 235.9 | 236.0 | 233.9 |
| W_before | 94.0 | 90.5 | 80.5 | 59.0 | 146.5 | 146.2 | 123.2 |

### 2.2 逐 update 的 Stable rank（M_t）

文件：`platform/docs/data/stable_rank_by_update.csv`（seed × update × layer × role × type）。

| 类型 | update 1 | 128 | 1024 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|
| Q | 3.6 | 1.4 | 1.4 | 1.8 | 1.8 |
| K | 6.0 | 1.6 | 1.2 | 1.9 | 1.9 |
| V | 2.1 | 1.6 | 2.6 | 1.9 | 1.5 |
| O | 2.1 | 1.5 | 2.0 | 2.1 | 1.7 |
| W1 | 2.1 | 1.7 | 3.9 | 4.2 | 4.7 |
| W2 | 2.1 | 1.8 | 3.9 | 5.2 | 5.3 |
| DWN | 2.1 | 2.2 | 5.8 | 6.8 | 5.1 |

### 2.3 谱带能量份额（rank 三等分）

把每个矩阵的奇异值按秩三等分（前 1/3、中间 1/3、后 1/3），给出各带的能量份额。2 seed × update 1024/4096/8192 × 6 层的中位数。完整表：`platform/docs/data/spectral_band_shares.csv`。

| 角色 | 类型 | Top | Middle | Tail |
|---|---|---:|---:|---:|
| M_t | Q | 0.999 | 0.001 | 0.000 |
| M_t | K | 0.999 | 0.001 | 0.000 |
| M_t | V | 0.996 | 0.004 | 0.000 |
| M_t | O | 0.995 | 0.005 | 0.000 |
| M_t | W1 | 0.893 | 0.085 | 0.022 |
| M_t | W2 | 0.894 | 0.084 | 0.022 |
| M_t | DWN | 0.905 | 0.076 | 0.019 |
| D | Q | 0.999 | 0.001 | 0.000 |
| D | K | 0.999 | 0.001 | 0.000 |
| D | V | 0.996 | 0.004 | 0.000 |
| D | O | 0.996 | 0.004 | 0.000 |
| D | W1 | 0.902 | 0.077 | 0.020 |
| D | W2 | 0.901 | 0.078 | 0.020 |
| D | DWN | 0.913 | 0.069 | 0.018 |
| U | Q | 0.982 | 0.018 | 0.000 |
| U | K | 0.979 | 0.020 | 0.000 |
| U | V | 0.607 | 0.332 | 0.060 |
| U | O | 0.584 | 0.325 | 0.090 |
| U | W1 | 0.469 | 0.313 | 0.219 |
| U | W2 | 0.469 | 0.313 | 0.218 |
| U | DWN | 0.467 | 0.313 | 0.220 |

### 2.4 角色间余弦

角色矩阵展平后的余弦，2 seed × 3 update × 6 层的中位数。完整表：`platform/docs/data/role_pair_cosine.csv`。

| 角色对 | Q | K | V | O | W1 | W2 | DWN |
|---|---:|---:|---:|---:|---:|---:|---:|
| G–M_t | 0.340 | 0.339 | 0.331 | 0.343 | 0.326 | 0.323 | 0.324 |
| M_t–D | 0.971 | 0.969 | 0.945 | 0.949 | 0.959 | 0.957 | 0.955 |
| D–U | 0.373 | 0.384 | 0.378 | 0.380 | 0.645 | 0.648 | 0.668 |
| D–W_before | -0.074 | -0.072 | -0.004 | -0.011 | -0.025 | -0.024 | -0.032 |
| U–W_before | -0.041 | -0.050 | -0.001 | -0.020 | -0.027 | -0.028 | -0.040 |

### 2.5 图位置

| 图 | 路径 |
|---|---|
| Gate/Up 列级能量相关（seed0） | `results/structural_emergence_analysis/01_seed0/row_column/gate_up_column_correlation.png` |
| Gate/Up 列级能量相关（seed1） | `results/structural_emergence_analysis/02_seed1/row_column/gate_up_column_correlation.png` |
| Head 最大份额（seed0） | `results/structural_emergence_analysis/01_seed0/attention/concentration_max_share.png` |
| Head 有效数量（seed0） | `results/structural_emergence_analysis/01_seed0/attention/concentration_effective_heads.png` |
| 角色余弦汇总（seed0） | `results/structural_emergence_analysis/01_seed0/role_dynamics/relations_aggregate_cosine.png` |
| 逐角色 Head 热图 | `.../01_seed0/attention/head_{Q,K,V,O}_{Role}_{absolute,relative}.png` |
| FP32 训练曲线 | `.../01_seed0/overview/training_curves.png` |

---

## 3. 最终 rank 配置的实验依据

### 3.1 最终配置

| 矩阵 | rank | 码本 | 索引 |
|---|---:|---|---:|
| Q / K | 2 | 64 词 | 6 bit/对 |
| V / O | 8 | 64 词 | 6 bit/对 |
| MLP（w1/w2/down） | 2 | 64 词 | 6 bit/对 |

### 3.2 离线 rank 消融（5/6-bit 固定，rel_U 中位数）

QKV（Q/K 与 V 的 rank 组合，全部 6-bit）：

| 配置 | bit/scalar | QKV rel_U |
|---|---:|---:|
| Q2K2V8 | 3.349 | 0.6352 |
| Q2K2V12 | 3.461 | 0.5858 |
| Q2K2V16 | 3.572 | 0.5476 |
| Q4K4V16 | 3.683 | 0.5395 |

O（6-bit）：

| rank | bit/scalar | rel_U |
|---|---:|---:|
| 8 | 3.683 | 0.6934 |
| 12 | 4.017 | 0.6418 |
| 16 | 4.351 | 0.5976 |
| 20 | 4.684 | 0.5524 |

MLP（w1，6-bit）：

| rank | bit/scalar | rel_U |
|---|---:|---:|
| 2 | 3.13 | 0.3104 |
| 4 | 3.245 | 0.2965 |
| 8 | 3.474 | 0.2786 |

### 3.3 结构证据

| 类型 | top-2 能量 | top-8 能量 | M_t stable rank（18 节点） | M_t Head 最大份额（1024/4096/8192） | Tail 误差放大 A |
|---|---:|---:|---:|---:|---:|
| Q | 0.718 | 0.903 | 1.7 | 0.602 | 4.36 |
| K | 0.717 | 0.922 | 1.8 | 0.689 | 3.33 |
| V | 0.625 | 0.782 | 1.8 | 0.358 | 4.22 |
| O | 0.583 | 0.756 | 1.9 | 0.271 | 4.66 |

### 3.4 决策链

- **Q/K = rank 2**：top-2 能量 0.72，M_t stable rank ≈ 1.8，Head 最大份额 0.60–0.69；rank 4 只把 QKV rel_U 从 0.5476 降到 0.5395，代价 +0.111 bit。rank 2 是 Q/K 的收益拐点。
- **V/O = rank 8**：top-2 能量 0.62/0.58，谱更平；rank 8→16 把 V 侧 rel_U 从 0.635 降到 0.548。VO 的单位误差 loss 成本是 QK 的 1.7 倍，Tail 放大 4.2–4.7，rank 8 保住 Top/Middle。
- **MLP = rank 2**：stable rank 4–6，但 loss 敏感度最低；rank 2→8 只把 rel_U 从 0.310 降到 0.279，代价 +0.34 bit。MLP 占参数 67%，rank 2 是比特效率最高的选择。

### 3.5 rank 预算的决策说明

最终 rank（Q/K=2、V=8、O=8、MLP=2）由三个依据分工确定：

1. **预算约束决定总量。** 先定总比特档位：质量优先 3.23 bit（C）、存储优先 2.73 bit（C3）。
   总比特给出全部矩阵 rank 之和的上限。
2. **离线 rel_U 前沿决定矩阵之间的分配。** 在同档比特下对每个矩阵做 rank 扫描，
   按“每 bit 换来的 rel_U 下降”排序，取拐点：

| 矩阵 | rank 变化 | Δbit | Δrel_U | 每 bit 收益 |
|---|---|---:|---:|---:|
| Q/K | 2 → 4 | +0.111 | −0.0081 | 0.073 |
| V | 8 → 12 | +0.112 | −0.0494 | 0.441 |
| V | 12 → 16 | +0.111 | −0.0382 | 0.344 |
| O | 8 → 12 | +0.334 | −0.0516 | 0.154 |
| O | 12 → 16 | +0.334 | −0.0442 | 0.132 |
| MLP | 2 → 8 | +0.344 | −0.0318 | 0.092 |

3. **结构统计解释拐点位置。** Q/K 的 top-2 能量 0.72、M_t stable rank ≈1.8、Head 最大份额
   0.60–0.69，低秩截断的损失小；V/O 谱更平（top-2 0.62/0.58）、Tail 放大 4.2–4.7、
   VO 单位误差的 loss 成本为 QK 的 1.7 倍，高 rank 的收益大；MLP stable rank 4–6，
   但 loss 敏感度最低，rank 的收益最小。

**决策顺序**：预算档位 → 结构先验（哪些矩阵可以截断）→ rel_U 拐点（确定具体 rank）→
全模型比特核对（3.2315 / 2.7313）。

### 3.6 依据的边界

rank 选择由离线 rel_U 的前沿搜索给出（按比特预算取拐点），辅以结构证据；4096 步没有做过“只改 rank、固定其他”的单独消融。等比特方案 C1（Q/K rank 4、3.5168 bit）在 512 步为 5.6789，被 C 取代。

---

## 4. 最终 codec 的准确配置

### 4.1 μ-law

最终 C / C3 **不包含 μ-law**。编码器只做：p98 分块尺度、归一化截断、码本最近邻。`git log -S "mulaw" -- src/optim/muon_recursive.py` 无记录；μ-law 仅存在于分析模块 `src/optim/muon_conditioned_int3_companding.py`。

### 4.2 编码顺序

```text
输入 M（2D）
1. 随机 SVD（oversample 4，power iteration q=2）取前 r 个三元组 U_r, Σ_r, V_rᵀ
2. low ← U_r Σ_r V_rᵀ
3. R ← M − low
4. s ← p98(|R|)，每 2048 个值一个（kthvalue 顺序统计量，FP32）
5. pairs ← R.reshape(-1, 2)（按行展平，相邻两元素）
6. x ← clamp(pairs / s, −1, 1)
7. idx ← argmin_c ‖x − c‖，c ∈ 64 词共享码本
8. 持久化：U_r / Σ_r / V_rᵀ（BF16）、s（FP32）、packed idx（6 bit/对）
```

### 4.3 位布局

| 组件 | 精度 | 大小 |
|---|---|---|
| 低秩因子 U_r, Σ_r, V_rᵀ | BF16 | 16 bit × r(m+n+1) |
| 分块尺度 s | FP32 | 32 bit × ⌈mn/2048⌉ |
| 索引 | 6 bit/对（C）或 5 bit/对（C3） | 3 或 2.5 bit/scalar |
| 码本 | FP32 | 64×2（C）或 32×2（C3），整模型 0.0004 bit/scalar |

打包：6-bit 时 4 个索引 → 3 字节（LSB first）；5-bit 时 8 个索引 → 5 字节。

### 4.4 码本校准

- 样本：FP32 参考轨迹上的低秩残差向量（按 rank 分组），每张量限 30,000 样本；
- 拟合：k-means++ 初始化 + Lloyd，24 次迭代，随机种子 2026；零码字强制保留；
- 跨 seed：seed0 的训练使用在 seed1 上拟合的码本（`s1_*`），seed1 反之（`s0_*`）；
- 码本冻结后用于该 run 的全部矩阵；C 与 C3 各一套（64 词 / 32 词）。

### 4.5 解码

```text
M̂ = U_r Σ_r V_rᵀ + codebook[idx] × s
```

### 4.6 算法流程（对应报告第 9 页）

```text
每步：
  1. M_t = μ·M̂_prev + G_t                 （M̂_prev 为上一步解码值）
  2. D   = G_t + μ·M_t
  3. U   = NS(D)                          （5 步）
  4. W  ← W·(1 − lr·wd) − lr·U
  5. M̂_t = decode(encode(M_t))            （第 4.2 / 4.5 节）
  6. 持久化 encode(M_t) 的字节串；解码值只用于下一步的 1
```

---

## 5. 附件清单

| 文件 | 内容 |
|---|---|
| `platform/docs/data/curves_all.csv` | 330 行，五种方法 × 两 seed × 33 个验证点 |
| `platform/docs/data/stable_rank_by_update.csv` | seed × update(18) × layer × role × type |
| `platform/docs/data/spectral_band_shares.csv` | 角色 × 类型的 Top/Middle/Tail 能量份额 |
| `platform/docs/data/role_pair_cosine.csv` | 角色对 × 类型的余弦中位数 |
| `analysis/structural_emergence/se_role_type_metrics.py` | 生成 stable rank / head share 的脚本 |
