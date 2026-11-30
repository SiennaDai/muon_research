# 结题素材清单（面向写作 / 绘图）

> 对应四项素材需求。每项给出：已有内容、文件位置、口径、缺口。
> 路径以本地仓库为准：`muon_research` 与 `benchmark-experiments`（本地目录 `lowp-optimizer-bench`）。

---

## 0. 总览

| 需求 | 状态 | 说明 |
|---|---|---|
| 1. C/C3 训练曲线（FP32/INT4/C/C3，两 seed，原始 CSV） | **完整** | 四种方法 × 两 seed 的 4096 步曲线齐全 |
| 2. 矩阵级预算分配（rank、位宽、bit 构成） | **完整** | 公式与逐矩阵数值本文件第 2 节 |
| 3. 短程筛选 vs 长程验证 | **完整** | 第 3 节，含时间成本与排序一致性 |
| 4. 全景结构数据（角色 × 类型 × 指标） | **部分** | 有效秩、Head 集中度、Head 曲率/耦合、角色余弦已有；G/M/D/W 曲率与 MLP 曲率仍缺 |

---

## 1. 最终训练曲线

### 1.1 原始文件格式

每个 run 目录含 `metrics.jsonl` 与 `summary.json`。`metrics.jsonl` 每行一个事件：

```json
{"event_type": "eval", "completed_updates": 128, "nll": 6.40..., "ppl": ..., "evaluated_tokens": 65536}
{"event_type": "train", "completed_updates": 1, "lr": 5e-05, "pre_clip_grad_norm": 4.38, "clipped": true, ...}
```

eval 每 128 步一次，共 33 条（update 0 到 4096）。绘图口径：x 轴 `completed_updates`，
y 轴 `nll`，validation 65536 token。

### 1.2 本地已有（可直接取原始 JSONL）

| run | seed | 路径（`benchmark-experiments/` 下） | final NLL |
|---|---:|---|---:|
| FP32（`mini_fp32_reference_muon_fidelity_snapshots_4x_s0`） | 0 | `reports/muon_update_fidelity_formal_s0_s1_results/muon-fidelity-formal/fp32_muon_snapshot_s0/` | 4.6844 |
| FP32（`mini_fp32_reference_muon_fidelity_snapshots_4x_s1`） | 1 | `reports/muon_update_fidelity_formal_s0_s1_results/muon-fidelity-formal/fp32_muon_snapshot_s1/` | 4.6808 |
| 3.49 基线（VQ int3） | 0 | `reports/recursive_muon_structural_4096_s0_results/recursive-muon-runs-clean/recursive_vq_int3_4096_s0/` | 4.7584 |
| 3.49 基线（VQ int3） | 1 | `reports/recursive_muon_structural_4096_s1_results/recursive-muon-s1-runs/recursive_vq_int3_4096_s1/` | 4.7869 |
| INT4 blockwise | 0 | `reports/recursive_muon_structural_4096_s0_results/recursive-muon-runs-clean/recursive_int4_4096_s0/` | 4.7746 |
| INT4 blockwise | 1 | `reports/recursive_muon_structural_4096_s1_results/recursive-muon-s1-runs/recursive_int4_4096_s1/` | 4.7947 |

每个目录都有 33 条 eval 事件。

### 1.3 在 Kaggle、需下载（C 与 C3）

| 内容 | kernel | 下载命令 |
|---|---|---|
| C s0、C3 s0 | `siennadai/c-c3-4096` | `kaggle kernels output siennadai/c-c3-4096 -p /tmp/kout-4096 --file-pattern '(summary\.json|metrics\.jsonl)$'` |
| C s1、C3 s1 | `siennadai/cc3seed1` | `kaggle kernels output siennadai/cc3seed1 -p /tmp/kout-s1 --file-pattern '(summary\.json|metrics\.jsonl)$'` |

下载后目录为 `runs/plan_c3b6_4096_s{0,1}`（C）与 `runs/plan_c3_4096_s{0,1}`（C3）。

### 1.4 缺口

无。FP32、3.49 基线、INT4、C、C3 各有 seed 0 / seed 1 两条 4096 步曲线，均为 33 个 eval 点。
FP32 的两条来自 `muon_update_fidelity_formal_s0_s1_results`（recipe 名带 `fidelity_snapshots`），
训练协议与其余 run 相同。

### 1.5 最终数值（两 seed）

| run | bits | s0 | s1 | 均值 |
|---|---:|---:|---:|---:|
| FP32 | 32 | 4.6844 | 4.6808 | 4.6826 |
| 3.49 基线 | 3.4886 | 4.7584 | 4.7869 | 4.7727 |
| INT4 | ≈4.25 | 4.7746 | 4.7947 | 4.7847 |
| C | 3.2315 | 4.7756 | 4.7536 | 4.7646 |
| C3 | 2.7313 | 4.8061 | 4.7949 | 4.8005 |

---

## 2. 矩阵级预算分配

### 2.1 计算口径

每个矩阵的持久化比特：

```
bits = 16 · r · (m + n + 1)        # 低秩因子 U/S/Vh，BF16
     + 32 · ⌈m·n / 2048⌉           # p98 尺度，每个 2048 值一个
     + 8 · ⌈(m·n/2) · b / 8⌉       # 索引，b = 6（C）或 5（C3）bit/对
```

码本单独计：C 为共享 64 词码本（64×2 个 FP32，4096 bit）；C3 为 32 词（2048 bit）。
没有额外元数据（无 per-matrix header）。

### 2.2 C（6 bit/对）

| 矩阵 | m×n | rank | 因子 bit | 尺度 bit | 索引 bit | 合计 bit | bit/scalar | 因子/尺度/索引占比 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Q | 384×384 | 2 | 24,608 | 2,304 | 442,368 | 469,280 | 3.1825 | 5.2% / 0.5% / 94.3% |
| K | 384×384 | 2 | 24,608 | 2,304 | 442,368 | 469,280 | 3.1825 | 5.2% / 0.5% / 94.3% |
| V | 384×384 | 8 | 98,432 | 2,304 | 442,368 | 543,104 | 3.6832 | 18.1% / 0.4% / 81.5% |
| O | 384×384 | 8 | 98,432 | 2,304 | 442,368 | 543,104 | 3.6832 | 18.1% / 0.4% / 81.5% |
| MLP（每个） | 1024×384 | 2 | 45,088 | 6,144 | 1,179,648 | 1,230,880 | 3.1303 | 3.7% / 0.5% / 95.8% |

全模型（6 层 × [Q,K,V,O] + 3 个 MLP × 6 层）：**4.288 MB，3.2311 bit/scalar**（加码本 0.0004 后 3.2315）。

各矩阵在全模型中的存储：Q 0.352 MB、K 0.352 MB、V 0.407 MB、O 0.407 MB、
MLP 每个 0.923 MB（3 个共 2.770 MB）。

### 2.3 C3（5 bit/对）

| 矩阵 | m×n | rank | 因子 bit | 尺度 bit | 索引 bit | 合计 bit | bit/scalar | 因子/尺度/索引占比 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Q | 384×384 | 2 | 24,608 | 2,304 | 368,640 | 395,552 | 2.6825 | 6.2% / 0.6% / 93.2% |
| K | 384×384 | 2 | 24,608 | 2,304 | 368,640 | 395,552 | 2.6825 | 6.2% / 0.6% / 93.2% |
| V | 384×384 | 8 | 98,432 | 2,304 | 368,640 | 469,376 | 3.1832 | 21.0% / 0.5% / 78.5% |
| O | 384×384 | 8 | 98,432 | 2,304 | 368,640 | 469,376 | 3.1832 | 21.0% / 0.5% / 78.5% |
| MLP（每个） | 1024×384 | 2 | 45,088 | 6,144 | 983,040 | 1,034,272 | 2.6303 | 4.4% / 0.6% / 95.0% |

全模型：**3.625 MB，2.7311 bit/scalar**（加码本后 2.7313）。
各矩阵存储：Q 0.297 MB、K 0.297 MB、V 0.352 MB、O 0.352 MB、MLP 每个 0.776 MB（3 个共 2.327 MB）。

### 2.4 C 与 C3 的对照要点

- 差值只来自索引位宽：每个矩阵少 1 bit/对，索引部分缩小 1/6（442,368 → 368,640 bit）。
- 索引在三个矩阵族中的占比都在 78%–96%，存储主体是索引。
- 低秩因子在 V/O 中占 18%–21%，在 Q/K 中占 5%–6%，在 MLP 中占 4%。
- 尺度在全部矩阵中 <0.6%；码本在整模型中 0.0004 bit/scalar。

---

## 3. 短程筛选与长程验证

### 3.1 对照表

| run | bits | 512 NLL | 4096 NLL（s0 / 均值） | 512 排序 | 4096 排序 |
|---|---:|---:|---:|---:|---:|
| 3.49 基线 | 3.4886 | 5.6809 | 4.7584 / 4.7727 | 1 | 1 |
| C | 3.2315 | 5.6840 | 4.7756 / 4.7646 | 2 | 2 |
| 1-bit EF | 3.2498 | 5.6854 | 4.7909（s0） | 3 | 3 |
| C3 | 2.7313 | 5.6922 | 4.8061 / 4.8005 | 4 | 4 |
| 4D VQ | 2.7435 | 5.6953 | 4.8108（s0） | 5 | 5 |
| C2′ | 3.1484 | 5.6869 | 未跑 | 3（介于 C 与 C3 之间） | — |
| C2 | 2.8984 | 5.6958 | 未跑 | 6 | — |

512 与 4096 的排序一致；差距在 4096 放大 4–10 倍（C：+0.0031 → +0.0172 对基线 s0；
C3：+0.0113 → +0.0477）。

### 3.2 时间成本

| 步数 | 单 run 时长（T4） | 说明 |
|---|---:|---|
| 512 | ≈7 分钟 | 0.74–0.79 s/update + 4 次 eval |
| 4096 | 55–59 分钟 | C 59 分钟、C3 55 分钟（实测） |

512 与 4096 的成本比约 1 : 8。

---

## 4. 全景结构数据

### 4.1 有效秩（stable rank）

`stable rank = ‖X‖_F² / σ_max²`，2 seed × 3 update（1024/4096/8192）× 6 层的中位数。
角色：`G`、`M_t`、`D`、`U`、`W_before`。
18 个节点的完整中位数见补充材料 `VQ_SUPPLEMENT_AGENT_REQUESTS.zh-CN.md` §2.1。

| 角色 | Q | K | V | O | W1 | W2 | DWN |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 2.0 | 1.6 | 1.5 | 1.5 | 3.6 | 3.7 | 3.4 |
| M_t | 1.7 | 1.9 | 1.9 | 1.9 | 4.2 | 4.7 | 5.9 |
| D | 1.7 | 1.8 | 1.8 | 1.8 | 4.0 | 4.5 | 4.9 |
| U | 34.7 | 31.1 | 169.1 | 179.9 | 236.9 | 236.6 | 234.0 |
| W_before | 39.1 | 40.7 | 66.4 | 44.0 | 128.1 | 132.3 | 93.4 |

读法：动量与梯度（G/M/D）在 attention 上的有效秩接近 2，MLP 上为 4–6；
经过 NS 后（U）有效秩升到 31–237；初始化（W_before）在 39–132 之间。

### 4.2 Head 能量集中度

每个矩阵内 6 个 Head 的能量份额最大值（update 1024/4096/8192 的中位数）。Q/K/V 按行分块，O 按列分块；
MLP 没有 Head 结构。

| 角色 | Q | K | V | O |
|---|---:|---:|---:|---:|
| G | 0.559 | 0.623 | 0.376 | 0.260 |
| M_t | 0.602 | 0.689 | 0.358 | 0.271 |
| D | 0.591 | 0.688 | 0.374 | 0.263 |
| U | 0.481 | 0.573 | 0.212 | 0.194 |
| W_before | 0.213 | 0.223 | 0.228 | 0.283 |

读法：K 的集中度最高（0.69），Q 次之（0.60），V/O 在 0.26–0.38；
NS 之后集中度下降（U 比 D 低 0.11–0.19）；初始化接近均匀（0.21–0.28）。

### 4.3 Head 曲率

`κ_h = q_h / ‖ΔW_h‖²`，`q_h = ΔW_hᵀ H ΔW_h`，方向为 `ΔW_h`（即 U 的分量）。
数据来自 Stage 5 Module B（`results/stage5/B/analysis/summary/kappa_summary.csv`），
覆盖 Q/K/V/O 的 Head；节点 32–1536。

| 类型 | κ_h 中位数（probe loss） | n |
|---|---:|---:|
| Q | 0.00000 | 48 |
| K | 0.00000 | 48 |
| V | 0.0041 | 32 |
| O | 0.0293 | 32 |

train loss 下的对应值：Q 1e-5、K 1e-5、V 0.00434、O 0.02769。
跨 seed 的 κ 排名 Spearman 相关：Q 0.057、K 0.229、V 0.229、O 0.143。

### 4.4 Head 间耦合

`ρ_hk = q_hk / sqrt(|q_h q_k|)`，probe loss，节点 32–1536，中位数
（`results/stage5/B/analysis/summary/cross_summary.csv`）：

| 组合 | ρ 中位数 | n |
|---|---:|---:|
| Q-Q | 0.047 | 48 |
| K-K | 0.058 | 48 |
| V-V | 0.364 | 32 |
| O-O | 0.352 | 32 |
| Q-K | 0.037 | 48 |
| Q-V | 0.017 | 32 |
| Q-O | 0.019 | 32 |
| K-V | 0.052 | 32 |
| K-O | 0.046 | 32 |
| V-O | 0.371 | 32 |

读法：V 与 O 的 Head 间强耦合（0.35–0.37），Q/K 内部与跨类型都弱（<0.06）。

### 4.5 其他已有材料

| 指标 | 角色 | 位置 |
|---|---|---|
| 谱带能量份额与角色余弦 | G / M / D / U / W | `results/structural_emergence_analysis/{01_seed0,02_seed1}/` |
| 角色间余弦（D vs U 等） | 全部角色两两 | `.../role_dynamics/` |
| 事件与时间线 | M / D / U | `.../events/`、`03_cross_seed/` |
| 角色动力学与 Taylor 损失 | D / U / M | `results/stage5/C/` |
| 跨 seed 综合 | 全部 | `results/stage5/D/`、`03_cross_seed/` |
| PDF 报告 | — | `results/structural_emergence_analysis/05_reports/*.pdf` |

### 4.6 未采集

- 曲率只覆盖 U/ΔW 方向、Q/K/V/O 的 Head；G、M、D、W 四个角色与 MLP 的曲率没有数据。
- 角色间耦合矩阵：现有的是 Head 间与 QK-VO 交互，G/M/D/U/W 之间的完整耦合没有数据。
- 逐 update 的有效秩时间序列：本节的表是 2 seed × 3 update × 6 层的中位数；
  逐节点表可由脚本 `analysis/structural_emergence/se_role_type_metrics.py` 重新生成。

## 5. 交付方式

- 曲线与指标：从第 1 节的路径直接取 `metrics.jsonl`，或按命令从 Kaggle 下载；
- 预算表：本文件第 2 节的数值可由第 2.1 节公式对任意配方重算；
- 结构数据：第 4 节给出目录；PDF 报告可直接引用；
- 所有训练 run 的摘要（`summary.json`）含 bits、final NLL、耗时、seed、recipe fingerprint。
