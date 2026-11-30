# 结题素材清单（面向写作 / 绘图）

> 对应四项素材需求。每项给出：已有内容、文件位置、口径、缺口。
> 路径以本地仓库为准：`muon_research` 与 `benchmark-experiments`（本地目录 `lowp-optimizer-bench`）。

---

## 0. 总览

| 需求 | 状态 | 说明 |
|---|---|---|
| 1. C/C3 训练曲线（FP32/INT4/C/C3，两 seed，原始 CSV） | **部分** | FP32 s0、VQ/INT4 两 seed、C/C3 两 seed 可提供；**FP32 s1 的原始曲线缺失** |
| 2. 矩阵级预算分配（rank、位宽、bit 构成） | **完整** | 公式与逐矩阵数值本文件第 2 节 |
| 3. 短程筛选 vs 长程验证 | **完整** | 第 3 节，含时间成本与排序一致性 |
| 4. 全景结构数据（角色 × 类型 × 指标） | **部分** | Head 集中度、有效秩、角色余弦、Head 曲率/耦合已有；**G/M/D/W 角色的曲率与 MLP 曲率未采集** |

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
| FP32（reference_muon） | 0 | `reports/muon_4x_s0_results/muon-runs/reference_muon_4x_s0/` | 4.6844 |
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

**FP32 seed 1 的 4096 步原始曲线在本地缺失。** 记录值为 4.6808，来源是早期的
`mini_fp32_reference_muon_4x_s1` 运行；该 run 的报告目录没有保留，本地
`reports/` 下只有 seed 0 的版本。若必须给出 FP32 两 seed 曲线，需要重新跑一次
（4096 步，单卡约 51 分钟），或在旧的 Kaggle kernel 输出里找回该 run。

### 1.5 最终数值（两 seed）

| run | bits | s0 | s1 | 均值 |
|---|---:|---:|---:|---:|
| FP32 | 32 | 4.6844 | 4.6808（记录值） | 4.6826 |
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

### 4.1 已有（按角色 / 类型 / 指标）

| 指标 | 角色 | 类型 | 位置 |
|---|---|---|---|
| Head 能量集中度（share、max_share） | G / M / D / U / W_before | Q/K/V/O/gate/up/down | `results/structural_emergence_analysis/{01_seed0,02_seed1}/row_column/`、`attention/` |
| 有效秩 / stable rank / 谱带 | G / M / D / U / W | 同上 | `.../spectra/`、`overview/` |
| 角色间余弦（D vs U 等） | G/M/D/U/W 两两 | 按类型与层 | `.../role_dynamics/` |
| 事件与时间线（head 份额、层间相关） | M / D / U | 按类型 | `.../events/`、`03_cross_seed/` |
| Head 曲率 `q_h`、`κ_h`、跨 Head 耦合 `ρ_hk` | U（ΔW 方向） | Q/K/V/O 的 Head | `results/stage5/B/` |
| 角色动力学、Taylor vs 实际 loss | D / U / M | 按类型 | `results/stage5/C/` |
| 跨 seed 综合 | 全部 | 全部 | `results/stage5/D/`、`03_cross_seed/` |
| 报告 PDF | — | — | `results/structural_emergence_analysis/05_reports/*.pdf` |

### 4.2 未采集

- **曲率**：只有 U/ΔW 方向、且只覆盖 Q/K/V/O 的 Head；G、M、D、W 四个角色的曲率没有采集，
  MLP 的曲率也没有采集。
- **角色间耦合矩阵**：现有耦合是 Head 间（Module B）与 QK-VO 交互（C-2/D-2），
  G/M/D/U/W 之间的完整耦合矩阵没有。
- **按类型的有效秩时间序列**：结构分析里有效秩按角色与类型统计，逐 update 的完整表仍需
  从 `spectra/` 的原始数据整理。

### 4.3 数据规模

- 结构分析覆盖 seed0/1，update 1–8192（非均匀采样，1–128 与 132–8192 两段精确绘制，无插值）；
- Stage 5 的 Hessian 覆盖 seed0/1、节点 32/128/512/768/784/1024/1312/1536，
  seed0 层 0/2/3、seed1 层 0/3/4，代表 Head（`‖ΔW_h‖` 最大的 Head）做 Lanczos。

---

## 5. 交付方式

- 曲线与指标：从第 1 节的路径直接取 `metrics.jsonl`，或按命令从 Kaggle 下载；
- 预算表：本文件第 2 节的数值可由第 2.1 节公式对任意配方重算；
- 结构数据：第 4 节给出目录；PDF 报告可直接引用；
- 所有训练 run 的摘要（`summary.json`）含 bits、final NLL、耗时、seed、recipe fingerprint。
