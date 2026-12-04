# 结题答辩图表与数据包

五分钟结题答辩用。复用了已有实验记录，没有重新训练，也没有重制中期报告与 1122 PPT 的原始图片。

```
defense_package/
├── data/                 # 原始 CSV
├── figures/              # 新绘制的 10 张图（PNG）+ 生成脚本
│   ├── fig1..fig5.png
│   ├── fig_m_rank_evolution.png
│   ├── fig_m_loss_response.png
│   ├── fig_m2_range.png
│   ├── fig_topk_energy_heatmap.png
│   ├── fig_rank_reduction_cost.png
│   ├── original/         # 复制的原始 PNG（保留原文件名）
│   └── ../scripts/make_figures.py
├── README.md
```

所有新图：白色背景、16:9（归一化到 2560×1440）、字号 ≥9.5 pt。重新生成：

```bash
cd defense_package && python scripts/make_figures.py
```

最后五张机制图由仓库根目录的脚本生成（top-k 热图需要先生成数据）：

```bash
python analysis/lowp_first_batch/plot_m_rank.py
python analysis/lowp_first_batch/plot_m_loss.py
python analysis/lowp_first_batch/plot_m2_range.py
python analysis/lowp_first_batch/topk_energy.py      # 生成 data/topk_energy_by_type.csv
python analysis/lowp_first_batch/plot_topk_heatmap.py
python analysis/lowp_first_batch/rank_sweep_down.py  # 生成 rank_sweep_*.csv
python analysis/lowp_first_batch/analyze_rank_sweep.py
python analysis/lowp_first_batch/plot_rank_cost.py
```

---

## 一、新绘制的图

| 文件 | 内容 | 数据来源 | 统计范围 |
|---|---|---|---|
| `figures/fig1_structural_panorama.png` | Stable rank（5 角色 × 7 类型）、Head 最大能量份额（5 × 4）、Top/Middle/Tail 谱带能量份额（5 × 7 × 3） | `data/stable_rank_by_update.csv`、`data/head_max_share.csv`、`data/spectral_band_shares.csv` | Stable rank：18 个检查点（update 1–8192）× 6 层 × 2 seed 的中位数；Head 份额：update 1024/4096/8192 × 6 层 × 2 seed（取自 `head_max_share.csv`）；谱带：同 Head 份额，秩三等分 |
| `figures/fig2_stable_rank_evolution.png` | M_t 的 Q/K/V/O/W1/W2/DWN stable rank 随 update 变化，solid=seed0，dashed=seed1 | `data/stable_rank_by_update.csv` | 18 个检查点 × 6 层，每点为层中位数 |
| `figures/fig3_rank_ablation.png` | QKV 组合、O、MLP 的 rank 消融（bit/scalar vs rel_U），星标为最终配置 Q/K=2、V=8、O=8、MLP=2 | `data/rank_ablation.csv` | 离线单步：码本在 seed0 残差上拟合、seed1 评估；update 1024/4096/8192 × 6 层 = 18 个实例的中位数；全部 6-bit |
| `figures/fig4_training_curves.png` | FP32、VQ-3.49、INT4、C、C3 的 4096 步验证 NLL，seed0/seed1 分面；纵轴 4.6–5.6（早期 update 高于范围）；每面内附最终 NLL | `data/curves_all.csv` | 5 方法 × 2 seed × 33 个验证点（每 128 步） |
| `figures/fig5_512_vs_4096.png` | 左：512 步全候选；右：4096 步（圆=2 seed，方=1 seed）；虚线为 FP32 参考 | `data/length_512_4096.csv` | 512 步：8 个候选；4096 步：VQ-3.49/C/C3 两个 seed，EF/4D 仅 seed0，C2/C2′/C1 未跑 4096 |
| `figures/fig_m_rank_evolution.png` | M_t 的 Q/K/V/O/gate/up/down stable rank 随 update 变化；每个类型一条线，2 seed 均值 | `data/stable_rank_by_update.csv` | 18 个检查点 × 6 层；每点先取层中位数，再取 2 seed 均值 |
| `figures/fig_m_loss_response.png` | M 空间逐类型 loss 响应：α=0.07，柱为 24 个实例的均值，点为各实例 | `data/m_loss.csv` | 2 seed × 节点 784/1312 × 层 0/3 × 3 noise = 24 实例/类型 |
| `figures/fig_m2_range.png` | 左：A/B/C/D/E 五变体的 K=5 更新余弦；右：Top-k 与随机子空间的残差/矩阵 p98 尺度比 | `data/m2_range_summary.csv`、`data/m2_range.csv` | 2 seed × update 1024/4096/8192 × 6 层 × 7 类 = 252 个矩阵实例 |
| `figures/fig_topk_energy_heatmap.png` | Q/K/V/O + gate/up/down 的 top-2/4/8 奇异值能量占比热图 | `data/topk_energy_by_type.csv` | 2 seed × update 1024/4096/8192 × 6 层；每类 n=36 的中位数 |
| `figures/fig_rank_reduction_cost.png` | 从 rank 8 降到 4/2 的轨迹：左 raw Δrel_U，右 loss 加权；x 为按参数占比换算的总状态 bit | `data/rank_reduction_cost.csv` | 2 seed × 3 update × 6 层；每类 n=36 的中位数 |

### 指标定义

- **Stable rank**：`‖X‖_F² / σ_max²`，X 为某角色、某类型的矩阵。
- **Head 最大能量份额**：矩阵内 6 个 Head 块中最大能量占比。Q/K/V 按行分块，O 按列分块；MLP 无 Head 结构。
- **谱带能量份额**：按秩三等分（前 1/3、中间 1/3、后 1/3）的奇异值能量占比。
- **rel_U**：`‖U_q − U_ref‖ / ‖U_ref‖`，`U = NS(G + μM_t)`；量化状态与 FP32 状态在同一步的 NS 输出差。
- **单位 U 误差成本**：`mean rel_gap / median rel_U`，M 空间、α=0.07。
- **bit/scalar**：持久化状态的平均位宽，含低秩因子、尺度、索引与码本。
- **validation NLL**：65536 token 的验证集 loss。

### 角色与类型

- 角色：`G` 梯度、`M_t` 动量候选、`D = G + μM_t`、`U = NS(D)`、`W_before` 更新前参数。
- 类型：`Q/K/V` 为 fused `c_attn` 的三个行块（384 行），`O` 为 `attn.c_proj`（384×384），`W1/W2/DWN` 为 `mlp.w1`、`mlp.w2`、`mlp.c_proj`。

---

## 二、原始数据

| 文件 | 列 | 范围 |
|---|---|---|
| `data/curves_all.csv` | `method,seed,update,validation_nll` | 5 方法 × 2 seed × 33 点（330 行） |
| `data/stable_rank_by_update.csv` | `seed,update,layer,role,type,stable_rank` | 2 seed × 18 检查点 × 6 层 × 5 角色 × 7 类型 |
| `data/head_max_share.csv` | `seed,update,layer,role,type,head_max_share` | 2 seed × 18 检查点 × 6 层 × 5 角色 × 4 类型 |
| `data/spectral_band_shares.csv` | `seed,role,type,top,middle,tail` | 2 seed × update 1024/4096/8192 × 6 层的中位数 |
| `data/role_pair_cosine.csv` | `role_a,role_b,type,median_cosine` | 10 个角色对 × 7 类型，2 seed × 3 检查点 × 6 层的中位数 |
| `data/rank_ablation.csv` | `family,config,qk_rank,v_or_self_rank,index_bits,bits_per_scalar,rel_u,eval_scope` | 离线单步消融 |
| `data/m_loss.csv` | `seed,node,layer,group,alpha,noise,rel_gap,rel_M,rel_U,cos_U,L_base,L_ref,L_q` | 2 seed × 2 节点 × 2 层 × 8 组 × 2 α × 3 noise（384 行） |
| `data/m2_range.csv` | `seed,update,layer,matrix,rank,variant,rel_M,rel_U,cos_U,scale_ratio,zero_rate` | 2 seed × 3 update × 6 层 × 7 类 × 5 变体（1260 行） |
| `data/m2_range_summary.csv` | `matrix,variant,n,rel_M,rel_U,cos_U,scale_ratio,zero_rate` | 按类型/变体的中位数（35 行） |
| `data/topk_energy_by_type.csv` | `type,top1,top2,top4,top8,top16,n` | 7 类 × 2 seed × 3 update × 6 层；中位数，n=36 |
| `data/rank_sweep_raw.csv` | `seed,update,layer,matrix,rank,bits,rel_M,rel_U,cos_U` | 7 类 × 7 档 rank × 36 个快照（1764 行） |
| `data/rank_sweep_summary.csv` | `matrix,rank,n,bits,rel_M,rel_U,cos_U` | 按类型/rank 的中位数（49 行） |
| `data/rank_reduction_cost.csv` | `matrix,rank,...,d_rel_U,...,d_total_bits,d_loss_proxy,d_rel_per_total_bit,d_loss_per_total_bit` | 从 rank 8 往下的代价表（28 行） |
| `data/length_512_4096.csv` | `method,bits_per_scalar,nll_512,nll_4096_s0,nll_4096_s1,nll_4096_mean,n_4096_seeds,time_4096_min` | 图 5 的底层数据 |

---

## 三、复制的原始图片

保留原文件名与分辨率，按 seed 分目录。

| 内容 | 路径 |
|---|---|
| Gate/Up 列级能量相关 | `figures/original/seed{0,1}/row_column/gate_up_column_correlation.png` |
| Head 最大份额 | `figures/original/seed{0,1}/attention/concentration_max_share.png` |
| Head 有效数量 | `figures/original/seed{0,1}/attention/concentration_effective_heads.png` |
| 逐角色 Head 热图 | `figures/original/seed{0,1}/attention/head_{Q,K,V,O}_{Role}_{absolute,relative}.png` |
| 角色余弦汇总 | `figures/original/seed{0,1}/role_dynamics/relations_aggregate_cosine.png` |
| FP32 训练曲线 | `figures/original/seed{0,1}/overview/training_curves.png` |

---

## 四、数据一致性说明

1. **双 seed**：图 4、图 5 右panel 的 VQ-3.49、C、C3 与 FP32 参考为两个 seed；INT4 也是两个 seed。
2. **单 seed**：1-bit EF（4096：4.7909）与 4D VQ（4096：4.8108）只有 seed 0；图 5 用方形标记并标注“1 seed”。
3. **未跑 4096**：C2（2.8984 bit，512 5.6958）、C2′（3.1484 bit，512 5.6869）、C1（3.5168 bit，512 5.6789）只有 512 结果，图 5 左panel 显示，右panel 不出现。
4. **图 3 的性质**：rank 消融是离线单步 rel_U，不是长程 rank 消融；最终 rank 由该消融的拐点与结构统计共同确定。
5. **图 1 的 Head 份额**与 `data/stable_rank_by_update.csv` 的检查点范围不同（前者仅 3 个检查点），图中标题已注明。
6. **图 4 的纵轴**为 4.6–5.6 的放大视图；update 128 之前的值高于该范围。
7. **两张机制图**：`fig_m_rank_evolution.png` 的 stable rank 描述 M 的谱宽，codec rank 描述残余在码本下的可压缩性，两者不互为替代；`fig_m_loss_response.png` 是 M 空间单步局部响应，用于给每个矩阵一个单位误差成本，训练 NLL 的排序由 512 步筛选确定。
8. **down 的 rank 8 候选**：一阶估计的 loss 改善约 0.002 rel_gap，代价 +0.077 bit；没有进入训练筛选，rank 2 保持。该候选是 rank 预算中唯一一个已量化但未执行的项。
9. **Top-k 分离的机制**：`fig_m2_range.png` 是最终 codec 上的离线诊断（252 个矩阵实例）。C 变体（量化后修正）与直接量化相同，否定"保护 Top-k 本身"；B 变体（共享完整矩阵尺度）的收益下降与残差范围收缩幅度同向，支持"保护残差主体/范围竞争"；D 变体（随机子空间）的尺度比 0.998–1.000，增益约 0。诊断不训练、不写回状态。
10. **top-k 能量的覆盖**：`fig_topk_energy_heatmap.png` 包含 attention 与三个 MLP（gate=w1、up=w2、down=c_proj）。MLP 的 top-2 为 0.23–0.30，是全部类型里最低；MLP 的 rank 2 由 rel_U 前沿决定，不由低秩结构支持。
11. **rank 分配的归一化**：`fig_rank_reduction_cost.png` 与 `rank_reduction_cost.csv` 把省下的比特按参数占比换算成总状态 bit（Q/K/V/O 各 8.3%，gate/up/down 各 22.2%）。按此归一化，从 rank 8 降到 2 时 V/O 的每 total-bit 代价最高，切线落在 down 和 V 之间；down 是切线下方最贵的一个，也是预算增加时第一个恢复的候选（2→4 约 +0.026 total bit）。

## 五、关键数值

| 方法 | bits | 4096 s0 | 4096 s1 | 均值 |
|---|---:|---:|---:|---:|
| FP32 | 32 | 4.6844 | 4.6808 | 4.6826 |
| VQ-3.49 | 3.4886 | 4.7584 | 4.7869 | 4.7727 |
| INT4 | ≈4.25 | 4.7746 | 4.7947 | 4.7847 |
| C | 3.2315 | 4.7756 | 4.7536 | 4.7646 |
| C3 | 2.7313 | 4.8061 | 4.7949 | 4.8005 |
