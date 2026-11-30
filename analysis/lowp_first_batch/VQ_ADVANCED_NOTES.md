# 低精度 VQ：随机 SVD、Head 能量分配、索引位宽与逐矩阵比特分配

## 设置

- 数据：`structural_emergence` 的 snapshot（seed0/1，update 1024/4096/8192，6 层，每层 5 个 Muon 矩阵：
  `c_attn 1152×384`、`attn.c_proj 384×384`、`mlp.w1 1024×384`、`mlp.w2 1024×384`、`mlp.c_proj 384×1024`）；
- 编码器：`StructuralVQCodec` 的等价离线实现（exact/random SVD + 残差 2D VQ，block 2048，p98 block scale）；
- 码本：`calibration_codebooks.pt`。**`k8_w64` = 64 词 = 6-bit/对；`k8_w32` = 32 词 = 5-bit/对**；
  （`k4_w64` 是“k=4 训练出的 64 词码本”，仍是 6-bit，不是 4-bit，容易混淆。）
- 评测：`U_hat = NS(G + μ·M_hat)` vs snapshot 的 `U_ref`，`rel_M`/`rel_U`/`cos_U` 取 2 seed × 3 update × 6 layer 中位数；
- `bits/scalar` 含低秩因子（BF16）、block scale（FP32）、打包索引，不含码本本身。

基线（全矩阵 rank8 + 64 词/6-bit）：按参数量加权 **3.488 bit/scalar，rel_U 0.4099**。

## 1. 随机 SVD 可以替代 exact SVD

同配置下把 top-k SVD 换成 randomized SVD（oversample p=4，q 次 power iteration）：

| 配置 | exact rel_U | rand q=2 | rand q=1 |
|---|---:|---:|---:|
| QKV fused r8 | 0.6425 | 0.6439 (+0.2%) | 0.6465 (+0.6%) |
| QKV split Q2K2V16 | 0.5476 | 0.5508 (+0.6%) | 0.5580 (+1.9%) |
| O r16 | 0.5976 | 0.6010 (+0.6%) | — |
| W1 r8 | 0.2786 | 0.2802 (+0.6%) | — |

- 残差 VQ 会吸收随机 SVD 的小误差，**q=2 与 exact 实际等价**，q=1 也可接受；
- 成本从 384×384 full SVD 降为 2 次 matmul + QR + 小矩阵 SVD，是纯工程收益。

## 2. Head 能量感知的 rank 分配不起作用

按 Head 能量比例分配整数 rank（Q/K 各总 rank 2，与 global r2 同预算；或总 rank 6），或只给 top-2 Head：

| QKV 配置 | bits | rel_U | cos_U |
|---|---:|---:|---:|
| global Q2K2V16 | 3.572 | **0.5476** | 0.8569 |
| headprop total2 | 3.526 | 0.5771 | 0.8418 |
| headprop total6 | 3.656 | 0.5537 | 0.8548 |
| top2 heads r2 | 3.591 | 0.5667 | 0.8465 |

O（按列 block = Head）同样更差：`O_headprop8` 3.405 bit / rel_U 0.8064，而 global `O8` 3.683 / 0.6934；
`O_headprop16` 3.795 / 0.7680，远差于 global `O16` 4.351 / 0.5976。

**原因**：Head 能量集中确实存在，但矩阵级 SVD 已经把它利用到最优——奇异向量可以跨 Head 共享右基，
等价于给能量大的 Head 分配“分数 rank”；而按 Head 切分后 rank 只能取整数，6 个 Head 分总 rank 2 时
只有 2 个 Head 得到 1，其余为 0，损失远大于收益。这与“top-8 左奇异子空间与 Head 能量相关 0.94–0.98”
不矛盾：相关说明低秩方向落在主导 Head 上，不说明按 Head 切分更省比特。

## 3. 32 词码本（5-bit 索引）的代价

| 矩阵 | 6-bit | 5-bit | Δrel_U |
|---|---:|---:|---:|
| QKV split Q2K2V16 | 0.5476 @3.572 | 0.6781 @3.072 | +0.130 |
| O r16 | 0.5976 @4.351 | 0.7376 @3.851 | +0.140 |
| W1 r8 | 0.2786 @3.474 | 0.3670 @2.974 | +0.088 |
| down r8 | 0.2976 @3.474 | 0.3831 @2.974 | +0.086 |

- 每对索引省 1 bit（每标量省 0.5 bit），代价在 MLP 上最小（+0.086），QKV/O 上较大（+0.13–0.14）；
- 码本本身很小（32×2 / 64×2），不计入 bits 不影响结论。

## 4. 逐矩阵 rank/bit 分配：Pareto 前沿

Q/K 分别选 rank 与位宽、V、O、MLP（三个 MLP 矩阵共用一个 plan）各选 rank 与位宽，按参数量加权
（QKV 442368、O 147456、MLP 3×393216）：

| bits/scalar | 加权 rel_U | QKV | O | MLP |
|---:|---:|---|---|---|
| 2.731 | 0.5394 | Q2K2V8 5/5-bit | O8 5-bit | r2 5-bit |
| 3.134 | 0.4358 | Q2K2V12 5/6-bit | O8 5-bit | r2 6-bit |
| 3.190 | 0.4231 | Q4K4V16 5/6-bit | O8 5-bit | r2 6-bit |
| 3.259 | 0.4076 | Q4K4V16 5/6-bit | O12 6-bit | r2 6-bit |
| 3.315 | 0.4001 | Q4K4V16 5/6-bit | O20 6-bit | r2 6-bit |
| 3.488 | 0.3830 | Q4K4V16 5/6-bit | O12 6-bit | r8 6-bit |
| 3.516 | 0.3794 | Q4K4V16 5/6-bit | O16 6-bit | r8 6-bit |
| 3.627 | 0.3724 | Q4K4V16 6/6-bit | O20 6-bit | r8 6-bit |
| **3.488（基线）** | **0.4099** | fused r8 | O8 | r8 |

- **等比特下 rel_U 从 0.4099 降到 0.3830**（−6.6% 相对）；
- 3.315 bit 点与基线保真度相当，省 0.17 bit；3.19 bit 点省 0.30 bit，rel_U 只差 +0.013；
- 收益主要来自拆分 fused QKV（Q/K 只需 rank 2–4）与 MLP 降到 rank 2–4；
- 前沿在 2.7–3.6 bit 之间连续可调。

## 5. 关节 QK（QK 合并低秩）没有额外收益

| 布局 | bits | rel_U |
|---|---:|---:|
| Q2K2_V16 6-bit | 3.572 | 0.5476 |
| QKjoint2_V16 6-bit | 3.544 | 0.5509 |
| Q4K4_V16 6-bit | 3.683 | 0.5395 |
| QKjoint4_V16 6-bit | 3.627 | 0.5427 |

- 关节 QK 与分开 Q/K 基本在同一条前沿上（关节稍省比特、稍差保真）；没有结构性优势；
- 选择分开 Q/K（3 个 codec），保持每块独立配置的灵活性。

## 6. 端到端验证（真实 codec + 真实优化器）

| 检查 | 结果 |
|---|---|
| BF16 因子 vs FP32 因子 | 单层 rel_U 0.52549 → 0.52557（+8e-5），离线筛选有效 |
| 单层真实 codec bits | 3.2386 /scalar，与公式一致 |
| C1 配方（真实 30M 模型，1 step） | `muon_effective_bits_per_value = 3.5168`（离线预测 3.516） |
| C3 配方（真实 30M 模型，1 step） | `2.7313`（离线预测 2.731） |
| optimizer `state_dict`/`load_state_dict` | bits/value 完全一致，resume 正常 |

## 7. 与 FP32 Muon 特殊结构审计

| FP32 结构发现 | 在本方法中的状态 | 证据 |
|---|---|---|
| Head 能量集中 | 已被矩阵级 SVD 隐式利用；显式 Head 切分更差 | §2 |
| Q/K 低秩、Top-k 能量高 | 已利用（Q/K rank 2–4） | §4 |
| 低秩子空间逐 update 旋转 | 排除固定基；随机 SVD 可用 | §1、KQ_LOWRANK_FEASIBILITY |
| 低秩方向 Head 对齐 | 解释 Head 切分为何失败，不构成新收益 | §2 |
| V/O Tail 放大、VO 对 loss 更敏感 | 已通过 split（V 高 rank）与 O 高比特利用 | §4 |
| Tail 误差 loss 相关性最低 | 本 codec 无法按带分配比特（元素不按带可分），只能通过 rank 间接控制 | — |
| 行/列能量平坦 | 无行/列选择空间，已排除 | VQ_SCREENING_NOTES |
| W 需高精度、只压 M | 已满足 | — |
| 跨 seed Head 身份不同 | 排除静态 Head 先验，支持逐矩阵分配 | — |
| gate/up/down 神经元子空间 | **无共享结构**：gate–up 子空间重叠 0.01–0.10，gate–down 0.004–0.047（随机水平 0.004–0.016） | 本轮实测 |
| down 的右子空间跨 update 较稳 | overlap 0.18–0.39（其余 0.00–0.13），但仍远不足以替代每步 SVD | 本轮实测 |
| 曲率 κ_h | 需 probe 前向，成本高且有泄漏风险；暂不做 | — |
| 误差反馈 | 需存 FP32 全尺寸 error buffer（32 bit/scalar），破坏压缩前提；不适用 | — |

## 8. 候选（待 4096-step NLL 判定）

- **C1（等比特、更保真）**：3.5168 bit，rel_U 0.3794
  `Q r4/K r4 (32词) + V r16 (64词) + O r16 (64词) + MLP r8 (64词)`
- **C3（激进）**：2.7313 bit，rel_U 0.5394
  `Q r2/K r2 (32词) + V r8 (32词) + O r8 (32词) + MLP r2 (32词)`
- 可选 **C2（中间）**：3.19 bit，rel_U 0.4231

判定标准（沿用 Stage 2 口径）：`L_q` vs 已存的 3.49-bit VQ 基线（seed0 NLL 4.7584）与 FP32（4.6844）；
关注 `loss_gap`、final NLL、以及 head 份额漂移是否与 FP32 一致。

## 9. 工程改动（已提交 `931b5e1`）

`lowp-optimizer-bench`（= `benchmark-experiments` 仓库）：

1. `src/optim/muon_recursive.py`
   - `pack_indices` / `unpack_indices` 支持 4/5/6-bit（6-bit 路径逐字节不变，有对照测试）；
   - `StructuralVQCodec` 接受 32×2 与 64×2 码本，按行数自动选 5/6-bit；
   - 新增 `SplitVQState` / `SplitVQCodec`（按行分段、各段独立 rank/码本），并在
     `_serialize_encoded` / `_deserialize_encoded` / `load_state_dict` / `recursive_state_summary` 中接入；
   - `build_recursive_codecs` 支持 `recursive_param_plan`（fnmatch 首个匹配生效，未命中回退全局值）；
   - **随机 SVD 已接入并设为默认**：`svd_mode` ∈ {exact, randomized}，power iters 2、oversample 4、
     每个 codec 固定随机种子（resume 可复现）；`recursive_state_summary` 记录 `svd_mode`；
   - **p98 改为 kthvalue 顺序统计量**（不再排序插值），全参数集 1.5×，保真度差 <0.1%；
2. `src/config/recipe.py`：`OPTIONAL_FIELDS` 增加 `recursive_param_plan`、`recursive_svd_mode`、
   `recursive_svd_power_iters`、`recursive_svd_oversample`，并新增严格校验。
3. `tests/test_recursive_muon_param_plan.py`：9 个测试（4/5-bit 打包、32 词 codec、split 编解码、
   序列化、plan 构建、校验失败路径、随机 SVD 一致性与确定性）。
4. `recipes/recursive_muon_plan_c1_4096_s0.json`、`recipes/recursive_muon_plan_c3_4096_s0.json`
   （已设为 `recursive_svd_mode = "randomized"`；如需关闭改成 `"exact"` 即可）。

测试：7 个文件 → 83 passed。

真实 30M 模型、仅 optimizer step（CPU，6 次取中位数，含 30 个矩阵的 encode/decode）：

| 配方 | exact | randomized | 降幅 |
|---|---:|---:|---:|
| C1 | 2793 ms | 1795 ms | −36% |
| C3 | 2419 ms | 1421 ms | −41% |

bits/value 完全不变（3.5168 / 2.7313）。

> 提交记录：`931b5e1`（9 个文件）。工作区仍会因 DrvFs 权限位显示大量 `M`（内容无变化，
> 仅 100644→100755），后续提交用 `git -c core.filemode=false add <指定文件>`，不要 `git add -A`。

## 产物

- `analysis/lowp_first_batch/vq_advanced.py` → `results/lowp_first_batch/vq_advanced/vq_advanced.csv`
- `analysis/lowp_first_batch/vq_bits.py` → `results/lowp_first_batch/vq_bits/vq_bits.csv`
- `analysis/lowp_first_batch/vq_mix.py` → `results/lowp_first_batch/vq_mix/{vq_mix_groups,vq_mix_frontier}.csv`
- `analysis/lowp_first_batch/vq_qk_joint.py`（joint QK 对照）
- `analysis/lowp_first_batch/vq_residual_mech.py` → `results/lowp_first_batch/vq_residual_mech/vq_residual_mech.csv`

## 10. 残差 VQ 机制筛选（seed1 评估，码本只在 seed0 上拟合）

统一 rank（Q4/K4/V16/O16/MLP8）、6-bit、`rel_U` 中位数（3 updates × 3 layers）：

| 矩阵 | 行配对（现状） | 列配对 | 结构轴配对 + 每单元 scale |
|---|---:|---:|---:|
| QKV | 0.5469 | 0.5581 | **0.5353**（行 + 每行，+0.068 bit） |
| O | 0.6010 | 0.5836 | **0.5768**（列 + 每列，+0.068） |
| W1 (gate) | 0.2712 | 0.2736 | **0.2546**（行 + 每行，+0.068） |
| W2 (up) | 0.2756 | 0.2769 | **0.2582**（行 + 每行，+0.068） |
| DWN | 0.3039 | 0.2986 | **0.2732**（列 + 每列，+0.068） |

- **配对方向确实跟矩阵结构走**：Q/K/V 行结构 → 行配对；O、down 列结构 → 列配对；
  gate/up 虽是列条带，但行配对略优（0.9%）。全部与 structural-emergence 的行/列结构结论一致。
- **“结构轴 + 每单元 scale”是稳定收益**：QKV −2.1%、O −4.0%、gate −6.1%、up −6.3%、down −10.1%，
  代价统一为 +0.068 bit/scalar（每行/列一个 FP32 scale）。
- 模型级（全 6-bit 加权）：3.597 bit / rel_U 0.3758 → 3.667 bit / **0.3565**（−5.1%，+0.07 bit）。

| 机制 | QKV | O | W1 | DWN | 结论 |
|---|---:|---:|---:|---:|---|
| 单级 6-bit（对照） | 0.5469 | 0.6010 | 0.2712 | 0.3039 | — |
| 2 级 3+3 bit（等比特） | 0.6752 | 0.7457 | 0.3667 | 0.3942 | **明显更差，否决** |
| 3 级 2+2+2 bit（等比特） | 0.7993 | 0.8304 | 0.4646 | 0.4893 | **更差，否决** |
| rank-conditioned 64 词码本 | 0.5456 | 0.5992 | 0.2725 | 0.3025 | 与共享码本持平（±0.0015），无收益 |

结论：**多级 VQ 与按 rank 重训码本都不值得做；值得做的是“配对方向 + scale 粒度随矩阵结构轴”**。
后者需要 codec 增加 `pair_axis`（沿行/沿列配对）与按结构单元取 block size，尚未实现。

## 11. 实现顺序（已执行到第 1 步）

1. ✅ 已提交 `931b5e1`（benchmark-experiments）：随机 SVD 默认开启 + p98 改 kthvalue 顺序统计量；
2. ⏳ 先跑 **512 updates** 门槛（base / C1 / C3，同一 512-step cosine、同一随机 SVD），
   runbook `platform/docs/VQ_PLAN_CANDIDATES.zh-CN.md`；
3. 门槛通过后再跑 4096；`pair_axis` + 每单元 scale 留到下一步（预计 −5% rel_U / +0.07 bit）。

kthvalue 实测：单块（2048 值）统计 5.6× 加速，但全 Muon 参数集（10.6M 值、5184 块）上是
**184.5 ms → 119.7 ms（1.5×，每 update 省 ~65 ms）**；保真度不变（rel_U 0.5661 vs 0.5662）。
随机 SVD 的收益更大：C1 optimizer step 2793 → 1795 ms（−36%），C3 2419 → 1421 ms（−41%）。



## 12. NS 感知码本（H3）离线验证：负结果

设置：生产 32 词 2D 码本（seed1 校准）作为初值；在 seed1 的 6 个 layer-snapshot 记录上，
用 Adam（lr=2e-3，60 步）最小化 `1 - cos(NS(G+μM), NS(G+μM̂))`；
rank、p98 scale、最近邻分配都按 codec 原样冻结，只动 32 个码字。评估在 seed0（跨 seed，与生产用法一致）。

| | rel_U | cos_U |
|---|---:|---:|
| MSE 码本（生产） | 0.5764 | 0.8259 |
| NS 微调（最好一步，step 10） | 0.5744 | 0.8270（+0.13%） |
| NS 微调（60 步结束） | 0.5815 | 0.8231（−0.34%） |

训练 loss 在 0.153–0.170 间震荡、评估先升后降，属于典型的过拟合/硬分配不稳。
上限论证：32 个码字只决定残差的 2.5 bit/scalar 表示；把 2.5→3.0 bit（码字数 32→64）
能让加权 rel_U 从 0.5388 降到 0.4338（−19%），而挪动码字最多只带来 0.13%。
**结论：码本位置不是瓶颈，速率（信息量）才是。** 这也与 EF oracle（32-bit 误差缓冲可完全恢复 FP32）
相互印证：3 bit 下缺的是信息，不是码本的摆放。

## 13. μ-law 在当前 2D 学习码本上的离线对照

同一套残差、p98 分块尺度与 k-means 码本（seed0 拟合、seed1 评估，3 update × 3 层），
只在量化前加逐点 μ-law、在反变换后还原：

| 词数 | μ | 加权 rel_U | QKV | O | MLP |
|---:|---:|---:|---:|---:|---:|
| 64 | 0（现状） | **0.4277** | 0.6478 | 0.6644 | 0.3155 |
| 64 | 16 | 0.5170 | 0.7526 | 0.8002 | 0.3932 |
| 64 | 64 | 0.5597 | 0.7974 | 0.8459 | 0.4347 |
| 64 | 255 | 0.5784 | 0.8141 | 0.8710 | 0.4535 |
| 32 | 0（现状） | **0.5310** | 0.7744 | 0.8188 | 0.4038 |
| 32 | 16 | 0.6128 | 0.8557 | 0.8998 | 0.4859 |
| 32 | 64 | 0.6512 | 0.8793 | 0.9342 | 0.5303 |
| 32 | 255 | 0.6762 | 0.9082 | 0.9428 | 0.5559 |

μ-law 使 rel_U 恶化 21%–27%，且随 μ 单调变差。
原因：k-means 码本已按密度分配码字（非均匀量化），再叠加 μ-law 等于二次扭曲；
反变换会把高值端的量化误差放大。中期报告里 μ-law 的收益来自**标量 INT3 均匀量化**，
与学习式 2D 码本不是同一设定。

### 13.1 只有码本 vs 只有 μ-law（等比特 3 bit/scalar）

| 方案 | 加权 rel_U | QKV | O | MLP |
|---|---:|---:|---:|---:|
| 2D 码本 64 词（现状） | **0.4277** | 0.6478 | 0.6644 | 0.3155 |
| 标量 8 电平均匀，μ=0 | 0.4857 | 0.7127 | 0.7790 | 0.3640 |
| 标量 8 电平均匀，μ=16 | 0.5327 | 0.7853 | 0.8372 | 0.3998 |
| 标量 8 电平均匀，μ=64 | 0.6206 | 0.8618 | 0.9246 | 0.4921 |
| 标量 8 电平均匀，μ=255 | 0.6927 | 0.9241 | 0.9660 | 0.5717 |
| 标量 Lloyd–Max 8 电平，μ=0 | 0.4473 | 0.6709 | 0.7157 | 0.3299 |
| 标量 Lloyd–Max 8 电平，μ=16 | 0.5302 | 0.7732 | 0.8106 | 0.4041 |
| 标量 Lloyd–Max 8 电平，μ=64 | 0.5711 | 0.8097 | 0.8564 | 0.4460 |
| 标量 Lloyd–Max 8 电平，μ=255 | 0.6005 | 0.8347 | 0.8825 | 0.4775 |

等比特下：2D 码本 0.4277 最好；标量最优（Lloyd–Max，无 μ-law）0.4473，差 4.6%；
μ-law 在标量路径上同样变差（μ 越大越差）。因此两条路径都不采用 μ-law。
