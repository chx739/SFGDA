# SFGDA-v1 · 实验登记（Identifiable Geometry via Degree-Preserving 2-Edge Swaps）

**状态**：Phase 1（`Mutagenicity` Node & Edge，12 方向 × 5 种子）已完成独立 Codex 源码复核 **`PASS`**（`ctx_75e3dea2e827`，44/44 单测）、两阶段仓库外签批（`sfgda-v1-mutag-node-02.json` / `sfgda-v1-mutag-edge-02.json`）、Linux Landlock 隔离运行、`BLIND FREEZE` 与逐字节独立复算 **`rescored=True`**；因主方法目标端净收益触发预注册 §3.9 止损条件，**暂停 Phase 2（`NCI1` / `PROTEINS`）扩展**。

## 文档与报告入口

- **Idea 方法设计稿**：[DESIGN_DRAFT_CN.md](docs/DESIGN_DRAFT_CN.md)
- **预注册实验设计**：[EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) · [plan.json](configs/plan.json)
- **数据与交付清单**：[datasets/README.md](datasets/README.md) · [基线登记](../../docs/baseline.md)
- **详细实验报告（已复算 `rescored=True`）**：[结果汇总 SUMMARY.md](reports/SUMMARY.md) · [深度机制分析 ANALYSIS.md](reports/ANALYSIS.md)

## 方法与超参搜索/消融范围

- **核心方法（`ig_full_netcorr`）**：统一 3 层 GIN（`hidden_dim=128`, `d=4`, `H=4`），源端联合训练常规分支 $b_c(G)$ 与边特征二次型分支 $Q_h(G)$，仅交付冻结模型与单个源端样本外净纠错率选出的标量步长 $\widehat\rho$；目标端在无标签图上通过保度 2-edge 交换估计可识别任务度量 $M$，经保留子空间投影与谱盒约束回代分类。
- **超参搜索与消融规模**：
  - 源端 OOF 曲线选择标量收缩系数 $\widehat\rho$（对照组含固定 $\rho=1$ 直接校准 `ig_direct_rho1` 与源交叉熵选 $\rho$ `ig_source_ce_rho`）；
  - 维度敏感性诊断 $d \in \{4, 8\}$；
  - 共 **9 项固定因果消融与随机对照**（`plain_source_gin`、`joint_frozen_id`、`ig_no_base_branch`、`ig_shortcut_eq5`、`unit`/`scalar`/`diagonal`、随机非边、遮边预测、同谱 Haar 随机旋转）。

## 与基线（USBD & 源基线）对比摘要（Accuracy % / ROC-AUC %）

> **口径提示**：USBD（KDD '26）原文仅发布 `Mutagenicity` `0→{1,2,3}` 背景值（且交付 $K=20$ 合成图，属不同权限赛道），12 方向未发表格严格留 `—`。完整 12 方向明细与 H1–H3 诊断见 [SUMMARY.md](reports/SUMMARY.md)。

| 方法 / 基线 | Mutag Node 12 方向 Acc / AUC | Mutag Node `0→{1,2,3}` Acc | Mutag Edge 12 方向 Acc / AUC | Mutag Edge `0→{1,2,3}` Acc |
|---|---:|---:|---:|---:|
| `plain_source_gin`（常规源基线） | 47.59 / 44.44 | 54.17 | 50.57 / 50.21 | 57.03 |
| `joint_frozen_id`（联合源训冻结 $M=I$） | 50.95 / 53.27 | 42.83 | 53.06 / 53.96 | 51.98 |
| **`ig_full_netcorr`（预注册主方法，`d=4`）** | **50.95** / 53.00 | 43.42 | **53.31** / 53.35 | 53.28 |
| `ig_direct_rho1`（$\rho=1$ 直接校准） | 49.93 / 50.39 | 44.26 | 52.04 / 50.44 | 53.68 |
| `ig_no_base_branch`（去掉未适应 $b_c$） | 57.18 / **63.28** | 56.95 | 57.34 / 60.04 | 57.15 |
| `ig_shortcut_eq5`（0-hop 外生快捷势） | **58.14** / 60.37 | **60.94** | **57.44** / **60.05** | **59.30** |
| `ig_full_netcorr`（`d=8` 诊断） | 49.94 / 50.92 | 42.31 | 51.12 / 51.78 | 48.39 |
| *USBD（KDD '26 原文背景，不同赛道）* | — | *70.73* | — | *69.77* |
| *主方法相对 USBD 原文背景* | — | *-27.31* | — | *-16.49* |

## 核心结论

1. **H1 与 H2 成立**：目标图保度 2-edge 交换确实存在非平凡可识别子空间（`d=4` 平均保留秩 `5.98/6.68`，结构检查通过率 `97.8%–100%`），覆盖残差分桶高残差组持续呈现最严重误改；
2. **H3 未达标（触发止损）**：`ig_full_netcorr` 相对冻结联合源模型 `joint_frozen_id` 的净增益仅 **`+0.00 / +0.25`** 点；
3. **直接驱动 `SFGDA-v1.1`**：低基线（`47%–53%`）首要源于 `mean`-pool 丢失图规模/计数信息与冻结源 BN 漂移，且无回流快捷势（`58.14%/57.44%`）大幅优于 3 层 GNN 换边图势。
