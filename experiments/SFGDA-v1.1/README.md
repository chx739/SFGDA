# SFGDA-v1.1 · 实验登记（Strong `sum`-Pool GIN + TT-BN + Temperature-Decoupled Geometry + Residual-Gated IM）

**状态**：已完成 Tier-1 实现、Round 10 独立 Codex 源码复核 **`PASS`**（`ctx_3ae69884ac2a`，`gpt-6.3-astra ultra`，61/61 单测）及 Phase 1 正式运行（`sfgda-v11-phase1-03`，双卡各 12 进程，`BLIND FREEZE` + **`rescored=True`**）。Phase 1 门控结论为 **`passed: false`**，依预注册止损条款暂停 Phase 2（`NCI1` / `PROTEINS` 保持零触碰）。

## 文档与报告入口

- **Idea 方法设计稿**：[DESIGN_DRAFT_CN.md](docs/DESIGN_DRAFT_CN.md)
- **预注册实验设计**：[EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) · [plan.json](configs/plan.json)
- **数据与交付清单**：[datasets/README.md](datasets/README.md) · [基线登记](../../docs/baseline.md)
- **详细实验报告（已复算 `rescored=True`）**：[结果汇总 SUMMARY.md](reports/SUMMARY.md) · [深度机制分析 ANALYSIS.md](reports/ANALYSIS.md)

## 方法与超参搜索/消融范围

- **承接与核心方法（`ig_v11_full`）**：基于 [SFGDA-v1](../SFGDA-v1/reports/ANALYSIS.md) 复盘，将骨干对齐为顶会标准 3 层 `sum`-pool GIN（`dropout=0.0` + 2 层单位球 `proj_head` + 源验证早停），并在目标端串联三段无源适配：全量 TT-BN 统计更新 → 温度解耦各向异性几何 $\bar M$（式 3′）→ 覆盖残差门控信息最大化自训练（20 epoch）。
- **超参选择与消融规模**：
  - 源端验证集回放单标量 $\widehat\rho$ 网格选择（目标端零调参）；
  - 维度诊断 $d \in \{4, 8\}$；
  - 共 **11 项配对因果消融**（`plain_source_gin`、`ttbn_source_gin`、`ig_v11_geom_raw_M`、`ig_v11_geom_only`、`ig_v11_no_base`、`ttbn_im_uniform_plain`、`ttbn_im_uniform_geom`、`ctrl_conf_gate_im`、`ctrl_random_gate_im`、`ctrl_reverse_gate_im`、`ig_v11_full`）。

## 与基线（USBD & 源基线）对比摘要（Accuracy % / ROC-AUC %）

> **口径提示**：USBD（KDD '26）原文仅发布 `Mutagenicity` `0→{1,2,3}` 背景值（交付 $K=20$ 合成图），12 方向未发表格留 `—`。完整 12 方向逐项明细与 H1–H3 检验见 [SUMMARY.md](reports/SUMMARY.md)。

| 方法 / 对照 | Mutag Node 12 方向 Acc / AUC | Mutag Node `0→{1,2,3}` Acc | Mutag Edge 12 方向 Acc / AUC | Mutag Edge `0→{1,2,3}` Acc |
|---|---:|---:|---:|---:|
| **`plain_source_gin`（升级后强源基线）** | **70.24 / 74.97** | **69.75** | **68.83 / 74.09** | 67.42 |
| `ttbn_source_gin`（全量 TT-BN） | 65.94 / 72.83 | 63.27 | 66.75 / 73.25 | 64.82 |
| `ig_v11_geom_raw_M`（未投影原度量） | 66.36 / 73.16 | — | 67.36 / 73.61 | — |
| `ig_v11_geom_only`（子空间投影 $\bar M$） | 66.52 / 73.24 | 65.63 | 67.48 / 73.66 | 66.53 |
| `ttbn_im_uniform_geom`（均匀几何 IM） | 67.38 / 73.33 | 66.42 | 67.74 / 73.51 | 66.11 |
| `ctrl_conf_gate_im`（纯置信门控 IM） | 67.47 / 73.65 | 66.24 | 68.46 / **74.31** | **67.53** |
| **`ig_v11_full`（预注册主方法，`d=4`）** | **67.35** / 73.34 | 66.21 | **67.95** / 73.68 | 66.21 |
| `ig_v11_full`（`d=8` 诊断） | 67.73 / 73.69 | 65.43 | 67.05 / 73.00 | 65.11 |
| *USBD（KDD '26 原文背景，不同赛道）* | — | *70.73* | — | *69.77* |
| *主方法相对 USBD 原文背景* | — | *-4.52* | — | *-3.56* |

## 核心结论

1. **骨干跃升有效，但目标适配三步证伪两步**：`plain_source_gin` 较 v1 飙升 **`+22.65 / +18.26`** 点；但全量替换 TT-BN 破坏 `sum`-pool 规模判别锚点，引发 **`-4.30 / -2.07`** 点剧烈负迁移（H1 证伪）；
2. **局部 2-edge 几何修正效应微弱且门控弱于纯置信**：$\bar M$ 相对原度量仅 `+0.16/+0.11` 点，残差门控 `ig_v11_full` 未能击败纯置信门控 `ctrl_conf_gate_im` 与零适配 `plain_source_gin`（H3 证伪），且无锚定 IM 使 ECE 恶化 10+ 百分点；
3. **直接驱动 `SFGDA-v2`**：放弃破坏性全量 TT-BN 与局部 2-edge 交换，转向尺度解耦表征与保守风险控制。
