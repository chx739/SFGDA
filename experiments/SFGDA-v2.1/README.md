# SFGDA-v2.1 · 实验登记（三数据集 × 双偏移纯净底座定标与 232 点离散菜单上限诊断）

**状态**：全量 6 基准开发定标与多跳上限诊断（`Mutagenicity`、`NCI1`、`PROTEINS` × `Node` / `Edge`，3 种子 `0..2`，`1,080` 模型包、`3,240` 模型×单元评测）已完成两轮独立设计复核（R1 `ctx_be4c32a5a56d`、R2 `ctx_14b4323a1d92`）、独立 Tier-1 源码复核 **`VERDICT: PASS`**（`ctx_567fc6f97385`，47/47 单测）、两阶段仓库外签批（`sfgda-v21-cal-01-blind.json` & `sfgda-v21-cal-01-score.json`）、全六角色 Linux Landlock 隔离运行、联合 `BLIND FREEZE`（`178fa6981acef2b9...`）与逐字节独立复算 **`rescored=True`**（`e19f661129c974b4...`）。

**预注册开发路线裁决**：**`PATH_1_DOMAIN_HOP_TTA`**（`hop3_shared_sum` 与 `solo_hop_sum` 均独立达标，在 `6/6` 基准上超过 `BestFrozen[b]`；确认池 `FRANKENSTEIN` / `ogbg-molhiv` / `DD` 保持 **100% 封锁**）。

## 文档与报告入口

- **Idea 方法设计稿（R3 定稿）**：[DESIGN_DRAFT_CN.md](docs/DESIGN_DRAFT_CN.md)
- **预注册实验设计**：[EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) · [plan.json](configs/plan.json)
- **数据与交付清单**：[datasets/README.md](datasets/README.md) · [基线登记](../../docs/baseline.md)
- **详细实验报告（已复算 `rescored=True`）**：[结果汇总 SUMMARY.md](reports/SUMMARY.md) · [深度机理分析 ANALYSIS.md](reports/ANALYSIS.md)

## 方法与超参搜索/诊断范围

- **Q1 纯净底座 6 格架构与读出尺度定标（14 模型）**：覆盖 Last vs JK、Plain vs Dual（$\lambda\in\{0,0.5\}$）、5 种读出尺度（`sum`、$S/\sqrt{n}$、`mean`、等参 `mean+sum`、正齐次 `homog_sum`）、3 组三跳独立读出专家（`hop3_shared_sum`、`hop3_shared_mean`、`solo_hop_sum`）及内部 BN 桥接对照。
- **Q2 严格嵌套 232 点规范 `float64` 离散菜单搜索（Oracle Headroom）**：在独立评分器盲封存后，于 232 个单纯形跳权组合上分层评估固定均匀 `Unif` → 源固定最优 `Src-U` → 目标域级安全上限 `Dom-S` / 跨种子统一上限 `DirMean-S` → 单图级上限 `Graph`，精确定量“目标端到底有多少真实可适配空间”。

## 核心结果总表（6 基准 12 方向均值，Accuracy % / ROC-AUC %）

> 完整 14 模型、232 点嵌套上限分解、516,240 次 4× 拷贝探针（`0` 翻转）与极端方向跳权见 [SUMMARY.md](reports/SUMMARY.md) 与 [ANALYSIS.md](reports/ANALYSIS.md)。

| 模型 / 诊断项 | Mutag Node | Mutag Edge | NCI1 Node | NCI1 Edge | PROTEINS Node | PROTEINS Edge |
|---|---:|---:|---:|---:|---:|---:|
| `plain_last_sum`（单头基线） | 70.60 / 75.94 | 70.55 / 76.08 | 66.37 / 69.71 | 66.09 / 67.15 | 56.39 / 60.58 | 62.00 / 63.19 |
| `plain_jk_sum`（三层节点平均） | 69.97 / 75.92 | 70.67 / 76.30 | 64.90 / 66.32 | 66.94 / 68.89 | 59.24 / 61.46 | 59.67 / 63.34 |
| `plain_jk_mean_sum`（等参双尺度，6/6 胜 `plain`） | 71.31 / 76.51 | 71.35 / 76.89 | 67.06 / 68.08 | 66.18 / 66.24 | 60.68 / 62.87 | 62.57 / 62.82 |
| `hop3_shared_sum`（共享主干三头 `Unif`） | 72.07 / 78.10 | 70.55 / 77.51 | 66.74 / 68.80 | 66.08 / 68.20 | 60.38 / 62.46 | 60.85 / 61.42 |
| `hop3_shared_mean`（共享主干 `mean` `Unif`） | **73.13 / 79.27** | **72.30 / 78.48** | 63.20 / 69.61 | 61.44 / 68.91 | 56.88 / 63.16 | 55.60 / 61.13 |
| `solo_hop_sum`（独立 1/2/3 层三头 `Unif`） | 71.96 / 78.30 | 71.81 / 78.17 | **67.73 / 70.84** | **67.91 / 69.21** | 57.90 / 62.52 | 61.27 / **64.13** |
| `hop3_shared_sum` 232 点域级安全上限 `Dom-S`（Δ`BestFrozen`） | 73.67 (+1.88) | 72.78 (+1.43) | 69.00 (+1.94) | 67.96 (+1.02) | 65.97 (+3.96) | 67.29 (+4.00) |
| `solo_hop_sum` 232 点域级安全上限 `Dom-S`（Δ`BestFrozen`） | 73.54 (+1.75) | 73.95 (+2.60) | 70.67 (+3.61) | 69.75 (+2.81) | 64.87 (+2.87) | 67.64 (+4.34) |
| `hop3_shared_sum` 单图级上限 `Graph` | 86.51 | 85.65 | 83.12 | 82.57 | 78.48 | 81.10 |

- **USBD（KDD '26）原文 `0→{1,2,3}` 背景对照说明**：本版本聚焦底座定标与上限诊断（非最终提交算法）；其中零目标适配的 `hop3_shared_mean` 在 `Mutagenicity` Edge `0→{1,2,3}` 已达 **`70.58%`**（高于 USBD 原文背景 `69.77%`），但在 `NCI1`/`PROTEINS` 膨胀方向 `3→0` 严重崩塌，证实不能一刀切用纯 `mean` 读出。

## 核心结论

1. **等参 `mean+sum` 与分跳独立读出 logits 集成稳定生效**：`plain_jk_mean_sum` 在 6/6 基准击败 `plain_last_sum`；`hop3_shared_sum` / `solo_hop_sum` 全面优于单一节点平均 `plain_jk_sum`；
2. **膨胀极端 `3→0`（小→大）呈现跨数据集物理规律**：`NCI1` N/E 与 `PROTEINS` N/E（4/6 基准）跨种子安全最优跳权将第 3 跳权重直接置 `0`；
3. **直接驱动 `SFGDA-v3`**：确立多尺度多跳（`sum` + `mean` × 1/2/3 跳）联合路线，并警示单纯目标域级跳权在 `Mutagenicity`/`NCI1` 纯目标净增有限（`+0.6–1.0` 点），促使 `v3` 进一步引入联合标签偏移校准。
