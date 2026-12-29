# SFGDA-v3.1（SpecRFF-GDA）

> **当前状态**：**Phase 1 正式运行已完成并逐字节复算 `rescored=True`**（运行标识 `sfgda-v31-phase1-02`，`valid=True`，独立设计审阅 R2 `DESIGN_PASS` + 独立源码 Tier-1 R3 `PASS`）；Phase 1 放行门控裁决为 **`HOLD_DEV_STOP`**（2/4 谓词通过：`g_clear_v3_gnn_bar=true`、`g_beat_linear_ctrl=true`；`g_beat_frozen_rff=false`、`g_beat_sym_laplacian=false`）。依 SOP **Phase 2 独立确认池（`FRANKENSTEIN` N/E、`ogbg-molhiv` N/E、`DD` N）保持 100% 封锁零接触**。

## 方法与核心实证发现

**SpecRFF-GDA**（受信提供方协议下的零源样本多尺度随机傅里叶图核 + 谱能量自适应随机游走流形适配）在无 `BatchNorm`、零源节点嵌入、零目标反向传播的前提下，仅用 360 次精确凸拟合（全量总耗时 `< 7` 分钟，峰值内存 `351 MiB`）实现：

1. **大幅跨越历史深度 GNN 基准**：预注册 **`V31 默认`**（`rff_plus_lin`）6 基准均值达 **`68.82% Acc / 72.58% AUC`**，超越 `SFGDA-v3` 官方 `rescored=True` 深度 GNN 基准 `plain_last_sum` **`+4.60 / +4.72`**、超越 `plain_jk_mean_sum` **`+2.49 / +3.07`**、超越 `dualenc_scalehop_raw` **`+2.56 / +1.62`**，并在 USBD `0→{1,2,3}` 原文背景 12 个已发表单元格上取得 `68.52%`（vs `66.64%`，`+1.88`、`9/12` 胜出）；
2. **揭示决定性亲和图机制教训（触发 `HOLD_DEV_STOP` 的唯一根因）**：109 组闭式搜索中 Accuracy 与 ROC-AUC 前 10 名 **10/10 全部落在 `rff_only + rw` 家族**；其中同参数注册对照 `ctrl_rff_only_aff` 达 **`69.22% Acc / 72.86% AUC`**（相对冻结 `+0.81 / +1.49` 且 6/6 正 AUC 增益，双指标领先 `rff_only/sym` `+0.09 / +0.18` 与 `rff_only/fixed_1` `+0.04 / +0.15`，USBD `0→{1,2,3}` 背景达 `69.13%`），`V31 统一最优` 达 **`69.31% Acc / 72.79% AUC`**。`V31 默认` 仅因目标亲和图强制赋予低判别 0/1 跳线性均值（`NCI1` 仅 `48.05%` AUC）20% 固定权重，毒化了 `NCI1` 目标近邻图导致两项门控未过（详见 [ANALYSIS.md](reports/ANALYSIS.md)）。

## 正式十二方向结果表（Phase 1 Accuracy %，`rescored=True`）

> 主体 12 方向、相对 USBD 与胜出方向归属 **`V31 默认`** `('rff_plus_lin', 15, 'cos1', 'rw', 'ray_2.0')`；**`V31 统一最优`** `('rff_only', 10, 'cos2', 'rw', 'ray_2.0')` 为 Phase 1 109 格点事后开发探索。完整 ROC-AUC 表、USBD `0→{1,2,3}` 原文背景对照与历史 `SFGDA-v3` GNN 参考见 [SUMMARY.md](reports/SUMMARY.md)。

| 方向 | Mutagenicity Node | Mutagenicity Edge | NCI1 Node | NCI1 Edge | PROTEINS Node | PROTEINS Edge |
|---|---:|---:|---:|---:|---:|---:|
| 0→1 | 81.18 | 78.25 | 70.81 | 68.37 | 63.81 | 61.01 |
| 0→2 | 72.18 | 71.22 | 67.79 | 64.97 | 50.79 | 42.01 |
| 0→3 | 66.36 | 67.43 | 60.72 | 52.93 | 70.54 | 75.99 |
| 1→0 | 76.03 | 75.35 | 76.46 | 77.35 | 56.62 | 84.53 |
| 1→2 | 77.62 | 77.53 | 67.21 | 62.80 | 59.14 | 65.32 |
| 1→3 | 60.09 | 64.00 | 67.52 | 69.91 | 24.37 | 59.35 |
| 2→0 | 71.97 | 71.94 | 72.68 | 72.81 | 66.69 | 83.45 |
| 2→1 | 83.30 | 80.83 | 64.77 | 62.10 | 72.73 | 74.53 |
| 2→3 | 70.93 | 70.71 | 70.67 | 72.71 | 58.64 | 75.91 |
| 3→0 | 69.87 | 71.66 | 72.05 | 65.08 | 71.15 | 72.52 |
| 3→1 | 77.92 | 76.73 | 65.51 | 60.72 | 70.43 | 69.14 |
| 3→2 | 78.30 | 78.71 | 72.13 | 68.28 | 65.18 | 65.04 |
| **V31 统一最优** | **74.02** | **74.02** | **70.23** | **67.50** | **60.98** | **69.12** |
| V31 默认 | 73.81 | 73.70 | 69.03 | 66.50 | 60.84 | 69.07 |
| USBD | — | — | — | — | — | — |
| **相对 USBD** | — | — | — | — | — | — |
| **胜出方向** | — | — | — | — | — | — |

## 文档与代码索引

- [探索历程全纪要（v1 → SpecRFF-GDA，R2）](docs/EXPLORATION_LOG_CN.md)
- [顶会级方法设计与理论证明（R2 `DESIGN_PASS`）](docs/DESIGN_DRAFT_CN.md)
- [实验预注册与 109 组全量搜索方案（R2 `DESIGN_PASS`）](docs/EXPERIMENT_DESIGN.md)
- [机器可读配置与放行门控（R2）](configs/plan.json)
- [数据集登记与封闭交付白名单（R2）](datasets/README.md)
- [正式结果汇总（`sfgda-v31-phase1-02`, `rescored=True`）](reports/SUMMARY.md)
- [深度机制与消融分析（`HOLD_DEV_STOP` 归因）](reports/ANALYSIS.md)
- 源码与测试：`src/`（6 模块）、`scripts/`（6 隔离运行脚本）、`tests/test_sfgda_v31.py`（40 项合成 QA 单测）
