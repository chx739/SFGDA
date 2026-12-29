# SFGDA-v2 · 实验登记（Scale-Decoupled GIN + Prior-Aware Pairwise Conservative Gate `P3-Gate`）

**状态**：已完成 Tier-1 实现、Round 2 独立只读 Codex 源码复核 **`PASS`**（`ctx_34dd26dc085e`，`gpt-6.3-astra ultra`，63/63 单测）及 Phase 1 正式运行（`sfgda-v2-phase1-01`，双卡各 12 进程，`1,600` 次拟合，`BLIND FREEZE` + **`rescored=True`**，逐字节一致）。4 行放行决策表结论为 **`STOP`**，确认集 `NCI1` / `PROTEINS` 继续保持 100% 封锁未触碰。

## 文档与报告入口

- **Idea 方法设计稿（R3 定稿）**：[DESIGN_DRAFT_CN.md](docs/DESIGN_DRAFT_CN.md)
- **预注册实验设计**：[EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) · [plan.json](configs/plan.json)
- **数据与交付清单**：[datasets/README.md](datasets/README.md) · [基线登记](../../docs/baseline.md)
- **详细实验报告（已复算 `rescored=True`）**：[结果汇总 SUMMARY.md](reports/SUMMARY.md) · [深度机制分析 ANALYSIS.md](reports/ANALYSIS.md)

## 方法与超参搜索/消融范围

- **核心方法（`v2_full`）**：源端训练尺度解耦双路径 GIN（拷贝不变分支 $f_{\text{inv}}$ + 广延分支 $f_{\text{ext}}$，辅以 $\lambda_{\text{inv}}=\lambda_{\text{ext}}=0.5$ 独立损失），交付冻结模型与 9 标量源内 6 折响应头；目标端通过 `P3-Gate` 在 **1,001 点离散先验敏感性网格**上校验成对决策与成对胜率保守下界，决定是否从安全锚点 $a_0$ 切换至候选臂。
- **超参/搜索与消融规模**：
  - 无目标端超参搜索（仅在推理期于预注册 `1,001` 点离散先验网格上闭式计算保守下界）；
  - 共 **27 项严格匹配消融与竞争假设对照**，涵盖等参双 `sum`（BN/LN）、去辅助损失（$\lambda=0$）、单臂固定校准、6 组选择器消融（去成对护栏、固定先验、点估计 MLE 等）以及 **M2 零增参多跳 `JK` 对照 `ctrl_jk_fixed_frozen`**。

## 与基线（USBD & 关键对照）对比摘要（Accuracy % / ROC-AUC %）

> **口径提示**：USBD（KDD '26）原文仅发布 `Mutagenicity` `0→{1,2,3}` 背景值（交付 $K=20$ 合成图），12 方向未发表格留 `—`。完整 27 项总表与 12 方向明细见 [SUMMARY.md](reports/SUMMARY.md)。

| 方法 / 对照 | Mutag Node 12 方向 Acc / AUC | Mutag Node `0→{1,2,3}` Acc | Mutag Edge 12 方向 Acc / AUC | Mutag Edge `0→{1,2,3}` Acc |
|---|---:|---:|---:|---:|
| **`ctrl_jk_fixed_frozen`（M2 零增参多跳 JK，全场第一）** | **71.33 / 78.13** | 68.96 | **70.22 / 77.19** | **69.47** |
| `ctrl_sum2_bn_matched`（等参双 sum+BN） | 70.60 / 76.87 | **70.15** | 69.29 / 74.96 | 65.68 |
| `ref_frozen_joint`（v1.1 隐藏最强锚点） | 70.51 / 76.03 | 69.19 | 70.00 / 76.11 | 67.08 |
| `ref_plain_gin`（原单头源基线） | 70.24 / 74.97 | 69.75 | 68.83 / 74.09 | 67.42 |
| `v2_no_aux_frozen`（去辅助损失 $\lambda=0$） | 69.46 / 76.19 | 68.59 | 68.74 / 76.73 | 64.39 |
| **`v2_full`（主方法，0/120 触发 = `v2_frozen_full`）** | **68.01** / 76.79 | 66.84 | **66.58** / 73.99 | 63.64 |
| *USBD（KDD '26 原文背景，不同赛道）* | — | *70.73* | — | *69.77* |
| *`v2_full` 相对 USBD 原文背景* | — | *-3.89* | — | *-6.13* |
| *`ctrl_jk_fixed_frozen` 相对 USBD 原文背景* | — | *-1.77* | — | *-0.30* |

## 核心结论

1. **定理 1 精确成立，但主方法 H1/H3 证伪（`STOP`）**：真实目标图 4× 拷贝翻转率严格 **`0.00%`**；但 $\lambda=0.5$ 强辅助惩罚损伤联合校准，且源内 6 折响应似然比跨 3.7× 规模外推时凸包覆盖率仅 **`6.7% / 10.0%`**，致使 `P3-Gate` 保守拒收 `0/120` 触发；
2. **意外突破（M2 零增参多跳 `JK` 登顶）**：仅把末层 $h^{(3)}$ 改为三层均值汇聚 `JK`，零额外参数、零目标适配即冲到 **`71.33/78.13`（Node）** 与 **`70.22/77.19`（Edge）**（AUC 暴涨 **`+3.16 / +3.10`**，Edge `0→{1,2,3}` `69.47%` 逼近 USBD），直接催生跨 3 数据集系统诊断实验 [SFGDA-v2.1](../SFGDA-v2.1/README.md)。
