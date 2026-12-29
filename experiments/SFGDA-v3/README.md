# SFGDA-v3 · 实验登记（SpecShift-GDA）

**状态**：**Phase 1 已完成独立逐字节复算（`rescored=True`），预注册放行门控判定 `HOLD_DEV_STOP`**（`sfgda-v3-phase1-01`，`g_beat_plain=false, g_beat_frozen=false, g_beat_competitors=false, g_prior_recovery=false`；**Phase 2 确认池 `FRANKENSTEIN` / `ogbg-molhiv` / `DD` 严格保持 100% 封锁零接触**）。

- **独立审阅与审批存证**：
  - 设计审阅（Codex `gpt-6.3-astra ultra`）：R1（`ctx_d2030b1f0450`）、R2（`ctx_2d66cfe4ac4b`）收口锁定 R3；
  - 源码 Tier-1 复核（Codex `gpt-6.3-astra ultra`）：Round 2 **`VERDICT: PASS`**（`task_5f847b3c3ea8` / `ctx_7d8ab46c27bc`，18/18 文件 SHA-256 校验通过，27/27 全套单测 + 7/7 定点回归 + 1/1 双卡合成流水线 `rescored=True`）；
  - 仓库外只读批准凭证：盲跑 `/etc/sfgda-approvals/sfgda-v3-phase1-01-blind.json`（`a34dc651...`）、独立评分放行 `/etc/sfgda-approvals/sfgda-v3-phase1-01-score.json`（`57e09922...`）；
  - 联合盲封存与复算：`BLIND FREEZE`（`0442dddf...`），`score/report.json == rescore/report.json`（`60d44964...`，`5,769,044` 字节），**`rescored=True`**，`2,640` 神经拟合 + `52,920` 目标格点评测；
  - 结项说明：本文件为运行封存并复算完成后更新的结项登记（运行前被 `common.py` `LOCK` 锁定的 R3 预注册 `README.md` 原文 SHA-256 为 `afb3268edb6ddc313c4ab90c987e6f6c04a9a8ac4863b0b16a1a2d6da913905a`；其余 4 份 R3 设计文件与全部 13 份已审源码/单测文件保持逐字节未改）。
- **核心文档与报告**：
  - Idea 方法设计稿（R3 定稿）：[DESIGN_DRAFT_CN.md](docs/DESIGN_DRAFT_CN.md)
  - 预注册实验设计（R3 定稿）：[EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) · [plan.json](configs/plan.json)
  - 数据与交付清单（R3 定稿）：[datasets/README.md](datasets/README.md) · [默认基线登记 USBD](../../docs/baseline.md)
  - 详细实验报告：[结果汇总 SUMMARY.md](reports/SUMMARY.md) · [深度机制分析 ANALYSIS.md](reports/ANALYSIS.md)

---

## 方法、147 格点全量超参搜索与 8 项对照概览

- **架构与隔离**：单一共享带偏置 3 层 GIN（`128F+284,684`）+ 6 个 Scale×Hop 头（`{sum, mean} × {1,2,3}`）+ 严格嵌套 5 折 OOF-CV / OOF-BCTS，仅交付 15 个标量（`dualenc_scalehop` 11 标量，`plain_*` 0 标量）；目标端零反向传播，Stage 1 执行目标 RMS 均衡与无监督谱共识重加权，Stage 2 执行固定源缩放先验估计与阈值校准（排序指标严格在冻结 `float64` $s^{\text{spec}}$ 上计算，定理 3 保证 ROC-AUC 恒等）。
- **全量目标端超参搜索（`7 × 21 = 147` 规范五元组，零额外神经训练，Phase 1 共 52,920 格点评测）**：
  - 7 排序键：`(none, 0.0)` + `{offdiag_rowsum, rank1_offdiag, cross_scale} × {0.5, 1.0}`；
  - 21 阈值键：`(none, 0.0, {identity, quantile, bayes_logit})` + `{ens6, sum3, rawprob_sum} × {0.5, 0.75, 1.0} × {quantile, bayes_logit}`；
  - 预注册锁定 **`V3 默认`** `(offdiag_rowsum, 1.0, ens6, 1.0, quantile)` 均值 `64.25%`（AUC `70.20%`），触发 **`HOLD_DEV_STOP`**；
  - 147 格点全量搜索事后最优 **`V3 统一最优`** `(none, 0.0, rawprob_sum, 1.0, bayes_logit)` 均值 **`66.56%`**（AUC **`70.49%`**），前 10 名清一色为 `rawprob_sum + bayes_logit`，在全部 6/6 基准上大幅压低目标先验 MAE（4 强偏移集降幅 `-0.1082`），同时超过 `plain_last_sum`（`64.22%`）、`ctrl_frozen_raw_6unif`（`65.76%`）、`ctrl_frozen_6unif`（`65.80%`）、`ctrl_mlls_em`（`65.89%`）、`ctrl_im_simplex`（`63.95%`）、`ctrl_prior_src_match`（`61.59%`）与 `ctrl_ttbn_plain`（`60.33%`）。

---

## V3 Phase 1 十二方向结果（Accuracy %，方向列归属 `V3 默认`）

> 按 SOP §6.1，方向主体列与表尾归属预注册 **`V3 默认`**；**`V3 统一最优`** 属 Phase 1 147 格点事后开发探索。USBD（KDD '26）原文仅发布 `Mutagenicity`/`NCI1` 的 `0→{1,2,3}` 背景值（详见 [SUMMARY.md §1.2](reports/SUMMARY.md#12-usbd-kdd-26-原文-0123-背景对照附表accuracy-)），12 方向主表未发表格严格填 `—`。

| 方向 | Mutagenicity Node | Mutagenicity Edge | NCI1 Node | NCI1 Edge | PROTEINS Node | PROTEINS Edge |
|---|---:|---:|---:|---:|---:|---:|
| 0→1 | 80.07 | 77.20 | 64.93 | 72.29 | 59.42 | 52.30 |
| 0→2 | 70.92 | 66.94 | 60.78 | 62.01 | 51.80 | 46.55 |
| 0→3 | 61.07 | 60.76 | 65.99 | 65.44 | 66.67 | 64.09 |
| 1→0 | 71.13 | 72.64 | 79.05 | 77.88 | 70.72 | 69.78 |
| 1→2 | 75.46 | 76.07 | 64.38 | 58.46 | 61.37 | 62.16 |
| 1→3 | 64.13 | 66.18 | 67.95 | 69.70 | 40.36 | 39.86 |
| 2→0 | 67.16 | 72.01 | 69.97 | 72.87 | 58.85 | 62.30 |
| 2→1 | 83.34 | 75.87 | 67.52 | 62.84 | 63.24 | 64.24 |
| 2→3 | 65.97 | 67.43 | 70.48 | 72.69 | 59.78 | 60.07 |
| 3→0 | 59.63 | 62.90 | 64.97 | 60.25 | 55.25 | 36.76 |
| 3→1 | 62.47 | 68.89 | 57.27 | 58.81 | 54.75 | 41.80 |
| 3→2 | 72.23 | 73.54 | 65.96 | 65.78 | 56.69 | 55.18 |
| **V3 统一最优** | **70.20** | **70.05** | **68.07** | **67.04** | **61.53** | **62.48** |
| V3 默认 | 69.47 | 70.03 | 66.60 | 66.59 | 58.24 | 54.59 |
| USBD | — | — | — | — | — | — |
| **相对 USBD** | — | — | — | — | — | — |
| **胜出方向** | — | — | — | — | — | — |

- **USBD（KDD '26）原文 `0→{1,2,3}` 背景对照**：`V3 默认` `70.69(-0.04) / 68.30(-1.47) / 63.90(+1.33) / 66.58(+3.08)`；`V3 统一最优` `70.86(+0.13) / 67.94(-1.83) / 66.27(+3.71) / 66.70(+3.20)`；`USBD 原文` `70.73 / 69.77 / 62.57 / 63.50`。
- **核心结论**：完整机制拆解（含 `ens6` Soft-BBSE 求逆分母坍塌 vs 无求逆 `rawprob_sum + bayes_logit`、`specshift_shared` 单主干梯度干扰 vs 附录未审探索 `dualenc_scalehop` 读盘探针 `67.22%` 及 `0→{1,2,3}` 4/4 胜 USBD `68.02%` vs `66.64%`，以及完全冻结编码器在 `NCI1 0→3` 上 `55.6%` AUC 的根本天花板）详见 [reports/ANALYSIS.md](reports/ANALYSIS.md)。
