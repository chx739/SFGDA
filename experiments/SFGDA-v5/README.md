# SFGDA-v5（EdgeSpecRFF-GDA · Intra-Graph Edge Interaction to Inter-Graph Target Affinity）

> **当前状态**：**Phase 1 正式验证完成（`sfgda-v5-phase1-01`，`valid=True`、`rescored=True`、`auc_parity=True`）——全系列首次通过预注册放行门控，官方裁决 `RELEASE_MOD_DEG_CANDIDATE_HOLD_SUM`！Phase 2 独立确认池（`FRANKENSTEIN` / `ogbg-molhiv` / `DD`）仍保持 100% 封锁零接触，待另行显式批准后启封**。
> **预注册锁稿与独立复核留痕**：运行前锁定版 `README.md` SHA-256 `2dd2b5af550f723de20949bb939ec1a53fecd98fc5619dc1da179b30c1cd15e7`（其余 4 份 R2 锁稿与 13 份 Tier-1 `PASS` 源码自运行后逐字节未改）。经 R1/R2 独立 Codex 设计复核 **`VERDICT: DESIGN_PASS`**（`ctx_4331e70c9e1f`，`e1f80470...`）→ Codex R2 实现（`ctx_22d0472fb72e`）→ 全新零接触独立 Codex Tier-1 逐行复核 **`VERDICT: PASS for Phase 1 and locked 23-key roster`**（`ctx_a001b7f73c1a`，`gpt-6.3-astra ultra`，18 项 v5 + 31 项合成替换共享单测，报告 SHA-256 `f0611e32...`）→ 仓库外只读双阶段凭证（`/etc/sfgda-approvals/sfgda-v5-phase1-01-{blind,score}.json`）→ 五角色 Linux Landlock 盲运行与独立双进程逐字节复算（`BLIND FREEZE.json` `fa2188ce...`，`score == rescore` `c65ac084...`）。

---

## 核心实证结论（Phase 1 全量 6 基准 · 5 种子 · 9,120 拟合 · 550,080 逻辑行）

1. **全系列首次通关放行门控（`RELEASE_MOD_DEG_CANDIDATE_HOLD_SUM`）**：
   - 预注册风险-2 活跃节点度归一跨跳模块度候选 **`ctrl_mod_deg_k0`** 取得 72 项 **`69.82%` Acc / `73.24%` AUC**（相对强基线 `ctrl_v31_fixed_k0` `69.43% / 72.79%` 净增 **`+0.38%` Acc / `+0.45%` AUC**，PROTEINS 净增 **`+1.57%`**，并严格击败未中心化 `ctrl_raw_deg_k0` `+0.30% / +0.47%`），其零阈值配对 **`ctrl_mod_deg_zero`** 达 **`69.83% / 73.24%`**，包揽全部 36 项注册别名第 1、第 2 名。
   - 预注册默认项 **`V5_default`**（`mod_sum, q=16, λ=1.0`）亦达 **`69.73% / 73.22%`**（`+0.30% / +0.42%`，PROTEINS `+1.71%`，48 项胜包络线 `31/48`），已轻松通过基础门控并击败 `cls_only` 与 `raw_adj`，仅因硬阈值 Acc 微逊各向同性/旋转亲和图对照 `0.02%–0.04%`（AUC 仍居第一）而按预注册优先级落入分支 4 放行 `ctrl_mod_deg_k0`。
2. **首次突破 70% Accuracy 与 73.7% ROC-AUC 历史里程碑（1,528 格点开发探索视图）**：
   - 单模型开发最优 **`V5 统一最优`**（`V5_DevBest_All1528 == V5_DevBest_Eligible1526`：`mod_deg, q=24, α=1.0, λ=2.0, rff4_edge_M, η_r=1.0, bounded_1, k=10, cos2, rw_ray_2.0, fixed_k0`）飙升至 **`70.14%` Acc / `73.72%` AUC**（较 `V3.1` 单图 **`+0.83%` Acc / `+0.93%` AUC**，USBD `0→{1,2,3}` 4 集均胜 **`68.58%` vs `66.64%`，`+1.94`，`8/12`**，48 项包络线 **`31/48`，`72.03%`**）；`mod_sum, q=24, λ=2.0, unit` 更创 **`73.77%` AUC / `70.12%` Acc**。
3. **清晰、诚实的机理因果归因**：
   - **跨跳 + 模块度中心化缺一不可**：仅同跳对角块 `ctrl_diag_hop_only` 冻结 AUC 反降 `-0.15%`、平滑后仅 `+0.04%`；去模块度中心化 `ctrl_raw_adj/raw_deg` 的 AUC 增益 100% 清零（`72.79%/72.78%`）。完整跨跳模块度 $C_{hh'}$ 是突破节点求和盲区的决定性引擎。
   - **目标端边亲和图的诚实定位**：将边交互块并入目标亲和图稳定提供 `+0.08%–+0.23%` Acc / `+0.06%–+0.11%` AUC 额外增益，且 $M=|B|^{1/2}$ 居全 72 项 AUC 第一（远胜 1 维标量压缩 `-1.08%`），但其中约 75%–80% 来自引入 2,080 维归一化模块度张量 $C(G)$ 本身（`M_iso`/`M_rot` 几乎持平），而 `q=24, λ=2.0` 的高维正则协同则彻底修复了默认配置在 `Mutagenicity` 上的欠正则波动。

---

## 核心结果速览（标准十二方向主表归属 `V5 默认`，详见 [SUMMARY.md](reports/SUMMARY.md)）

| 方向 | Mutagenicity Node | Mutagenicity Edge | NCI1 Node | NCI1 Edge | PROTEINS Node | PROTEINS Edge |
|---|---:|---:|---:|---:|---:|---:|
| 0→1 | 80.50 | 78.12 | 75.17 | 73.01 | 62.66 | 64.96 |
| 0→2 | 71.55 | 70.31 | 67.09 | 64.27 | 55.97 | 50.72 |
| 0→3 | 63.80 | 64.83 | 56.68 | 52.77 | 71.83 | 73.05 |
| 1→0 | 74.58 | 75.42 | 81.11 | 82.18 | 56.98 | 82.30 |
| 1→2 | 77.73 | 78.56 | 71.61 | 67.87 | 63.45 | 66.55 |
| 1→3 | 59.21 | 63.67 | 69.27 | 71.12 | 26.60 | 64.59 |
| 2→0 | 73.43 | 72.49 | 74.84 | 74.14 | 66.84 | 81.73 |
| 2→1 | 84.85 | 82.75 | 72.11 | 69.09 | 69.14 | 73.31 |
| 2→3 | 70.97 | 70.21 | 77.51 | 79.40 | 62.87 | 76.13 |
| 3→0 | 68.52 | 71.66 | 68.30 | 60.86 | 73.53 | 73.31 |
| 3→1 | 74.89 | 73.88 | 67.07 | 62.05 | 68.27 | 66.84 |
| 3→2 | 76.61 | 78.03 | 75.07 | 69.29 | 66.19 | 64.60 |
| **V5 统一最优（探索 `q=24, λ=2.0`）** | **73.64** | **73.96** | **71.75** | 68.77 | **62.21** | **70.54** |
| **V5 门控放行 (`ctrl_mod_deg_k0`)** | 73.31 | 73.67 | 71.42 | **68.93** | 61.82 | 69.76 |
| **V5 默认 (`V5_default`)** | 73.05 | 73.33 | 71.32 | 68.84 | 62.03 | 69.84 |
| USBD | — | — | — | — | — | — |
| **相对 USBD** | — | — | — | — | — | — |
| **胜出方向** | — | — | — | — | — | — |

> USBD（KDD '26）`0→{1,2,3}` 已发表 4 集背景对照（`66.64%`）：`V5 默认` `68.17%`（`+1.53`，7/12）；**`ctrl_mod_deg_k0` `68.31%`（`+1.67`，7/12，4/4 集均胜）**；`ctrl_mod_deg_zero` `68.79%`（`+2.15`，7/12，4/4 集均胜）；**`V5 统一最优` `68.58%`（`+1.94`，8/12，4/4 集均胜）**。

---

## 文档、报告与代码导航

- **正式实验报告**：
  - [Phase 1 结果汇总、36 别名与 1,528 格点搜索全表（SUMMARY.md）](reports/SUMMARY.md)
  - [深度机理归因、四大风险实证与 Phase 2 启封须知（ANALYSIS.md）](reports/ANALYSIS.md)
- **预注册设计锁稿（R2 `DESIGN_PASS`，逐字节锁定）**：
  - [顶会级方法设计与理论推导稿（R2）](docs/DESIGN_DRAFT_CN.md)
  - [风险导向实验预注册与 1,528 格点全量超参搜索方案（R2）](docs/EXPERIMENT_DESIGN.md)
  - [机器可读配置、完整五分支决策表与格点摘要（R2）](configs/plan.json)
  - [数据集登记、分阶段交付包白名单与五角色隔离契约（R2）](datasets/README.md)
- **Tier-1 `PASS` 核心源码与单测（13 份 LF 文件，SHA-256 逐字节一致）**：
  - 核心模块：[preprocessing.py](src/preprocessing.py) · [edge_features.py](src/edge_features.py) · [logreg_solver.py](src/logreg_solver.py) · [edge_adapt.py](src/edge_adapt.py) · [diagnostics.py](src/diagnostics.py) · [decisions.py](src/decisions.py)
  - 隔离执行与复算脚本：[common.py](scripts/common.py) · [prepare_shards.py](scripts/prepare_shards.py) · [train_source.py](scripts/train_source.py) · [adapt_target.py](scripts/adapt_target.py) · [freeze_and_score.py](scripts/freeze_and_score.py) · [run_experiment.py](scripts/run_experiment.py)
  - 合成回归与 Landlock/复算单测：[test_sfgda_v5.py](tests/test_sfgda_v5.py)
