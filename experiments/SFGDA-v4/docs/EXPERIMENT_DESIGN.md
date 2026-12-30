# SFGDA-v4 · 实验预注册与实施方案（Learning Where to Cut a Graph Ranking）

> **版本状态**：R1 预注册锁定稿（待 Codex Tier-1 实现、合成单测与全新上下文独立逐行源码复核 `PASS`；Phase 2 独立确认池 100% 封锁）
> **方法设计依据**：[DESIGN_DRAFT_CN.md](DESIGN_DRAFT_CN.md) 与参考算法实现 [src/sfgda_v4_cut.py](../src/sfgda_v4_cut.py)（原 PAMA-GDA 历史草稿已无损归档于 [ARCHIVE_PAMA_GDA_DRAFT_CN.md](ARCHIVE_PAMA_GDA_DRAFT_CN.md)）。

---

## 1. 预检基线（§2.3 零训练空间体检结果，已核实）

基于 `SFGDA-v3.1` 官方 `rescored=True` 归档 `sfgda-v31-phase1-02`（`k=10, cos2, rw, ray_2.0`），已先行完成 [DESIGN_DRAFT_CN.md §2.3](DESIGN_DRAFT_CN.md) 的 2×2 排序/数量分解与受限切点上限核查（Phase 1 6 基准 × 12 方向 × 5 种子 = 360 迁移，未碰任何 Phase 2 数据）：

| 诊断口径 | 72 项均 Acc | 48 项(Mut+NCI1) | 24 项(PROT) | 48 项胜 15 方法包络线 (`69.91%`) | 相对 `A11` 差值 |
|---|---:|---:|---:|---:|---:|
| `A00`（冻结 `f >= 0`） | 68.41% | 71.19% | 62.86% | 29/48 (`7.25`) | `-0.90` |
| `A01`（`f` 排序取 `K1`） | 68.46% | 70.68% | 64.03% | 28/48 (`7.00`) | `-0.85` |
| `A10`（`g` 排序取 `K0`） | **69.43%** | **72.04%** | 64.22% | **33/48 (`8.25`)** | `+0.12`（48 项 `+0.60`，24 项 `-0.82`） |
| `A11`（`V3.2` 基准 `g >= 0`） | 69.31% | 71.44% | **65.05%** | 28/48 (`7.00`) | `0.00` |
| 受限天花板 $\alpha=0.10$ | 71.80% | 73.54% | 68.31% | 38/48 (`9.50`) | **`+2.49`** |
| **受限天花板 $\alpha=0.20$** | **73.11%** | **74.23%** | **70.88%** | **42/48 (`10.50`)** | **`+3.80`** |
| 受限天花板 $\alpha=0.40$ | 74.38% | 74.63% | 73.88% | 43/48 (`10.75`) | `+5.07` |
| 无约束天花板 $\alpha=1.00$ | 75.01% | 74.64% | 75.76% | 43/48 (`10.75`) | `+5.70` |

- **2×2 精确分解**：72 项 `A11 - A00 = +0.90 = d_rank(+0.94) + d_count(-0.04)`；48 项 `A11 - A00 = +0.25 = d_rank(+0.81) + d_count(-0.55)`；24 项 PROTEINS `A11 - A00 = +2.18 = d_rank(+1.19) + d_count(+0.99)`。
- **同分统计**：`233/360` 批次在 `g` 上存在同分（需按整组同分块进出，与 `sfgda_v4_cut.py` 一致）；`zero_ties_f = 0`、`zero_ties_g = 0`；`mean |K1 - K0|/n = 0.0442`。
- **§2.3 放行结论**：**空间充足（`+3.80%`、`42/48`），且固定 `K0` 与 `K1` 在不同数据集上方向相反，正式立项进入 SOP 实现与验证。**

---

## 2. 唯一主方法与固定对照矩阵

### 2.1 底层排序器与交付包（`sfgda_v4_cut_v1`）
- 底层图特征、凸逻辑回归（含保护型 Cholesky 迭代精化）与目标单图扩散严格复用 `SFGDA-v3.1` Tier-1 R3 `PASS` 规格，锁定单一目标构图配置 **`('rff_only', 10, 'cos2', 'rw', 'ray_2.0')`**，对每批目标图输出按 `gid` 升序对齐的 `(f, g, W)`。
- **主模型包 `model.bin`（`sfgda_v4_cut_v1`）**：在 `sfgda_v31_pkg_v1` 封闭白名单上仅增加 **`cut_theta`**（`float64` 一维数组，长度 `10`，精确 `80` 字节），严禁夹带任何源样本、源标签、折模型、折外预测或 `gid`。
- **对照参数包 `controls.bin`（`sfgda_v4_ctrl_v1`）**：独立于 `model.bin` 存放同源预算下各固定对照的标量/定长向量参数（见 §2.2），双向严格白名单校验，同样严禁任何源样本/行/折外预测。

### 2.2 全量对比清单（同源模型、同 15 折预算、零目标标签）

| 变体键 | 类别 | 交付额外参数 | 说明与证伪目标 |
|---|---|---|---|
| **`V4_default`** | **预注册主方法** | `cut_theta` (10D, 80B) | 全部 10 维特征（8 维分数/排名/分布 + 2 维去偏置带外图证据 $H_\pm$），式 (6) 最大区间收益误差 QP（$\alpha=0.20, \lambda=0.01$） |
| `ctrl_frozen_f` | 冻结源基线 (`F`) | 0B | 冻结源边际 $f \ge 0$（对应 $A_{00}$） |
| `ctrl_single_g` | 单图主基准 (`G`) | 0B | 单图平滑 $g \ge 0$（对应 $A_{11}$ / V3.2） |
| `ctrl_fixed_k0_stable` | 固定数量对照 | 0B | $g$ 排序取 $K_0=\sum\mathbf{1}[f\ge 0]$（按 `gid` 升序稳定破同分，对应 $A_{10}$） |
| `ctrl_fixed_k0_grouped` | 固定数量同分块对照 | 0B | $g$ 排序上在合法整同分块切点中取距 $K_0$ 最近者（平局取距 $K_1$ 更近、再取较小者） |
| `ctrl_oof_threshold` | 源折外单阈值 | $\tau^\star$ (8B) | 合并 15 折 `g_e`，按批次等权最大化 OOF Acc 的单一阈值 $\tau^\star$，预测 $g \ge \tau^\star$ |
| `ctrl_platt` | 正斜率 Platt 校准 | $(a,b)$ (16B) | 15 折批次等权拟合 $\min_{a\ge 10^{-6}, b} \frac{1}{M_E}\sum_e \frac{1}{n_e}\sum_i \log(1+e^{(1-2y_i)(ag_i+b)}) + 10^{-4}(a-1)^2 + 10^{-4}b^2$，预测 $ag+b \ge 0$ |
| `ctrl_isotonic` | 单调回归 (PAVA) | 压缩折线节点 | 15 折批次等权加权 PAVA 拟合单调概率 $\hat p(g)$，预测 $\hat p(g) \ge 0.5$，另报压缩字节体积 |
| `ctrl_pointwise_lr` | 逐点逻辑回归 | $(w_{\rm pt}, b_{\rm pt})$ (88B) | 15 折批次等权以 $p_i$ 拼 2 维节点全邻域正负证据（不含排带排除）拟合 L2-BCE（$\lambda=0.01$），沿 $g$ 在 $\alpha=0.20$ 内搜最大化 $\frac{\delta_k}{n}\sum_{i\in B_k}(2\hat p_i-1)$ 的合法切点 |
| `ctrl_nograph` | 无图收益头 | `theta` (80B, 末2维=0) | `fit(episodes, graph=False)`，检验图特征 $H_\pm$ 是否带来额外增益 |
| `ctrl_with_internal` | 不排除组内邻居 | `theta` (80B) | 式 (3) 将 $j \notin B_k$ 改为全部邻居 $j$（保留 $C=T-U$ 与式 (6)），检验排除组内支持是否有效 |
| `ctrl_mse` | 同特征均方误差 | `theta` (80B) | 同 10 维特征与 15 折，目标改为 $\frac{1}{M_E}\sum_e \frac{1}{|\mathcal K_e|}\sum_{k\in\mathcal K_e} (r_e(k)/\alpha)^2 + \lambda\|\theta\|_2^2$ |
| `ctrl_random_only` | 仅随机五折（等预算） | `theta` (80B) | 3 组独立随机 5 折（15 个 episode，`PCG64` 种子偏移 `4201/4202/4203`），零结构留出，检验节点数/平均度留出的因果作用 |
| `ctrl_perm_graph` | 图关系置换对照 | `theta` (80B) | 保持 $(f, g)$ 固定，按度数分桶（每桶至多 16 图）内随机置换决策层所见邻接顶点顺序（源训练与目标推理同规则，确定性 `PCG64(seed*10007+7701)`） |
| `sens_alpha_0.10` / `0.40` | 开发敏感性探索 | `theta` (80B) | 单因素改 $\alpha \in \{0.10, 0.40\}$（复用同 15 折模型，不参与正式放行） |
| `sens_ridge_0.001` / `0.1` | 开发敏感性探索 | `theta` (80B) | 单因素改 $\lambda \in \{0.001, 0.1\}$（复用同 15 折模型，不参与正式放行） |

### 2.3 凸 QP 数值稳健性规范（对应 `src/sfgda_v4_cut.py`）
- 保持式 (6) 严格凸二次规划数学定义与 $10^{-8}$ 约束容差完全不变；
- 为避免 Fortran `SLSQP` 在真实数据上因不可行起点或线搜索精度误报失败：
  1. 每轮加入新违反约束后，先将可行松弛变量抬升至 $z_{d+e} \leftarrow \max(z_{d+e}, r_e(i)-r_e(j))$ 形成严格可行热启动；
  2. 若 `SLSQP` 返回失败或违反约束 $>10^{-8}$，确定性回退至该强凸 QP 的精确光滑对偶求解器（`L-BFGS-B` 求解对偶非负盒约束问题，直接解析还原原解 $z = \frac{1}{2} W^{-1} M^\top \nu$ 并做原问题约束与 KKT 校验 $\le 10^{-8}$）；任一求解分支仍不满足可行性或非有限时严格 fail-closed 报错，严禁静默返回零向量。

---

## 3. 预算、隔离、评分与 Phase 1 放行门控

- **Phase 1 覆盖与预算**：`Mutagenicity`、`NCI1`、`PROTEINS` × (`Node`, `Edge`) × 12 方向 × 5 种子（`0..4`）= `6` 基准、`120` 源-种子单元、`360` 盲迁移；每单元 `1` 次全源拟合 + 至多 `15` 次结构/随机折拟合 + `10` 次 `ctrl_random_only` 额外随机折拟合 = 至多 `26` 次基础凸拟合（Phase 1 合计至多 `3,120` 次轻量凸拟合），目标侧 `360` 次盲推理产出全部 `18` 个注册变体（`6,480` 条逻辑评测行）。
- **五角色 Linux Landlock 隔离与盲封存复算**：严格沿用 `SFGDA-v3.1` 的 `preparer` / `source_provider` / `blind_adapter` / `coordinator` / `independent_scorer` 五角色模型、仓库外只读 `root:root 0444` 两阶段批准凭证、`BLIND FREEZE.json` 只读封存，以及独立双进程 `score` / `rescore` 逐字节一致 `rescored=True`。
- **输出与评分合同（§3.8）**：
  - 盲适配输出 `ids`、`names`、`hard`（`bool`）、`scores`（`float64`，所有切点变体严格等于不变的 $g$，`ctrl_frozen_f` 等于 $f$）、`k_base`、`k_sel`、`pred_gain` 及只读机制诊断（10 维特征 RMS、同分块数、候选数、跳折原因与折/全源边际尺度比）；
  - 独立评分器严格用 `hard` 计 Accuracy（精确 `Fraction`），用 `scores` 计 ROC-AUC，并强制断言 `V4_default` 与 `ctrl_single_g` 在全部 360 次迁移上的 ROC-AUC 逐任务完全一致；封存后同步输出 2×2 分解、四档受限/无约束切点天花板、收益兑现比 $\overline D/\overline D^\star$、切点移动率、改对率/误改率、候选内遗憾与乐观偏差 $\widehat D(\widehat k)-D(\widehat k)$。
- **Phase 1 放行门控（全部使用精确有理数 `Fraction`）**：
  - 必须满足 `valid == True`（含 `rescored == True`、零数值失败、AUC 恒等通过）；
  - `g_beat_single_g`：`V4_default` 72 项均 Acc 相对 `ctrl_single_g` 提升 $\ge +0.25\%$（`25/10000`）；
  - `g_beat_simple_controls`：`V4_default` 72 项均 Acc 严格高于全部 5 项简单对照（`ctrl_fixed_k0_stable`、`ctrl_fixed_k0_grouped`、`ctrl_oof_threshold`、`ctrl_platt`、`ctrl_isotonic`）；
  - `g_beat_nograph`：`V4_default` 72 项均 Acc 严格高于 `ctrl_nograph`；
  - 裁决规则：前两项通过且 `g_beat_nograph=true` → **`RELEASE_V4_FULL_TO_PHASE2`**；前两项通过但 `g_beat_nograph=false`（或 `ctrl_nograph` 同时满足前两项且不低于 `V4_default`）→ **`RELEASE_NOGRAPH_CANDIDATE_HOLD_FULL`**；否则 → **`HOLD_DEV_STOP`**。
  - **Phase 2 独立确认池（`FRANKENSTEIN` N/E、`ogbg-molhiv` N/E、`DD` N）在 Phase 1 完成且另行获批前保持 100% 封锁零接触。**
