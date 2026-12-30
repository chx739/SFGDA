# SFGDA

**Source-Free Graph Domain Adaptation · 无源图域适应**

本仓库研究**图级闭集分类（Graph-Level Closed-Set Binary Classification）**在源数据不可访问、目标端严格无标签（`K=0`）条件下的无源图域适应方法。全部正式实验遵循统一的[无源协议](docs/source_free_protocol.md)与[实验 SOP](docs/experiment_sop.md)：预注册设计 + 独立 Codex 逐行源码复核 `PASS` + 仓库外只读批准凭证 + Linux Landlock 角色隔离 + 联合 `BLIND FREEZE` + 独立双次逐字节复算 **`rescored=True`**。

## 研究进展总览（v1 → v5）

默认外部对比基线为 **USBD（KDD '26）**（详见[基线登记](docs/baseline.md)）。开发基准为 `Mutagenicity` / `NCI1` / `PROTEINS`（Node & Edge，12 方向）；独立确认池 **`FRANKENSTEIN`（Node/Edge）、`ogbg-molhiv`（Node/Edge）、`DD`（Node）**至今保持 **100% 封锁零接触**。

| 版本 | 核心思想与方法 | 评测范围与搜索规模 | 独立复核与复算 | 核心实证结论 | 文档与报告入口 |
|---|---|---|---|---|---|
| **[SFGDA-v1](experiments/SFGDA-v1/README.md)** | 保度 2-edge 交换恢复可识别任务相关度量 $M$ + 源端 OOF 净纠错率 $\widehat\rho$ 校准 | `Mutagenicity` N/E（5 种子）；$\rho$ 源端网格、$d\in\{4,8\}$、9 项消融 | **PASS**（44/44）· **`rescored=True`** | H1/H2 方向成立，但主方法 `50.95%/53.31%` 目标端净收益 `+0.00/+0.25` 触发止损；揭示冻结 BN + `mean`-pool 拖累与快捷势增益（`58.14%/57.44%`） | [Idea](experiments/SFGDA-v1/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v1/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v1/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v1/reports/ANALYSIS.md) |
| **[SFGDA-v1.1](experiments/SFGDA-v1.1/README.md)** | 3 层 `sum`-pool GIN 骨干 + TT-BN + 温度解耦几何 $\bar M$ + 覆盖残差门控 IM 自训练 | `Mutagenicity` N/E（5 种子）；11 变体 + $d\in\{4,8\}$ 诊断 | **PASS**（61/61）· **`rescored=True`** | 骨干升级使 `plain_source_gin` 跃至 **`70.24%/68.83%`**；证伪全量 TT-BN（`-4.30/-2.07`）与残差门控 IM（`67.35%/67.95%` 劣于纯置信门控），止损暂停 | [Idea](experiments/SFGDA-v1.1/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v1.1/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v1.1/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v1.1/reports/ANALYSIS.md) |
| **[SFGDA-v2](experiments/SFGDA-v2/README.md)** | 尺度解耦双路径 GIN（拷贝不变 + 广延）+ 先验敏感性成对下界选择器 `P3-Gate` | `Mutagenicity` N/E（5 种子）；1,001 点离散先验集、27 项对照 | **PASS**（63/63）· **`rescored=True`** | 定理 1 4× 拷贝 `0.00%` 翻转精确成立；`P3-Gate` 0/120 触发（跨 3.7× 规模凸包覆盖仅 6.7%/10%）；意外发现零增参多跳 `JK` 对照登顶 **`71.33%/70.22%`**（AUC **`78.13%/77.19%`**） | [Idea](experiments/SFGDA-v2/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v2/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v2/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v2/reports/ANALYSIS.md) |
| **[SFGDA-v2.1](experiments/SFGDA-v2.1/README.md)** | 6 基准纯净底座 6 格架构/读出尺度定标 + 232 点严格嵌套离散菜单多跳上限诊断 | `Mutagenicity`/`NCI1`/`PROTEINS` N/E（6 基准 × 3 种子）；14 模型 + 232 点离散菜单 | **PASS**（47/47）· **`rescored=True`** | 裁决 **`PATH_1_DOMAIN_HOP_TTA`**（`hop3_shared_sum` / `solo_hop_sum` 均 `6/6` 胜 `BestFrozen`）；揭示等参 `mean+sum` 6/6 胜 `plain_last_sum`、纯 `mean` 在 `NCI1`/`PROTEINS` 崩塌、膨胀 `3→0` 置零第 3 跳规律 | [Idea](experiments/SFGDA-v2.1/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v2.1/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v2.1/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v2.1/reports/ANALYSIS.md) |
| **[SFGDA-v3](experiments/SFGDA-v3/README.md)** | `SpecShift-GDA`：共享 3 层 GIN 6 头（Scale×Hop）+ 无监督谱共识 + 嵌套 OOF Soft-BBSE | 全量 6 开发基准（5 种子，2,640 拟合 + **147 格点全量超参搜索** 52,920 评测 + 8 对照） | **PASS**（27/27+7/7+1/1）· **`rescored=True`** | 门控 **`HOLD_DEV_STOP`**（`V3 默认` `64.25%` 败于 `ens6` 求逆分母坍塌与单干梯度干扰）；147 格点 `V3 统一最优` `rawprob_sum + bayes_logit` 达 **`66.56%`**（AUC **`70.49%`**）且 6/6 大降先验 MAE；读盘探针 `dualenc` 达 `67.22%`（`0→123` 4/4 胜 USBD `68.02%` vs `66.64%`），并钉死完全冻结编码器在 `NCI1 0→3` 上 `55.6%` AUC 天花板 | [Idea](experiments/SFGDA-v3/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v3/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v3/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v3/reports/ANALYSIS.md) |
| **[SFGDA-v3.1](experiments/SFGDA-v3.1/README.md)** | `SpecRFF-GDA`：零源样本多尺度多跳 RFF 图核 + 直接 0/1 跳线性均值 + 瑞利商自适应随机游走平滑（零目标反传） | 全量 6 开发基准（5 种子，360 精确凸拟合 + **109 格点闭式搜索** 40,680 评测 + 8 对照，全量耗时 `< 7m`） | **PASS**（R2 设计 + Tier-1 R3，40/40+29/29）· **`rescored=True`** | 大幅超越 `v3` 深度 GNN：**`V31 默认`** `68.82% / 72.58%`（USBD `0→{1,2,3}` **`68.52%` vs `66.64%`，`+1.87`，9/12 胜**）；注册消融 **`ctrl_rff_only_aff`** 达 **`69.22% / 72.86%`**（超标准 GIN **`+5.00/+5.00`**，USBD **`69.13%`，`+2.49`，9/12 胜**），109 格点 `V31 统一最优` 达 **`69.31% / 72.79%`**；因默认目标亲和图含 `rff_plus_lin` 在 `NCI1` 受 48%-AUC 线性通道污染判 **`HOLD_DEV_STOP`**，确认池保持 100% 封锁 | [探索纪要](experiments/SFGDA-v3.1/docs/EXPLORATION_LOG_CN.md) · [Idea](experiments/SFGDA-v3.1/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v3.1/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v3.1/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v3.1/reports/ANALYSIS.md) |
| **[SFGDA-v3.1-decomposition](experiments/SFGDA-v3.1-decomposition/README.md)** | **`HOLD`（未审开发探索）**：SpecRFF 逐跳分解传播 $b\mathbf{1}+P\ell+\sum_h P_h r_h$ vs 跨尺度置换均值 $s_{\mathrm{avg}}$ 与强单图 $P s_0$（附 `v3.1` 72/48 项精确制表） | 复用 `v3.1` 360 个冻结源模型（零重训），6 开发基准 × 双锚点（`k10c2`/`k15c1`）× 共用/独立逐跳 kNN 支撑（耗时 `159.2s`） | **`HOLD`**（用户豁免预审探索，禁作正式证据） | 双向证伪逐跳构图分解（**`STOP_HOP_DECOMP`**）：共用支撑被行归一化洗平（`\|T_h-T\|=0.0093`，`69.31%` 与单图重合），放开独立逐跳 kNN（`\|T_h-T\|=0.5940`）反降 **`-0.108% Acc / -0.125% AUC`**；确认 4 跳联合构图纯度优势与 48 项 `rff_k15` `30/48` 胜包络线，确认池保持 100% 封锁 | [设计](experiments/SFGDA-v3.1-decomposition/docs/DESIGN_PROPOSAL_CN.md) · [SUMMARY](experiments/SFGDA-v3.1-decomposition/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v3.1-decomposition/reports/ANALYSIS.md) |
| **[SFGDA-v4](experiments/SFGDA-v4/README.md)** | `CutGain-SpecRFF-GDA`：固定单图排序，单源 15 折模拟 + 最大区间收益误差 QP 学习 10 维切点决策层（80B，含带外图证据 $H_\pm$） | 全量 6 开发基准（5 种子，120 源模型 / 3,120 拟合 / 18 项变体 6,480 评测行，耗时 `16m 13s`） | **PASS**（Tier-1 R1，22+30 单测 + 142 对偶 QP）· **`rescored=True`** | 门控 **`HOLD_DEV_STOP`**：`V4_default` `68.75%`（48 项 `32/48`）相对单图 `69.31%` 退步 `-0.56%`（$R_T=13.62\%$ 触发过度移动 `98.33%`、`PROTEINS_edge` 跌 `-3.04%`，所有源内 OOF 校准基线均逊于单图且带外图特征未显独立优势）；意外证实零参数 **`ctrl_fixed_k0`**（`g` 排 + `K0`）以 **`69.43%` / 48 项 `72.04%` (`33/48`)** 夺全场第一；确认池保持 100% 封锁 | [Idea](experiments/SFGDA-v4/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v4/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v4/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v4/reports/ANALYSIS.md) |
| **[SFGDA-v5](experiments/SFGDA-v5/README.md)** | `EdgeSpecRFF-GDA`：节点求和前跨跳模块度中心化边交互矩阵 $C(G)$ + 单次凸联合学习 $B$ + 谱根 $M=\|B\|^{1/2}$ 桥接目标亲和图（主模型增 16.6 KB） | 全量 6 开发基准（5 种子，9,120 凸拟合 / 36 别名 + **1,528 格点全量源/目标搜索** 550,080 评测行，耗时 `34m 14s`） | **PASS**（R2 设计 + 零接触 Tier-1 R2，18+31 单测）· **`rescored=True`** | **全系列首次门控通过 `RELEASE_MOD_DEG_CANDIDATE_HOLD_SUM`**：活跃度归一候选 **`ctrl_mod_deg_k0`** 达 **`69.82% / 73.24%`**（`ctrl_mod_deg_zero` **`69.83% / 73.24%`**，`V5_default` `69.73% / 73.22%`，USBD `0→{1,2,3}` 4/4 集均胜）；1,528 格点单模型开发最优 `mod_deg, q=24, λ=2.0` **首次突破 70% 达 `70.14% / 73.72%`**（最高 AUC **`73.77%`**）；实证跨跳模块度为主导引擎，确认池仍保持 100% 封锁待独立审批 | [Idea](experiments/SFGDA-v5/docs/DESIGN_DRAFT_CN.md) · [设计](experiments/SFGDA-v5/docs/EXPERIMENT_DESIGN.md) · [SUMMARY](experiments/SFGDA-v5/reports/SUMMARY.md) · [ANALYSIS](experiments/SFGDA-v5/reports/ANALYSIS.md) |

完整台账见 [experiments/README.md](experiments/README.md)。

## 仓库结构与流程文档

- **协作与流程**：[项目交接](HANDOFF.md) · [协作约定](AGENTS.md) · [实验 SOP](docs/experiment_sop.md) · [无源协议](docs/source_free_protocol.md) · [基线登记](docs/baseline.md) · [会话分工](docs/agent_workflow.md) · [运维基线](docs/infra_autodl_orca.md)
- **通用读图与测评库**：[使用说明](docs/data_io.md) · [库源码](sfgda/) · [测试与复核范围](tests/README.md)（31 项共享合成单测与索引校验通过，含 TU/OGB 读取器、Landlock 隔离、盲预测交接与配对聚合评分）
- **候选数据划分（[`data/`](data/README.md)）**：仅含公开数据集的 4 域划分索引（`node_*` 按节点数、`idx_*` 按边数；不含原始图、标签或检查点）：

| 数据集 | 节点数划分 | 边数划分 | 当前阶段定位 |
|---|---|---|---|
| `Mutagenicity` | 有 | 有 | Phase 1 开发集（v1–v5 已测） |
| `NCI1` | 有 | 有 | Phase 1 开发集（v2.1–v5 已测） |
| `PROTEINS` | 有 | 有 | Phase 1 开发集（v2.1–v5 已测） |
| `FRANKENSTEIN` | 有 | 有 | **Phase 2 独立确认池（100% 封锁）** |
| `ogbg-molhiv`（`molhiv`） | 有 | 有 | **Phase 2 独立确认池（100% 封锁）** |
| `DD` | 有 | 未提供 | **Phase 2 独立确认池（100% 封锁）** |

新实验版本请从 [experiments/_template](experiments/_template/README.md) 初始化。
