# SFGDA-v3.1 实验预注册设计（R2 修订稿）

**状态**：`R2` 修订稿已闭合 R1 独立 Codex 审阅全部阻断项 B1–B6，待全新上下文独立 Codex（`gpt-6.3-astra ultra`）复核并锁定；全部正式科学实验仅在真实数据集执行（Phase 1 真实开发验证 6 基准；仅在 Phase 1 达标、主控独立核验完整性并签发独立 root 专属确认批准凭证后，才解封执行 Phase 2 独立确认池 5 基准；当前 Phase 2 确认池仍保持 **100% 封锁**）。

本预注册严格对应 [DESIGN_DRAFT_CN.md](DESIGN_DRAFT_CN.md)（`SpecRFF-GDA`，R2）、[configs/plan.json](../configs/plan.json) 与前置探索记录 [EXPLORATION_LOG_CN.md](EXPLORATION_LOG_CN.md)，属**受信提供方协议下的严格零源样本/零源节点嵌入（Exemplar-Free, `K=0`）、零目标反向传播图级闭集无源域适应**。遵循用户明确指令，本次正式实验不重复训练 100 轮深度 GNN，历史同划分深度 GNN 锚点在核验划分摘要一致后引用已封存的 `SFGDA-v3` 官方 `rescored=True` 正式运行 `sfgda-v3-phase1-01`（`report.json` SHA-256 `60d44964b4aa3c8b1c53b423c6f0292c0229e885c1ff8c5cbf414a3a10e61663`、`summary.json` SHA-256 `022637fe5ad373d6221a1ef2cead8826178110d449a642cb76fdb337ae2b6924`、`analysis.json` SHA-256 `20a549147e199b096f7de4cda8e66aa710fcf7afc0836647bbec1cb575248b49`），默认外部背景对照采用 **USBD（KDD '26）**原文已发表 `0→{1,2,3}` 单元格（独立 `K=20` 合成基轨道）。

---

## 1. 核心科学问题与可证伪假设

**核心问题**：在受信提供方零源样本交付协议与 $K=0$ 零目标反向传播条件下，统一多尺度多跳随机傅里叶图核 + 直接 0/1 跳线性均值特征（`SpecRFF-GDA`）配合目标端无标签瑞利商自适应随机游走拉普拉斯平滑 $(I + \hat{\gamma}_{\text{Ray}} L_{\text{rw}})^{-1} s_0$，能否在单一无分流架构下跨离散图与高维连续图稳定超越冻结源基线、对称归一化平滑、纯线性基线以及历史深度 GNN 描述性参考线，并在冷封存确认池上实现零调参组均值正迁移？

**科学假设**：
- **H1（目标端流形平滑增益）**：`V31 默认` 在 Phase 1 6 基准上相对自身冻结源端 `ctrl_frozen_specrff` 实现 6/6 基准 ROC-AUC 严格正增益（$\Delta\text{AUC} > 0$）以及显著的 6 基准平均 Accuracy 与平均 ROC-AUC 提升（区分 6/6 AUC 胜出与 6/6 Acc 胜出）；
- **H2（精确常数零空间与自适应效应）**：`V31 默认` 在 6 基准均值上优于同亲和图对称归一化 `ctrl_sym_laplacian`；同时以 `ctrl_fixed_gamma1` vs `ctrl_sym_laplacian` 隔离算子效应，以 `V31 默认` vs `ctrl_fixed_gamma1` 描述性检验自适应 $\hat{\gamma}_{\text{Ray}}$（不作放行硬门控）；
- **H3（超越纯线性与跨越历史深度 GNN 参考线）**：`V31 默认` 在 6/6 基准双指标上显著超越同跑 `ctrl_lin_sgc/raw` 与 `ctrl_lin_sgc/rw`，并跨越历史 `SFGDA-v3 rescored=True` 冻结锚点绝对阈值（相对 `plain_jk_mean_sum` 均 Acc $+1.50$ pp、相对 `dualenc_scalehop_raw` 均 AUC $+1.00$ pp；属无显著性检验的描述性阈值）；
- **H4（跨模态冷确认池组均值泛化）**：经主控独立核验签批开启 Phase 2 后，`V31 默认` 在 3 个 TU 确认基准组均值（Accuracy）与 2 个 OGB 确认基准组均值（ROC-AUC）上零调参严格超越锁定对照；报告同步单独列示 `FRANKENSTEIN` N/E 两个连续模态基准及 `ctrl_rff_narrow` 打包对比明细。

---

## 2. 数据集登记、原生 `float64` 接口与两阶段隔离

- **源训练子集与划分校验**：每项任务 $(s \to t,\, s \ne t \in \{0,1,2,3\})$ 的源训练子集明确为**当前源域全部样本**（无内部验证/OOF 划分、无目标相关决策）。受信准备者核验 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json)、划分内 `gid` 唯一性/越界/非空/域互斥、跨 Node/Edge 重叠审计收据及与 `SFGDA-v3` 划分摘要一致性，并将无标签输入分片与受保护标签文件物理拆分。
- **Phase 1（真实开发验证与全量超参搜索集，5 种子 `0..4`，6 基准）**：
  1. `Mutagenicity`（`node` / `edge`，`node_labels`，`(0, 1)`，Accuracy % / ROC-AUC %）
  2. `NCI1`（`node` / `edge`，`node_labels`，`(0, 1)`，Accuracy % / ROC-AUC %）
  3. `PROTEINS`（`node` / `edge`，`node_labels`，`(1, 2)`，Accuracy % / ROC-AUC %）
- **Phase 2（真实独立确认池，主控核验签批前 100% 封锁，5 种子 `0..4`，5 基准）**：
  1. `FRANKENSTEIN`（`node` / `edge`，连续 `node_attributes`，官方原始标签数值升序 `(min->0, max->1)` 于解封签批时锁定，Accuracy %）
  2. `ogbg-molhiv`（`node` / `edge`，多列整数 `node_attributes`，`(0, 1)`，主指标 **ROC-AUC %**）
  3. `DD`（**仅 `node`**，`node_labels`，`(1, 2)`，Accuracy %；`DD edge` 仓库未提供，显式标 `unavailable`）
- **统一原生 `float64` 输入接口**：仅在获准数据加载与模态编码（离散源词表 one-hot + OOV vs 连续源总体均值/标准差 `ddof=0` 下限 $10^{-6}$）处按注册模态分支；从编码起点即直接分配 `float64` 并末尾固定拼接 2 维局部度特征 $[\log(1+d_v), d_v/(1+d_v)]$，不使用边标签/边属性；下游全数据集架构与超参 100% 统一。

---

## 3. 源端纯参数交付、无抵消修正牛顿与五角色隔离

- **3 个训练源模型（每源-种子 3 次凸拟合，零 100 轮深度 GNN 训练）**：
  1. `specrff_main`：4 跳三尺度 RFF `[(0.15,512),(0.50,256),(1.50,256)]` + 直接 0/1 跳线性均值（活跃参数 `4,097 + 2F`）；
  2. `ctrl_rff_narrow`：4 跳单窄尺度 RFF `[(0.15,1024)]`（活跃参数 `4,097`；同时移除多尺度与直接线性通道的打包对照）；
  3. `ctrl_lin_sgc`：仅直接 0/1 跳线性均值（活跃参数 `1 + 2F`；`/raw` 禁用目标编码器，`/rw` 经获准的最小 `target_encoder_spec` 使用与主模型一致的非线性目标亲和图）。
- **确定性流、全局 RMS 与精确中点中位数**：固定 CPU `numpy.random.Generator(PCG64(seed))` 与固定行优先抽取顺序（编码器 `seed*10007+101`、源 RFF `seed*10007+202+37*k`、目标亲和 RFF `seed*10007+505+37*k` 总宽 `512` 系数 $\sqrt{2/512}$）；4 个源 RMS 由全源节点流式全局平方和精确开方（严禁分块 RMS 取均值）；距离中位数按全局 `(gid, local_node_idx)` 升序等距 512 节点在严格正平方距离 $> 10^{-8}$ 上取常规中点中位数（`numpy.median`）再开方取下限 $10^{-4}$（空集回退 `1.0`）。
- **无抵消修正牛顿与严格失败合同**：求解 $\lambda_{\text{reg}}=1.0$、截距无惩罚 L2 逻辑回归，统一曲率地板 $s_i = \max(h_i, 10^{-14})$，目标与停止梯度保持精确未截断。$P \le N_S$ 用直接 $(P+1)\times(P+1)$ Cholesky，$P > N_S$ 用无抵消 $t$-公式 Woodbury（$t = r\oslash a - B w$、$q = L_M^{-1} a$、$\Delta b = q^\top(L_M^{-1}t)/(q^\top q)$、$\Delta w = w + \lambda^{-1} B^\top L_M^{-\top}(L_M^{-1}t - q\Delta b)$），配合稳定对数损失差 Armijo 线搜索（31 次试探 $j=0..30$）、块残差 $\le 10^{-6}$ 与严格下降校验。**单一闭环阈值**：仅当精确梯度残差 $\le 10^{-10}$（含第 100 步更新后复核）且全有限时成功，否则失败闭环中止。
- **封闭递归白名单 `sfgda_v31_pkg_v1` 与五角色隔离**：`specrff_main`/`ctrl_rff_narrow` 仅含 `{schema_version, model_id, input_spec, encoder_spec, rff_spec, primal_w, primal_b, config, sha256_manifest}`；`ctrl_lin_sgc` 仅含 `{schema_version, model_id, input_spec, target_encoder_spec, primal_w, primal_b, config, sha256_manifest}`。训练收据置于包外。目标适配在 Linux Landlock（低 ABI 辅以 `seccomp`）下拒读源分片、源收据、全部标签与评分目录；`L_rw = J - D_+^{-1} W_T` 与 `L_sym = J - C W_T C` 均保持孤立点 $f_i = s_{0,i}$，$\rho=0$ 保护仅限 `ray_*` 规则（固定 $\gamma > 0$ 含 `sym/1.0` 在非空 $W_T$ 下原样执行），稀疏 PPR 单一闭环阈值 $r_{\text{ppr}} \le 10^{-12}$（上限 500 步），经无标签协调器联合 `BLIND FREEZE` 与独立双进程 `score`/`rescore` 校验 `rescored=True`。
- **分块内存与预检**：无稠密节点邻接与稠密 $N_T\times N_T$ 亲和矩阵；节点/图块（$\le 2,048$ 图且 $\le 32,768$ 节点）与相似矩阵行块（$\le 2,048 \times N_T$）确定性流式执行；重任务并发数经 CPU 合成最坏形状分析与获准远端预检后绑定入批准凭证，不作未验证耗时承诺。

---

## 4. 全量目标端闭式搜索（109 组）与逻辑评测规模

- **109 组精确去重五元组 `(affinity_mode, knn, sim_pow, laplacian, gamma_rule)`**（仅在 `specrff_main` 上运行，规范排序紧凑 JSON SHA-256 `3d818aab1fdf09c621b9d9bef4d99fddec9321fa3768fefc4e549a62536573b1`，额外拟合 = 0）：
  - `1` 组冻结零适配：`("none", 0, "none", "none", "0.0")`（即 `ctrl_frozen_specrff`）；
  - `108` 组平滑配置：`{"rff_only", "rff_plus_lin"} × {10, 15, 25} × {"cos1", "cos2"} × (rw × {"0.25","0.5","1.0","2.0","4.0","ray_1.0","ray_2.0","ray_3.0"} ∪ sym × {"1.0"})`。
- **预注册主配置（`V31 默认`）**：`("rff_plus_lin", 15, "cos1", "rw", "ray_2.0")`。
- **事后统一最优（`V31 统一最优` / `V31_DevBest`）**：仅在 `valid == True` 时以精确有理数 `Fraction` 选 `min(grid_109, key=(-six_mean_acc, -six_mean_auc, typed_tuple))`（ASCII 字节升序保留 `".0"`，整数槽升序），标注为事后开发探索。
- **总拟合与逻辑评测规模**：Phase 1 为 `360` 次凸拟合与 `39,240 + 1,440 = 40,680` 条逻辑评测；Phase 2 为 `300` 次凸拟合与 `300 × 9 = 2,700` 条逻辑评测（含 9 个锁定变体，别名重合校验一致且不补替补）。

---

## 5. 唯一可执行放行门控、确认授权链与汇报规范

- **Phase 1 → Phase 2 放行门控**（全部归属 `V31 默认`，精确有理数 `Fraction` 比较，须先满足完整 `valid == True` 含 `rescored=True`、零数值失败与零缺失指标；4 项全真输出 `RELEASE_TO_PHASE2`，有效但未过输出 `HOLD_DEV_STOP`，无效输出 `INVALID_RUN_BLOCKED`）：
  1. `g_beat_frozen_rff`：对 `ctrl_frozen_specrff` 满足 $\mu\Delta\text{Acc} \ge 5/1000$、$\mu\Delta\text{AUC} \ge 10/1000$ 且 **6/6 基准 $\Delta\text{AUC} > 0$**（严格正增益）；
  2. `g_beat_linear_ctrl`：对 `ctrl_lin_sgc/raw` 与 `ctrl_lin_sgc/rw` 各自满足 $\mu\Delta\text{Acc} \ge 30/1000$、$\mu\Delta\text{AUC} \ge 30/1000$ 且 **6/6 基准 $\Delta\text{Acc} > 0$ 与 $\Delta\text{AUC} > 0$**；
  3. `g_beat_sym_laplacian`：对 `ctrl_sym_laplacian` 满足 $\mu\Delta\text{Acc} \ge 0$ 且 **$\mu\Delta\text{AUC} > 0$**（严格正增益）；
  4. `g_clear_v3_gnn_bar`：6 基准均值 `Acc >= 6783/10000` 且 `AUC >= 7196/10000`。
- **Phase 2 独立核验续跑与结构化确认判据**：按用户已授予的达标自动续跑授权，仅在主控独立核验 Phase 1 全部完整摘要、4/4 真谓词、`rescored=True`、`V31_DevBest` 成员资格并锁定官方 `FRANKENSTEIN` 类别码，且在运行者不可写的 root 专属目录签发独立 Phase 2 批准凭证后方可执行（完成后另行盲封存与评分签批）。确认成败判据（`valid == True` 下归属 `V31 默认`，精确分数严格 `>`，全真输出 `CONFIRMED`，否则 `NOT_CONFIRMED`，无效或指标缺失输出 `HOLD_CONFIRM`）：
  1. TU 确认组 `{FRANKENSTEIN_node, FRANKENSTEIN_edge, DD_node}` **跨基准均值 Accuracy** 严格高于 `ctrl_frozen_specrff`、`ctrl_rff_narrow/rw` 与 `ctrl_lin_sgc/rw`；
  2. OGB 确认组 `{ogbg-molhiv_node, ogbg-molhiv_edge}` **跨基准均值 ROC-AUC** 严格高于 `ctrl_frozen_specrff` 与 `ctrl_lin_sgc/rw`。
- **结果展示格式**：严格遵循 [SOP §5](../../../docs/experiment_sop.md#5-后审与报告) 与 `AGENTS.md` 十二方向 × 多数据集总表模板，表尾依次列 `V31 统一最优`、`V31 默认`、`USBD`、`相对 USBD`、`胜出方向`（未发表单元格严格留 `—`，USBD `0→{1,2,3}` 原文背景按每列 `x/3` 单独呈现，历史 `SFGDA-v3` GNN 锚点与 TU/OGB 协议分表展示，绝不跨协议混算）。
