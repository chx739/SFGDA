# SFGDA-v3.1 模型与数据登记（R2 修订稿）

## 1. 数据集登记、原生 `float64` 输入接口与两阶段隔离

全部划分索引来自仓库 [data/](../../../data/README.md) 并经 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json) 强校验；原始图仅由远端受信准备进程（`preparer`）读取并拆分为分离的无标签输入分片与受保护标签文件，严禁提交至 Git。受信准备进程同步核验划分内 `gid` 唯一性/越界/非空/域互斥、Node/Edge 跨划分重叠收据，以及 Phase 1 索引摘要与历史 `SFGDA-v3` 一致性。

遵循 `AGENTS.md` 公平红线：仅在获准的数据加载入口（`load_tu`/`load_ogb`）与输入模态编码（离散整数列按源训练全集词表 one-hot + OOV；连续实值属性按源训练全集总体均值/标准差 `ddof=0` 下限 $10^{-6}$ 做 z-score 标准化）处按注册模态分支；从编码起点即原生分配 `float64` 并末尾固定拼接 2 维局部度特征 $[\log(1+d_v), d_v/(1+d_v)]$，不使用边标签/边属性；下游全部骨干宽度、跳深、RFF 子带、求解目标与平滑超参在全部数据集上 100% 统一，严禁按数据集名、规模、路径或文件存在切换结构或放宽容量。每项任务的源训练子集明确为**当前源域全部样本**（无内部验证/OOF 划分）。

### Phase 1：真实开发验证与全量超参搜索集（5 种子 `0..4`，6 基准）

| 数据集全名 | 加载入口与获准字段 | 模态类型 | 划分 | 固定类别映射 `(neg, pos)` | 主指标 |
|---|---|---|---|---|---|
| `Mutagenicity` | `load_tu(..., fields=("node_labels",))` | `categorical_vocab` | `node` / `edge`（12 方向） | `(0, 1)` | Accuracy %（辅报 ROC-AUC %） |
| `NCI1` | `load_tu(..., fields=("node_labels",))` | `categorical_vocab` | `node` / `edge`（12 方向） | `(0, 1)` | Accuracy %（辅报 ROC-AUC %） |
| `PROTEINS` | `load_tu(..., fields=("node_labels",))` | `categorical_vocab` | `node` / `edge`（12 方向） | `(1, 2)` | Accuracy %（辅报 ROC-AUC %） |

### Phase 2：真实独立确认池（主控核验 Phase 1 达标并签发独立 root 专属批准凭证前 100% 封锁，5 种子 `0..4`，5 基准）

| 数据集全名 | 加载入口与获准字段 | 模态类型 | 划分 | 固定类别映射 `(neg, pos)` | 主指标 | 状态 |
|---|---|---|---|---|---|---|
| `FRANKENSTEIN` | `load_tu(..., fields=("node_attributes",))` | `continuous_zscore` | `node` / `edge`（12 方向） | 官方原始标签数值升序 `(min->0, max->1)`（解封签批前锁定，绝不从目标推断） | Accuracy % | **100% 封锁** |
| `ogbg-molhiv` | `load_ogb(...)`（多列整数 `node_attributes`） | `categorical_vocab` | `node` / `edge`（12 方向） | `(0, 1)` | **ROC-AUC %** | **100% 封锁** |
| `DD` | `load_tu(..., fields=("node_labels",))` | `categorical_vocab` | **仅 `node`**（`edge` 仓库未提供） | `(1, 2)` | Accuracy % | **100% 封锁** |

## 2. 封闭递归交付包白名单（`sfgda_v31_pkg_v1`，受信提供方零源样本协议）

导出方与导入方双向执行严格递归模式校验（拒收任何额外键、重复键、pickle/object 载荷、视图底层存储残留、非有限数值与路径/样本 ID）；训练与数值收敛收据存放于交付包之外供协调器核验。注：已学习权重、词表与聚合标量属模型参数/统计量，仅在受信提供方协议下保证零源样本交付，不宣称差分隐私或不可重构定理。

- **`specrff_main` 与 `ctrl_rff_narrow` 精确顶层键**：
  1. `schema_version`（`"sfgda_v31_pkg_v1"`）与 `model_id`；
  2. `input_spec`：标签化互斥模态（`kind`、`input_dim`、`degree_features_dim=2`；离散型仅含 `num_columns` 与各列升序唯一 `int64` `vocab_tokens`；连续型仅含 `raw_dim = input_dim - 2` 及有限 `mean`/`std` 且 `std >= 1e-6`；严禁样本数、行或 `gid`）；
  3. `encoder_spec`：精确键 `{seed, dim=128, eps_hop=0.314159265, tanh_gain=1.5, bias_scale=0.25, scales[4] (>=1e-6), med_ds[4] (>=1e-4)}`（随机投影矩阵按种子确定性再生）；
  4. `rff_spec`：精确键 `{bands, include_linear_sgc}`（仅公开常量）；
  5. `primal_w`（新拷贝拥有连续 `float64` 向量，精确字节数 `8*P`）与 `primal_b`（有限 `float64` 标量）；
  6. `config`（封闭公开常量键）与 `sha256_manifest`（覆盖除自身外全部键与数组原始字节的规范摘要）。
- **`ctrl_lin_sgc` 精确顶层键**：
  - `{schema_version, model_id, input_spec, target_encoder_spec, primal_w, primal_b, config, sha256_manifest}`；
  - 其中 `target_encoder_spec` 仅含 `{seed, dim=128, eps_hop=0.314159265, tanh_gain=1.5, bias_scale=0.25, scales[4] (>=1e-6)}`（由同源训练节点无标签确定性计算，**不含 `med_ds` 与 `rff_spec`**），**仅授权给 `ctrl_lin_sgc/rw`** 用于构造与主模型一致的非线性目标亲和图；`ctrl_lin_sgc/raw` 严禁读取 `target_encoder_spec`。
- **严禁交付内容**：任何源图、源标签、合成源图、源节点嵌入/原型中心 $C_k$、源特征矩阵 $X_S$、对偶系数 $\alpha$、源特征协方差、采样索引、RNG 内部状态、两两距离矩阵或训练收据。

## 3. 五角色隔离、盲封存与评分复算

- **五角色分离**：`preparer`（独占原始图与划分拆分）、`source_provider`（仅当前源输入与源标签）、`blind_adapter`（Linux Landlock + 低 ABI `seccomp` 实测拒读源分片、源收据、全部标签、其他模型/任务产物与评分目录，仅读取获准验签包与当前单个无标签目标分片，跨任务显式重置状态，按注册配置求解全部 109 组网格或固定对照）、`coordinator`（零标签核验全量覆盖、包摘要与零数值异常收据并生成不可覆盖的联合 `BLIND FREEZE`）、`independent_scorer`（凭独立二阶段评分批准独占读取目标标签，以全新双进程执行 `score` 与 `rescore`，仅在退出码 0、报告逐字节一致且无缺失注册指标时记录字面 `rescored=True`）。
