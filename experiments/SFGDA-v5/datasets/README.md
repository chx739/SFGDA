# SFGDA-v5 数据集、分阶段交付包白名单与五角色隔离登记（R2）

## 1. 数据集登记与两阶段隔离

全部划分索引复用仓库 [data/](../../../data/README.md) 并经 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json) 强校验；仅由远端受信 `preparer` 读取原始图并拆分为无标签分片 `shards/{0..3}.npz` 与受保护标签 `labels/{0..3}.npz`。跨全部数据集统一骨干宽度（`DIM=128`、4 跳、3 频带源 RFF、2 频带目标 RFF）、统一嵌套 `int64` Rademacher 投影流与统一边交互谱桥接公式，严禁按数据集名称、特征类型、图规模或路径切换任何架构或超参；预处理词表/均值方差严格仅在当前源域拟合（未知目标类别映至源 `UNK`）。

### Phase 1：开发验证与全量超参搜索集（5 种子 `0..4`，6 基准，72 有向任务）
- `Mutagenicity`（`node` / `edge`，`node_labels`，`categorical_vocab`，`(0, 1)`，主指标 Accuracy %）
- `NCI1`（`node` / `edge`，`node_labels`，`categorical_vocab`，`(0, 1)`，主指标 Accuracy %）
- `PROTEINS`（`node` / `edge`，`node_labels`，`categorical_vocab`，`(1, 2)`，主指标 Accuracy %）
- **Phase 1 专属范围**：仅在 Phase 1 上拟合全部 **`76`** 个源模型（主模型 + `75` 个开发消融/源网格模型）并评测/封存全部 **`1,528`** 项规范配置（`802` 连续轨）。

### Phase 2：独立确认池（**100% 封锁**，未获 Phase 1 核验与绑定 Phase 1 `summary.json` 摘要的独立二阶段批准绝不触碰）
- `FRANKENSTEIN`（`node` / `edge`，`node_attributes`，`continuous_zscore`，官方升序标签编码并在二阶段批准前钉死，主指标 Accuracy %）
- `ogbg-molhiv`（`node` / `edge`，`load_ogb`，`categorical_vocab`，`(0, 1)`，主指标 ROC-AUC %）
- `DD`（仅 `node`，`node_labels`，`categorical_vocab`，`(1, 2)`，主指标 Accuracy %）
- **Phase 2 专属范围**：获独立二阶段批准后，仅在各确认集源域上**重新拟合 `5` 个精简确认源模型**（`none`, `mod_sum`, `mod_sum_diag`, `mod_deg`, `raw_sum`）并评测/封存 `configs/plan.json` 锁定的 **`23` 项确认对照**（加上如在打开确认池前另行预注册并获批的至多 1 项来自 `1,526` 单模型可晋升子集的探索候选）。严禁在确认池运行 1,528 格点搜索，严禁晋升双模型诊断项 `ctrl_edge_aff_only`。

## 2. 封闭交付包白名单（`sfgda_v5_edge_v1` · 零源样本）

- **主模型包 `model.bin`（与消融/网格模型文件严格物理隔离）**：
  - 精确 11 个顶层键：`schema_version`（`"sfgda_v5_edge_v1"`）、`model_key`（4 元源配置键，由外部批准清单绑定 `source_unit` 与 `seed`）、`input_spec`、`encoder_spec`、`rff_spec`、`edge_spec`（精确 5 字段 `edge_mode`, `sketch_q`, `alpha_mult`, `l2_reg`, `alpha_effective`）、`primal_w`（连续有限 `<f8`，长 `4096 + 2F`）、`primal_b`（有限 `float64` 标量）、**`edge_svec_B`**（连续有限 `<f8`，长 `0 / 528 / 2080 / 4656`，主方法 `q=16` 为 `2080` 即 `16,640` B）、`config`、`sha256_manifest`。
  - 规范二进制帧：`canonical_ascii_json(meta) + b'\n' + primal_w.tobytes('<f8') + edge_svec_B.tobytes('<f8')`；`sha256_manifest` 覆盖除自身外全部字段与二进制权重体。导出方与导入方双向严格校验，拒收额外键、重复键、pickle/object 载荷、非连续视图、越界常数或非有限数值；$R_h^{\max}$ 与 $Q$ 均由 `seed` 确定性派生，占 `0` B 交付空间。
- **双模型诊断依赖边界（仅 Phase 1）**：`ctrl_edge_aff_only_{k0,zero}` 分别加载同源/同种子且经 `input_spec`/`encoder_spec` 一致性核验的独立白名单包 `base_v31` 与 `M_main`，严禁混包或污染主包 `model.bin`。
- **严禁交付**：任何源图、源标签、源节点嵌入、合成源图、源类别比例、源图样本统计表、折模型或 `gid` 列表。

## 3. 五角色隔离、分阶段盲封存与双进程复算
- 严格区分 `preparer`、`source_provider`、`blind_adapter`、`coordinator`、`independent_scorer` 五类权限（明确区分目标零标签 `K=0` 与源模型预测正例数 $K_0$）；
- Linux Landlock 按角色实测拒读所有禁止路径（标签、他域分片、源收据、评分目录）；
- 先生成只读 `0o444` 的联合 `BLIND FREEZE.json`（Phase 1 钉死 `1,528` 键与 `802` 轨；Phase 2 仅钉死当次获批的确认池清单，均哈希有序 `gids`、键-轨映射、形状、连续分数、`packbits` 位序与填充及模型包摘要），再由独立二阶段批准触发双进程全新 `score` / `rescore` 零退出且逐字节一致后方可标记 `rescored=True`。
