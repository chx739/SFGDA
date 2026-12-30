# SFGDA-v4 数据集与交付包白名单登记

## 1. 数据集登记与两阶段隔离

全部划分索引复用仓库 [data/](../../../data/README.md) 并经 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json) 强校验；仅由远端受信 `preparer` 读取原始图并拆分为独立无标签分片 `shards/{0..3}.npz` 与受保护标签 `labels/{0..3}.npz`。跨数据集统一骨干宽度（`DIM=128`、4 跳、3 频带 RFF）、统一单图目标扩散（`rff_only, k=10, cos2, rw, ray_2.0`）与统一 10 维切点决策层，严禁按数据集名、图规模或路径切换任何结构或超参。

### Phase 1：开发验证集（5 种子 `0..4`，6 基准，72 有向任务）
- `Mutagenicity`（`node` / `edge`，`node_labels`，`categorical_vocab`，`(0, 1)`，主指标 Accuracy %）
- `NCI1`（`node` / `edge`，`node_labels`，`categorical_vocab`，`(0, 1)`，主指标 Accuracy %）
- `PROTEINS`（`node` / `edge`，`node_labels`，`categorical_vocab`，`(1, 2)`，主指标 Accuracy %）

### Phase 2：独立确认池（**100% 封锁**，未获 Phase 1 核验与独立二阶段审批绝不触碰）
- `FRANKENSTEIN`（`node` / `edge`，`node_attributes`，`continuous_zscore`，官方升序标签编码，主指标 Accuracy %）
- `ogbg-molhiv`（`node` / `edge`，`load_ogb`，`categorical_vocab`，`(0, 1)`，主指标 ROC-AUC %）
- `DD`（仅 `node`，`node_labels`，`categorical_vocab`，`(1, 2)`，主指标 Accuracy %）

## 2. 封闭交付包白名单（零源样本、零原型、零折外预测）

- **主模型包 `model.bin`（`sfgda_v4_cut_v1`）**：
  - 精确顶层键：`schema_version`、`model_id`、`input_spec`、`encoder_spec`、`rff_spec`、`primal_w`、`primal_b`、**`cut_theta`**（`float64`, shape `(10,)`, 80 字节）、`config`、`sha256_manifest`。
  - 导出方与导入方双向严格校验，拒收任何额外键、重复键、pickle/object 载荷、非连续数组视图或非有限数值。
- **对照参数包 `controls.bin`（`sfgda_v4_ctrl_v1`）**：
  - 仅包含已登记同预算对照的标量/定长向量参数（`oof_threshold` 1 标量、`platt` 2 标量、`isotonic` 压缩折线节点、`pointwise_lr` 10+1 标量、以及各消融/敏感性 10 维 `theta` 向量）与 `sha256_manifest`。
- **严禁交付**：任何源图、源标签、源节点嵌入、合成源图、源类别比例、折模型、折外预测或 `gid` 列表。

## 3. 五角色隔离与独立双次复算
- 严格区分 `preparer`、`source_provider`、`blind_adapter`、`coordinator`、`independent_scorer` 五类权限；
- Linux Landlock 实测拒读所有禁止路径（标签、他域分片、源收据、评分目录）；
- 先生成只读 `0o444` 的联合 `BLIND FREEZE.json`，再由独立二阶段批准触发全新双进程 `score` / `rescore` 逐字节一致校验 `rescored=True`。
