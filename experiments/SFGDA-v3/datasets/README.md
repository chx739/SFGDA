# SFGDA-v3 模型与数据登记（R3 定稿）

## 1. 数据集登记、统一输入接口与两阶段隔离

全部划分索引来自仓库 [data/](../../../data/README.md) 并经 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json) 强校验；原始图仅由远端受信准备进程读取，严禁提交至 Git。全部数据集共享统一输入接口（离散整数列按训练子集词表 one-hot + OOV；连续实值属性按训练子集均值/标准差标准化；末尾固定拼接 2 维局部度特征），严禁按数据集名/规模/类别含义切换骨干结构。

### Phase 1：开发与全量超参搜索集（5 种子 `0..4`，6 基准）

| 数据集全名 | 加载入口与获准字段 | 划分 | 固定类别映射 `(neg, pos)` | 主指标 |
|---|---|---|---|---|
| `Mutagenicity` | `load_tu(..., fields=("node_labels",))` | `node` / `edge`（12 方向） | `(0, 1)` | Accuracy %（辅报 ROC-AUC %） |
| `NCI1` | `load_tu(..., fields=("node_labels",))` | `node` / `edge`（12 方向） | `(0, 1)` | Accuracy %（辅报 ROC-AUC %） |
| `PROTEINS` | `load_tu(..., fields=("node_labels",))` | `node` / `edge`（12 方向） | `(1, 2)` | Accuracy %（辅报 ROC-AUC %） |

### Phase 2：独立确认池（Phase 1 门控通过前 100% 封锁，5 种子 `0..4`，5 基准）

| 数据集全名 | 加载入口与获准字段 | 划分 | 固定类别映射 `(neg, pos)` | 主指标 | 状态 |
|---|---|---|---|---|---|
| `FRANKENSTEIN` | `load_tu(..., fields=("node_attributes",))`（连续属性） | `node` / `edge`（12 方向） | 官方原始标签数值升序 `(min->0, max->1)`（解封前锁死） | Accuracy % | **100% 封锁** |
| `ogbg-molhiv` | `load_ogb(...)`（多列整数 `node_attributes`） | `node` / `edge`（12 方向） | `(0, 1)` | **ROC-AUC %** | **100% 封锁** |
| `DD` | `load_tu(..., fields=("node_labels",))` | **仅 `node`**（`edge` 仓库未提供） | `(1, 2)` | Accuracy % | **100% 封锁** |

## 2. 源模型交付包清单（严格按模型白名单校验）

- **`specshift_shared`（Phase 1）允许交付字段**：
  1. `model_state_dict`：冻结模型参数与全源 `float64` `GraphBN` 总体矩；
  2. `input_spec`：输入维度、各离散列源词表 `vocab_tokens` 或连续属性源端 `(mean, std)`（不含样本与频次）；
  3. `calibration_descriptor`：仅含 **15 个严格嵌套 5 折 OOF-CV 聚合标量**（`pi_s` 1 个、`oof_head_rms` 6 个、`ens6`/`sum3` 各自 `beta_u, b_u, mu_s0, mu_s1` 共 8 个，全在 147 网格消费）；
  4. `config`、`sha256_manifest`。
- **`dualenc_scalehop`（Phase 1）允许交付字段**：同上，但 `calibration_descriptor` 仅交付 **11 个有效标量**（`pi_s`、`oof_head_rms` 6 个与 `ens6` 4 标量，不含未使用的 `sum3`）。Phase 2 `specshift_shared` 按锁定 `V3_DevBest` 实际依赖交付 11 或 15 标量。
- **`plain_last_sum` 与 `plain_jk_mean_sum` 允许交付字段**：`{model_state_dict, input_spec, config, sha256_manifest}`（不含 OOF 标量描述符）。
- **严禁交付内容**：任何源图、源标签、合成源图、源嵌入、源特征协方差、折临时模型或逐样本缓存。

## 3. 目标输入、盲封存与评分隔离

- **目标适配进程**：Linux Landlock 实测拒读源分片、源诊断与全部标签文件，仅读取获准交付包与单个无类别目标 `.npz` 分片，单次无梯度前向闭式输出全部 147 组网格与 8 项对照预测（`ctrl_ttbn_plain` 单独在目标分片重算 `float64` BN 矩后重置）。
- **独立评分与复算**：无标签协调器核验全量覆盖并生成不可覆盖的 `BLIND FREEZE`；经独立二阶段批准后执行 `score` 与全新进程 `rescore`，仅在退出码 0 且报告逐字节一致时记录 `rescored=True`。
