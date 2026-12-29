# SFGDA-v1 模型与数据登记

## 1. 公开数据集与划分索引

全部索引来自仓库 [data/](../../../data/README.md) 并经 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json) 强校验；原始图文件仅由远端受信数据准备进程读取，不提交至 Git。

| 数据集全名 | 任务 | 划分 | 获准输入字段 | 固定类别映射 `(neg, pos)` | 远端原始目录（`2 * 4080s`） |
|---|---|---|---|---|---|
| `Mutagenicity` | 二分类整图 | `node` / `edge`（4 域 12 方向） | `node_labels` | `(0, 1)` | `/root/autodl-tmp/datasets/Mutagenicity` |
| `NCI1` | 二分类整图 | `node` / `edge`（4 域 12 方向） | `node_labels` | `(0, 1)` | `/root/autodl-tmp/datasets/NCI1` |
| `PROTEINS` | 二分类整图 | `node` / `edge`（4 域 12 方向） | `node_labels` | `(1, 2)` | `/root/autodl-tmp/datasets/PROTEINS` |

## 2. 源模型交付包清单（权限切换点）

- **来源**：对应单源域的源模型提供方进程（仅读取该单源分片与该单源真实标签）。
- **允许交付字段**：`model_state_dict`、`rho_hat`、`rho_ce`、`input_spec`（含特征维度与源端离散编码有序映射 `vocab_tokens`，不含频次与样本，目标未见编码归 OOV）、`config`、`sha256_manifest`。
- **源端留存（不交付目标端）**：聚合标量网格 `source_gain_curve.json`（$J_S(r)$，供解封后与 $J_T(r)$ 对照）。
- **禁止交付内容**：任何源图、源节点/图嵌入、源标签、源 Gram 矩阵、临时留群模型或样本级缓存。

## 3. 目标输入与标签隔离

- **目标适配进程**：通过 `sfgda.isolation.restrict` 仅放行单个目标无类别 `.npz` 分片与获准交付模型包，实测拒读源分片与标签文件。
- **独立评分与复算进程**：仅在无标签协调器生成 `BLIND FREEZE` 且主控确认放行后读取目标真实标签，并在全新进程逐字节复算 `rescored=True`。
