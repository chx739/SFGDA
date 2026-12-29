# SFGDA-v2.1 模型与数据登记（R3）

本实验为**开发期纯净底座定标与离散菜单多跳上限诊断（Dev Calibration & Discrete-Menu Oracle Headroom Study）**，依据用户授权在三个 TU 图数据集（各含 `Node` 与 `Edge` 两种结构偏移，3 配对种子 `0..2`）上执行联合盲封存与独立复算，同时在一切角色与路径中 100% 封锁未触碰数据集作为未来 `SFGDA-v3` 独立确认池。

| 数据集全名 | 本轮角色 | 历史目标成绩使用 | 任务与划分 | 获准输入字段 | 固定类别映射 `(neg, pos)` | 远端原始目录（`2 * 4080s`） |
|---|---|---|---|---|---|---|
| `Mutagenicity` | **开发定标集（Dev Calibration）** | `v1`, `v1.1`, `v2` | 二分类整图，`node` / `edge`（12 方向） | `node_labels` | `(0, 1)` | `/root/autodl-tmp/datasets/Mutagenicity` |
| `NCI1` | **开发定标集（Dev Calibration）** | 无 | 二分类整图，`node` / `edge`（12 方向） | `node_labels` | `(0, 1)` | `/root/autodl-tmp/datasets/NCI1` |
| `PROTEINS` | **开发定标集（Dev Calibration）** | 无 | 二分类整图，`node` / `edge`（12 方向） | `node_labels` | `(1, 2)` | `/root/autodl-tmp/datasets/PROTEINS` |
| `FRANKENSTEIN` | **封锁确认池（零触碰）** | 无 | 留待 `SFGDA-v3` 独立确认 | 本轮全路径禁读 | — | — |
| `ogbg-molhiv` | **封锁确认池（零触碰）** | 无 | 留待 `SFGDA-v3` 独立确认 | 本轮全路径禁读 | — | — |
| `DD` | **封锁确认池（零触碰）** | 无 | 留待 `SFGDA-v3` 独立确认 | 本轮全路径禁读 | — | — |

- **外部原始输入与划分钉扎**：`prepare_shards.py` 除核验 `sfgda/index_sha256.json` 与无重叠全覆盖外，另行记录并钉扎原始 TU 文件（`_A.txt`, `_graph_indicator.txt`, `_node_labels.txt`, `_graph_labels.txt`）SHA-256、图总数与有序 `roster.json`。
- **最小权限交付白名单（嵌套闭合 + 精确存储字节）**：`model_state_dict`、`input_spec`、`config`（仅 `kind`, `seed`, `variant_role`）、`sha256_manifest`（逐张量校验精确 `untyped_storage().nbytes()` 与无自定义属性，外加源收据外部 `.pt` 文件哈希钉扎）。严禁交付任何源图、合成图、源标签、源先验、原型、`p3_head` 或 `source_diagnostics.json`。
- **六角色全员 Landlock 隔离与联合封存屏障**：`prepare_shards`（仅读获准三集与索引）、`train_source`（仅读本源分片与标签）、`infer_target`（拒读原始目录、全部 `.txt` 标签、他域分片/他模型及 `source_diagnostics.json`）、无标签 `freeze`（硬性 Landlock 拒读原始目录与全部 `.txt` 标签、硬性全 6 基准屏障）、受限 `score`（核验封存摘要与仓库外独立批准凭证）与全新受限 `rescore`（显式拒读 `score/` 报告）+ `verify`（逐字节一致后写 `rescored=True`）。
