# SFGDA-v2 模型与数据登记

沿用 [SFGDA-v1](../SFGDA-v1/datasets/README.md) 与 [SFGDA-v1.1](../SFGDA-v1.1/datasets/README.md) 已核验的公开数据集索引与权限边界，显式区分开发验证集与独立留出确认集：

| 数据集全名 | 角色 | 任务与划分 | 获准输入字段 | 固定类别映射 `(neg, pos)` | 远端原始目录（`2 * 4080s`） |
|---|---|---|---|---|---|
| `Mutagenicity` | **开发验证集（Dev）** | 二分类整图，`node` / `edge`（12 方向） | `node_labels` | `(0, 1)` | `/root/autodl-tmp/datasets/Mutagenicity` |
| `NCI1` | **独立确认集（Confirm）** | 二分类整图，`node` / `edge`（12 方向） | `node_labels` | `(0, 1)` | `/root/autodl-tmp/datasets/NCI1` |
| `PROTEINS` | **独立确认集（Confirm）** | 二分类整图，`node` / `edge`（12 方向） | `node_labels` | `(1, 2)` | `/root/autodl-tmp/datasets/PROTEINS` |

- **最小权限交付白名单**：`model_state_dict`、`p3_head`（主方法 8+1 标量；`ref_plain_p3` 6+1 标量；`ctrl_p3_signed_only` 4+1 标量；`ctrl_p3_m0_only` 2+1 标量；纯冻结对照不含 `p3_head`）、`input_spec`、`config`、`sha256_manifest`。严禁交付源图、合成图、源先验、原型或临时折状态。
- **目标端隔离**：单域无类别 `.npz` 分片 + 独立最小权限模型包，Linux Landlock 拒读源数据与标签，严格 `K=0`。
