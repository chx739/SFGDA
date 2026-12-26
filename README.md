# SFGDA

**Source-Free Graph Domain Adaptation · 无源图域适应**

本仓库研究源数据不可访问时，如何将已有模型迁移到新的图数据分布。当前处于研究范围界定阶段。任务粒度、数据集、算法、主指标、基线与结果展示方式均待确定，尚未运行实验。

## 从这里开始

- 新会话先读[项目交接](HANDOFF.md)和[协作约定](AGENTS.md)。
- 确定研究设定时，用[无源协议](docs/source_free_protocol.md)列出模型提供方能交付什么、适配进程能看什么、评价由谁执行。
- 对照方法按[基线登记](docs/baseline.md)核对原文、实现和可比性，再确定展示形式。
- 开始实验前，按[实验 SOP](docs/experiment_sop.md)完成预注册、独立复核和批准。运行分工与资源使用见[会话分工](docs/agent_workflow.md)和[运维基线](docs/infra_autodl_orca.md)。

## 通用读图与测评

[使用说明与代码示例](docs/data_io.md) · [库源码](sfgda/) · [测试与复核范围](tests/README.md)

- 用 [TU 与 OGB 读取器](sfgda/graphs.py)加载原始结构及获准特征，按[已校验划分](sfgda/splits.py)生成[单域无类别分片](sfgda/domain.py)。
- [预测交接](sfgda/predictions.py)核对任务、编号顺序和摘要。[独立评分](sfgda/evaluation.py)与[指标汇总](sfgda/metrics.py)提供二分类评价及配对种子、方向汇总。只在正式授权后由隔离进程读取真实类别。
- 这些组件提供可选接口，不预设首项研究的主指标、基线或展示形式。原始数据和模型由实验另行登记。

## 候选数据划分

[`data/`](data/README.md) 只含公开数据集的图编号索引，未包含原始图、标签或模型。每组有 4 个域，文件名末尾的编号为 0–3。`node_*` 按节点数划分，`idx_*` 按边数划分。

| 数据集 | 节点数划分 | 边数划分 |
|---|---|---|
| Mutagenicity | 有 | 有 |
| NCI1 | 有 | 有 |
| PROTEINS | 有 | 有 |
| FRANKENSTEIN | 有 | 有 |
| DD | 有 | 未提供 |
| ogbg-molhiv（文件名用 `molhiv`） | 有 | 有 |

这些索引只作候选资源。使用前核对原始数据版本、图的排列顺序、域定义和基线协议。由获准的数据准备进程按需划分，适配进程只接收协议允许的目标输入。

## 当前进度

| 工作 | 状态 |
|---|---|
| 通用数据与测评组件 | 31 项合成测试与索引检查通过，独立源码复核通过 |
| 研究范围与文献证据 | 待界定 |
| 适配权限与模型交付清单 | 有协议草案，待逐项确认 |
| 主基线与复现方案 | 待选择 |
| [首个实验 SFGDA-v1](experiments/SFGDA-v1/README.md) | 预留目录，未预注册、未运行 |

[实验台账](experiments/README.md)记录每个版本的证据与状态。新版本从[实验模板](experiments/_template/README.md)开始。
