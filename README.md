# SFGDA

**Source-Free Graph Domain Adaptation · 无源图域适应**

本仓库研究源数据不可访问时，如何将已有模型迁移到新的图数据分布。当前处于研究范围界定阶段。任务粒度、数据集、算法、主指标、基线与结果展示方式均待确定，尚未运行实验。

## 从这里开始

- 新会话先读[项目交接](HANDOFF.md)和[协作约定](AGENTS.md)。
- 确定研究设定时，用[无源协议](docs/source_free_protocol.md)列出模型提供方能交付什么、适配进程能看什么、评价由谁执行。
- 对照方法按[基线登记](docs/baseline.md)核对原文、实现和可比性，再确定展示形式。
- 开始实验前，按[实验 SOP](docs/experiment_sop.md)完成预注册、独立复核和批准。运行分工与资源使用见[会话分工](docs/agent_workflow.md)和[运维基线](docs/infra_autodl_orca.md)。

## 当前进度

| 工作 | 状态 |
|---|---|
| 研究范围与文献证据 | 待界定 |
| 适配权限与模型交付清单 | 有协议草案，待逐项确认 |
| 主基线与复现方案 | 待选择 |
| [首个实验 SFGDA-v1](experiments/SFGDA-v1/README.md) | 预留目录，未预注册、未运行 |

[实验台账](experiments/README.md)记录每个版本的证据与状态。新版本从[实验模板](experiments/_template/README.md)开始。
