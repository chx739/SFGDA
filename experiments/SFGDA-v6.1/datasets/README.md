# SFGDA-v6.1 数据来源和交付边界

本次四版比较使用固定图顺序与仓库提供的结构划分。按 [SFGDA 共享读取约定](../../../docs/data_io.md) 和 [索引摘要](../../../sfgda/index_sha256.json) 校验 20 个索引。原始归档仅存远端数据盘，SHA-256 摘要登记在 [plan.json](../configs/plan.json)。

| 数据集 | 图数 | 结构偏移 | 模型输入 | 类别约定 | 首要指标 |
|---|---:|---|---|---|---|
| FRANKENSTEIN | 4,337 | Node、Edge | 780 维连续节点属性，源域逐列总体均值和标准差，标准差下限 1e−6 | 受信准备阶段锁定原始二元整数码，升序映射至 0、1 | Accuracy |
| DD | 1,178 | 仅 Node | 离散节点标签，源域词表和未知项 | 1、2 映至 0、1 | Accuracy |
| ogbg-molhiv | 41,127 | Node、Edge | 多列离散节点属性，源域逐列词表和未知项 | 0、1 | ROC-AUC |

**来源**　[TUDataset 目录](https://chrsmrrs.github.io/datasets/docs/datasets/) 的 [FRANKENSTEIN](https://www.chrsmrrs.com/graphkerneldatasets/FRANKENSTEIN.zip) 和 [DD](https://www.chrsmrrs.com/graphkerneldatasets/DD.zip)，以及 [Open Graph Benchmark](https://ogb.stanford.edu/docs/graphprop/) 的 [hiv.zip](https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/hiv.zip)。本实验使用仓库的四域 Node/Edge 迁移，OGB 官方排行榜采用 scaffold 划分，两者评测口径不同。

## 原始输入与角色

- 受信准备方核对归档和所需表的摘要。TU 仅读 A、graph_indicator、登记的节点字段与 graph_labels。OGB 采用 raw 目录的五份图表及 graph-label.csv.gz，读入后剔除边属性。标签按原始图次序对齐，FRANKENSTEIN 的码表识别只返回有序的两个类别码。源标签及目标类别写入独立分片，适配阶段标签预算为 0。
- 按 Node 的 node_* 和 Edge 的 idx_* 读取四个域。每个划分内检查 ID 范围、不重复、完整覆盖，图 ID 排序一致。双划分核对 4×4 交集矩阵。DD 缺失 Edge，保留 unavailable。不同划分有样本复用，同一域既可作为一次任务的源又可在另一任务作为目标，各任务进程隔离。
- 源提供方仅读本域图与标签，V4 在每个源内留折支持集上单独拟合全部预处理及分类器。适配仅读获批的同源同种子模型与当前目标无标签图。逐任务重新计算目标带宽、近邻、聚类与传播。
- 协调器拒读类别，核对所有模型及任务收据、封存顺序和决策。封存后独立批准评分，评分和复算分别在新进程中执行。拒读检查、完整性检查和逐字节复算按 [SOP](../../../docs/experiment_sop.md) 执行。

## 模型交付

每个源域与种子最多拟合六个最终模型，分别做预测。所有模型包只含公开身份与配置、当前源预处理参数、编码器参数、分类权重、必要的决策参数和摘要。每份包都以其原始版本的校验器核对字段、类型、形状、有限性及摘要。各模型单独产生分数，禁止融合或跨方向选参。

| 交付文件 | 字段与用途 |
|---|---|
| base.bin | v4 模型壳，含与 v3.1 共享的源分类器及 10 维 cut_theta。v3.1 只使用基础模型，切点向量只供 v4 默认决策 |
| v5-model.bin、v5-controls.bin | 一份默认与两份独立 v5 权重，边交互权重长度为 2080 或 4656。详见 [v5 规范](../../SFGDA-v5/datasets/README.md) |
| v6-model.bin、v6-controls.bin | 默认与开发集预选源模型，边权重长度为 4704 或 4752。各自与其重叠降权对照共享。详见 [v6 规范](../../SFGDA-v6/datasets/README.md) |

禁止交付源样本、源标签、样本 ID 列表、伪样本、每图统计、源节点向量、源先验和留折缓存。各方法共享 128 维四跳编码器和 4096+2F 维节点及线性特征。输入宽度 F 由当前源的许可字段确定。各版本新增参数由统一版本配置决定。
