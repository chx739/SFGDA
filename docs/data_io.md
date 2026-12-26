# 图数据读取与二分类评价

这些组件服务于候选的整图分类任务。它们不选择研究任务、模型或基线。唯一第三方运行依赖为 NumPy。已验证 Python 3.11.5、NumPy 2.4.6。在仓库根目录导入 `sfgda`，无需依赖其他项目、PyTorch 或 PyG。

## 输入文件

| 入口 | 传入目录和字段 | 输出 |
|---|---|---|
| `load_tu(root, name, fields=...)` | 目录下直接有 `<name>_graph_indicator.txt` 与 `<name>_A.txt`。可显式选择 `node_labels`、`node_attributes`、`edge_labels`、`edge_attributes` | 默认仅读结构，按原始图序返回图列表 |
| `load_ogb(root)` | 目录下直接有 `num-node-list`、`num-edge-list`、`edge`、`node-feat`、`edge-feat` 五份 `.csv.gz`，使用整数特征格式 | 节点和边特征保留在 `node_attributes` 与 `edge_attributes` |
| `load_partition(dataset, shift, n_graphs=...)` | 使用仓库 [data/](../data/README.md) 和[文件摘要](../sfgda/index_sha256.json)，shift 为 `node` 或 `edge` | 按域号顺序返回四个编号数组，保留域内原顺序 |
| `read_partition(paths, sha256=..., n_graphs=...)` | 传入其他预注册划分的有序路径与可信摘要 | 校验整数编号、非空、互斥和完整覆盖 |

每张 `Graph` 的 `gid` 从 0 开始。边为形状 `[2,E]` 的图内零基编号，保留文件中的方向、重复边与自环，不自动补反向边。字段矩阵为 `[N,F]` 或 `[E,F]`，未选字段为 `None`。离散节点或边类型是输入特征，区别于真实图类别。加载器不拟合词表、不归一化。连续属性可单独读取。整份数据没有边时，空边特征文件无法推断列数，会拒绝读取。

## 按角色接入

下列片段属于不同进程。正式使用前由主控核对原始文件版本、摘要、图顺序和预注册权限。索引完整并不能证明两个数据版本具有相同图序。数组编号只用于对齐，不能作为模型特征。

### 受信数据准备

只读允许的原始文件与划分。先校验原始文件摘要，再在专用输出目录写入无图类别的单域分片。文件名与字段在计划中指定，禁止自动猜测。

```python
from sfgda.graphs import load_tu, load_ogb
from sfgda.splits import load_partition
from sfgda.domain import write_domain

# 示例只演示文件接口，按实际获准的模态选择其中一种。
graphs = load_tu(raw_dir, "NCI1", fields=("node_labels",))
domains = load_partition("NCI1", "node", n_graphs=len(graphs))
target_pin = write_domain(shard_path, graphs, domains[target_id])
# 对应的 OGB 读取入口为 load_ogb(raw_dir)，索引名称为 ogbg-molhiv。
```

若使用文件隔离，准备进程须显式放行所需索引、摘要清单和原始图文件，拒读图类别。全图列表只存在于受信准备进程，不能交给适配进程。文件读取采用内存加载，大数据先评估峰值占用。

### 盲适配与无标签协调

新进程先导入依赖，再按角色限制路径。下例只演示 CPU 文件权限与预测交接。传入的 `unit` 要唯一绑定运行、任务、配置与种子。预测须按图序返回正类概率。

```python
from sfgda.isolation import restrict
from sfgda.domain import load_domain
from sfgda.predictions import save_predictions

audit = restrict(read_files=[shard_path, model_path], write_dirs=[out_dir],
                 denied_files=[source_file, label_file])
target = load_domain(shard_path, sha256=target_pin)
probabilities = predict(model_path, target)  # 具体方法提供
candidate_pin = save_predictions(out_dir / "pred.npz",
                                 [g.gid for g in target], probabilities, unit=unit)
```

协调器在独立进程使用 `check_predictions(path, sha256=..., unit=..., expected_ids=...)` 对照可信名单核验每个任务。必须先检查全量覆盖、生成外部盲封存记录并另行放行评分。单文件摘要只能核对文件内容，不能替代放行凭证。写入接口拒绝覆盖已有文件。

### 独立评分与复算

仅在放行后读取目标图类别。参数由冻结记录和预注册设计提供。类别顺序固定为（负类编码，正类编码），不从目标类别分布推断。标签文件支持 TU 的 `*_graph_labels.txt` 与 OGB 的 `graph-label.csv.gz`，每行一个整数。评分器顺序读取整份文件，只解析指定图的行。**仅获单域权限时不得挂载全量标签文件**，须由受信数据服务提供与编号体系一致的隔离输入。

```python
from sfgda.evaluation import score_frozen, report_bytes

result = score_frozen(pred_path, sha256=frozen_pin, unit=unit,
                      expected_ids=roster, n_graphs=graph_count,
                      label_path=label_file, classes=(0, 1),
                      threshold=0.5, bins=15)
payload = report_bytes(result)
```

评分与复算分别启动全新进程，分别写入新路径，再逐字节比较两份 `payload`。由外部控制器核对原始标签文件身份、授权与退出状态。库函数本身不签发权限，也不替实验判定正式验收。

## 指标与汇总

`binary_metrics(y_true, scores, threshold=0.5, bins=15)` 接收一维 0/1 标签和正类概率。概率达到阈值即判正。各比例使用 0 至 1，展示成百分数时乘 100。

- `accuracy`、`balanced_accuracy`、`recall_0`、`recall_1`、`positive_rate` 分别记录准确率、两类召回均值、分类型召回和预测正类占比。
- `roc_auc` 对相同分数计半分。缺类时对应召回率、平衡准确率和 ROC-AUC 返回 `None`。
- `nll` 用自然对数，真实类概率下限为 `1e-15`。`ece` 按正类概率等宽分箱，区间左闭右开，1 进入最后一箱。

```python
from sfgda.metrics import aggregate

# 每次调用限同一数据集、划分、配置、指标口径和评价协议。
rows = [(src, dst, seed, record["metrics"]) for src, dst, seed, record in records]
summary = aggregate(rows, directions=planned_pairs, seeds=planned_seeds)
```

汇总先在每个方向内平均种子，再对方向等权平均。拒绝缺失、重复、计划外任务与指标集合不一致。任一单元指标未定义时，该指标向上保留 `None`。适用于该聚合规则的实验，其他任务另行登记。

## 可运行示例与边界

[五进程示例](../tests/test_roles.py)使用合成文件演示准备、盲预测、无标签检查、评分与复算。运行命令见[测试说明](../tests/README.md)。

`restrict` 支持 Linux x86-64 单线程 CPU 工作进程。使用无链接的普通输入文件、空的专用输出目录、实际存在的拒读探针。除显式授权外，不自动放行运行目录。启用前先导入所需模块，不继承数据句柄或内存映射，失败立即退出。ABI 1/2 不提供文件截断保护，须用只读挂载保护不可变输入，或指定 `require_truncate=True` 要求 ABI 3 以上。文件隔离不覆盖网络、进程间通信及既有文件描述符。GPU 运行、模型交付与外部服务权限需在具体实验中单独验证。
