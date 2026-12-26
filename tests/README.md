# 共享测试清单

## 共享组件验证

从仓库根目录在获准的 Linux x86-64 远端环境运行。需要 Python 3.11、NumPy 和启用 Landlock 的内核。测试在专用的临时目录写入合成数据，另只读检查仓库已登记的公开划分索引，无需原始图、真实图类别或 GPU。

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

| 测试 | 内容 |
|---|---|
| [test_graphs](test_graphs.py) | TU 和 OGB 合成样例，边界、原始顺序、孤立点、可选字段及跨图边拒收 |
| [test_splits](test_splits.py) | 44 份候选索引的摘要与互斥覆盖检查，错误、缺漏和重复编号 |
| [test_domain](test_domain.py) | 无图类别的分片导出和读取，域外数据扰动与多余字段拒收 |
| [test_evaluation](test_evaluation.py) | 类别编码、压缩输入、冻结摘要与样本次序，错误预测在类别读取前被拒 |
| [test_metrics](test_metrics.py) | 并列、阈值、缺类、极端概率、完整方向和种子集合 |
| [test_isolation](test_isolation.py) | 独立进程拒读、写入范围与路径检查 |
| [test_roles](test_roles.py) | 合成数据准备、无标签预测、封存检查、独立评分和新进程逐字节复算 |

本次验证使用 Python 3.11.5、NumPy 2.4.6 和 Landlock ABI 1。31 项通过，独立 Tier-1 源码复核通过。ABI 1 的实测范围为基础文件访问控制，不能防止截断，保护不可变输入应使用只读挂载。详见[接口说明](../docs/data_io.md)。

复核仅覆盖共享模块与这些测试，不包含真实图版本与索引顺序的匹配、模型交付或任何正式实验的运行和评分授权。

## 各实验按协议补充

以下条目需要结合具体模型、访问方式和执行器验证。

- 模型包字段符合准入清单，未登记字段和错误摘要会被拒收。
- 适配进程不能读取源数据与真实目标标签。改变不可见数据不会影响输出。
- 模型容量、特征与预处理不因数据集名称或文件路径改变。
- 数据访问遵守约定的批次和时间顺序，独立任务之间没有意外状态延续。
- 候选缺失、重复索引、快照不一致或封存物被修改时，下游停止。
- 评分和复算在独立进程下产生逐字节一致的确定性结果。

各方法特有的测试放在对应实验目录内，实际验证遵循[实验 SOP](../docs/experiment_sop.md)。
