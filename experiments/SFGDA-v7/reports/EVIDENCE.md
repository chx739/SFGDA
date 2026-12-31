# v7 六数据集执行与核验

2026-12-31，Asia/Shanghai。对应[执行登记](../docs/EXECUTION.md)和[运行结果](SUMMARY.md)。原登记写明 20 个并发进程，源阶段按此执行。按后续每卡 12 进程的要求，交接后盲适配和五版联合运行均为两张 RTX 4080 SUPER 各至多 12 个进程，超过 4,000 图的任务全机合计至多 8 个。实际计算为 CPU 单线程 NumPy / SciPy，卡号用于调度和登记。试跑、重任务限额、任务不均会降低瞬时并发。

## 三次运行的边界

| 运行 | 时间（本地 +08） | 结果与处置 |
|---|---|---|
| `sfgda-v7-all-01` | 06:43:20–07:41:31 | RC2 在 ogbg-molhiv Edge 源 0、种子 4 的残差 Armijo 回溯失败。保留现场，179 份成功源收据全部作废。没有盲适配或评分。 |
| `sfgda-v7-all-02` | 08:00:01–12:13:29 达到适配阶段，12:24:52 终止控制器 | RC3 修复数值计算并从头完成全部 220 个源单元。首项与其余 219 项均正常退出。为切换并发，在新签批前停止旧控制器，预期退出 143。旧适配试跑一项作废，未评分。 |
| `sfgda-v7-all-03` | 12:26:44–13:28:10 盲阶段 | RC4 只新增交接入口和验证测试。重建 11 份输入，逐项核对索引、原表、模型、源收据和资源，按摘要接收完整的 220 个源单元。全部 660 个适配任务从头执行，未复用旧适配。 |

RC3 保持科学目标、注册配置、随机流和停止标准，使用稳定的 logistic 损失增量和岭惩罚差，利用固定传播的线性关系求增量。微小方向按二次幂缩放后求解，再还原。以完整目标与梯度验收。首个试跑后按种子 4、0、1、2、3 排队，最终按原顺序封存。测试工作区有一次辅助文件名与标准库 `inspect` 冲突，正式 QA 前改名，保留原始错误记录。

## 复核与测试

[原始模型验证](MODEL_TESTS.md)记录早期独立模型。执行以 [52 文件清单](EXECUTION.sha256)、[源阶段复核](REVIEW_SOURCE.md)和[交接复核](REVIEW_HANDOFF.md)为准。两次 Tier-1 均获独立 PASS。控制器和非特权计算进程分离，外部批准只读，图与标签分片按角色隔离。训练限当前源，适配限同源同种子交付及当前无标签目标。无标签协调器先封存，另行批准后两次评分。复算进程不得读取初评。

| 对象 | SHA-256 |
|---|---|
| 原始设计稿 | `ae99ca1de5c3365677110d5c99b3b2284b53af18c9ac69ac64a845aeb0c19bae` |
| 版本清单 CSV | `96d4967ed42275796a3683fda092a69a476f58d05b0a2192f2190d6e96649268` |
| 44 份索引的摘要表 | `63a6cf4f7b6af6eaf07225b3a0b3f9c753db9747bf6c7b1ecb7869e8b849eadd` |
| RC3 清单 | `03747017d3073a4080beb9aa01f18ee2ef92cd4fded48115a8ba792da1d5f07b` |
| RC3 复核 | `1b80b4eadd136db05ede5748d9c5c057b23e9ad3da620792470c9c195c93e8e6` |
| RC3 专项 37/37 | `49d75d657643a9555b2978d9ff5dae20c4de1212defe1b04e6b95b6c6d6cf86a` |
| RC3 共享 31/31 | `0a1423aa014f59485e6e069cdde50a1cfc21ea4777867b8b2efe815888b75366` |
| RC3 数值压力 5/5 | `ac9666991fe171d2ea7f8ad28cbccf8f806f9c2c760db2e0d73f61c9f66828bf` |
| RC4 清单 | `974f46f7ebe3b11ec930a7950e014233031f48b7bf735563561de261d02ec8e5` |
| RC4 复核 | `bad7da233c43d404c8559359560cfed83d9204453a15ee18e36e077c37a9a99e` |
| RC4 专项 39/39 | `12606924cd0dcd5e1ddafe302a6487fa699167af693562b856e3f9fbf77fcc7d` |
| RC4 共享 31/31 | `9ba45df412582a301f2ebf8d4e1df3b8415cfe3e030db46007f2c3669a50a45e` |
| RC4 数值压力 5/5 | `96ca082a431c2ec39d1748a2a9a6e9ac9666f06d9d2970ca00f0ba95ebea199e` |
| -01 盲批准 | `aa9f63bc2ede37676c2b7cd78e42599076a243022d4bcb871a7391279851ed58` |
| -02 盲批准 | `c7cd3ef5a434380241be7722e61e4bb63807f7bb680671523ba0ec90612eaf21` |
| -03 源交接规范字节 | `b5b0183449098e2e3b41f067ae50b3ea8cb43e99dc75f7a25fb87908a55453dc` |
| -03 盲批准 | `d39548f2972945377bfb6e23c8d4661cf741151cb40dab004b286ad4f56c4f04` |
| -03 输入准备 | `098e4da4bca85681433771f023e955f1f10aa2ea38a2575c54421c0be8ff1a13` |
| -03 运行 | `e7e54a0f9e1f343e5b3d6f9cf40ae67a8f4647fb1c8e3f0b25ebba1dbc3d9ef7` |
| -03 BLIND FREEZE | `1c29f8e51f4664a2461b2df36f674857d79b0e2588e98c717bdbbb42b28fe725` |
| -03 评分批准 | `73f6d1c04fa787fa7e7dccc44a8dff7cbfb0cc01307110bd14e00268cea1f2ab` |
| 初评、复算相同 | `593ad74e42a7a514db0526e7f5749ff5be49dedd5b08e71253804945a0b14b0c` |
| 运行汇总 | `388a2f0c680330a61448a2f2b6852d1a214b3201392ac7675e108e610ff0abaf` |
| 聚合分析 | `d9a2566a97ef06a143f21753ade84957a6ab21c89b7472a6492528689255d601` |
| [原始评分汇总](SUMMARY.md) | `3881022c147455b55de0d94b50635d287730d4dd02475d0f546181767e1500c6` |
| [485 项成绩](GRID.csv) | `092257bd035dcad9532ffeeaf804d3bab08a4493e46a516e2975949842b737f6` |
| [分方向聚合](DIRECTIONS.csv) | `cf2c0b1b943aafb03c4144c2c7deac77037e7f7779892be6b4f192a3b056a5e2` |

13:35:49–13:42:22，评分和独立复算完成。两阶段控制器均以 0 退出，`cmp` 逐字节一致。复算、AUC 一致、准入与完整性证据均为真。五个配对种子、11 个划分、132 个方向、660 次盲适配，含 318,120 条 v7 与 1,980 条同轮 v6 评测。两次评分所用只读封存相同。聚合表只保留方向和配置统计，不含类别、模型或逐图输出。

## 实际资源与数值稳定性

成功成本取已验收资源记录，不重复计入交接副本。累计工作秒是每个子任务墙钟相加。下表单进程峰值单位为 KiB。评分、控制器和未完成的任务不计入工作进程合计。两轮重建输入和丢弃试跑均保留在成本表。

| 阶段 | 任务数 | 累计工作秒 | CPU 秒 | 峰值 RSS |
|---|---:|---:|---:|---:|
| -01 准备，作废 | 11 | 28.22 | 28.39 | 958160 |
| -01 已留收据的源，作废 | 179 | 48424.73 | 48425.04 | 5962756 |
| -02 准备，交接时重建 | 11 | 28.79 | 28.95 | 958168 |
| -02 源，交接给 -03 | 220 | 145968.39 | 145965.78 | 6482072 |
| -02 盲试跑，作废 | 1 | 21.54 | 21.57 | 877260 |
| -03 准备 | 11 | 27.25 | 27.73 | 958804 |
| -03 盲适配 | 660 | 40461.88 | 40492.70 | 4994292 |

每份源模型包含一次基础拟合与 160 次残差拟合。35,200 次残差拟合中 34,597 次仅用 L-BFGS，603 次追加 Newton-CG。最多 371 次 L-BFGS 迭代、1 步 Newton-CG，最大梯度与容差之比 0.999995。默认配置 220 次均为秩 2，其中 1 次需要 Newton-CG，最多 188 次 L-BFGS 迭代。全部残差拟合中秩 1、2、15 各为 16,500、18,480、220 次。零秩跳过为 0。源尺度 β 的范围为 0.2233–8025.5973，默认配置为 13.3791–548.2549。不同特征块的量纲不同。

单图边角色搜索和图间近邻搜索未单独计时。无法从阶段合计拆出两者的独占开销。

## 复核与运行入口

从仓库根核对 `sha256sum -c experiments/SFGDA-v7/reports/EXECUTION.sha256`。清单保留用户原稿的原始字节，包括三处公式末尾空格与文件末尾空行。RC3 清单等于 RC4 清单去掉 `scripts/handoff.py` 和 `tests/test_handoff.py` 两行。真实运行另核对 `sfgda/index_sha256.json`。模型阶段旧清单仅供追溯。

在远端 Linux 将仓库根和本方法目录置于 Python 搜索路径，OMP、OpenBLAS、MKL 和 NumExpr 线程数各设为 1。专项测试入口为 `python -B -m unittest discover -s experiments/SFGDA-v7/tests -p 'test_*.py' -v`。按[数据协议](../datasets/README.md)准备输入和独立批准。下列记录省略环境路径与批准原件，变量表示对应阶段的外部参数。历史交接与评分需已绑定的完整父目录，不能在空目录直接重放。

```bash
# RC3 从头启动。生产运行在全部源单元成功后进入已记录的受控交接。
python -B experiments/SFGDA-v7/scripts/run_experiment.py --phase 1 --stage blind \
  --run-id "$source_id" --out "$source_out" --workers 20 --gpu-indices 0 1 \
  --approval "$source_approval" --approval-sha256 "$source_pin"

# RC4 只接收已核验的完整源交付。启动全部新盲迁移。
python -B experiments/SFGDA-v7/scripts/handoff.py blind --phase 1 \
  --run-id "$run_id" --out "$out" --workers 24 --gpu-indices 0 1 \
  --approval "$blind_approval" --approval-sha256 "$blind_pin"

# 只读封存通过并签发对应评分批准后运行。
python -B experiments/SFGDA-v7/scripts/run_experiment.py --phase 1 --stage score \
  --run-id "$run_id" --out "$out" --workers 24 --gpu-indices 0 1 \
  --approval "$blind_approval" --approval-sha256 "$blind_pin" \
  --score-approval "$score_approval" --score-approval-sha256 "$score_pin"
```
