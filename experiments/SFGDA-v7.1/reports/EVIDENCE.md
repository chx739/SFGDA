# v7.1 · 执行证据

**完成**　`sfgda-v71-01`，2027-01-01（北京时间）。设计复审及 Tier-1 源码复核 PASS。正式盲阶段与评分阶段均退出 0。独立评分与复算报告逐字节一致，`rescored=True`。未重启、未跳过单元。归档仅含代码、设计和汇总证据。

[主报告](SUMMARY.md) · [研究分析](ANALYSIS.md) · [审批前代码清单](EXECUTION.sha256) · [独立源码复核](REVIEW.md) · [评分专项复核](REVIEW_METRICS.md)

## 哪些工作真正使用了 GPU

两张 RTX 4080 SUPER 执行全部 220 个源单元与 660 个盲迁移的双精度密集计算。按任务收据核对了 CUDA 设备标志、算子种类、乘法次数、峰值分配与预留显存、CUDA 事件及物理设备身份。设置每卡 12 个并发名额，图数超过 4,000 的单元各占两个名额，每卡至多同时两个重任务。实际并发受主机和设备内存限制。常规和大型任务会混排。

| 物理卡 | 源单元 | 盲迁移 | 源矩阵运算计数 | 盲矩阵运算计数 | 累计源 CUDA 事件秒 | 累计盲 CUDA 事件秒 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 108 | 328 | 9,292 | 36,060 | 515.03 | 322.77 |
| 1 | 112 | 332 | 9,103 | 36,540 | 497.15 | 317.52 |

每卡 214 次整卡采样，间隔 10 秒，盲阶段平均 GPU 利用率约 33.75% 和 32.95%，两卡峰值均达 100%，整卡峰值显存分别为 14,872 和 15,856 MiB。CPU 同时承担拓扑、角色统计、部分归约、稳定排序和稀疏迭代。显卡并未持续满载。事件秒可重叠，包含区间等待时间，不等于全机墙钟。

| 阶段 | 实际墙钟 | 累计 CPU 秒 | 单任务峰值预留显存（字节） |
|---|---:|---:|---:|
| 源辅助拟合 | 505.60 秒 | 2,731.79 | 5,230,297,088 |
| 盲迁移 | 1,613.01 秒 | 10,749.48 | 2,682,257,408 |
| 评分前重放 | 17.91 秒 | — | — |
| 初评 / 独立复算 | 19.57 / 19.39 秒 | — | — |

22:30:17 启动，23:05:56 完成盲封存（35 分 39 秒）。控制端曾短暂断连，远端任务继续，恢复后核对完整性。23:10:41 另批评分，23:11:45 完成复算及发布。总计 41 分 28 秒，含两阶段之间的核验等待。复用了前轮冻结主包，实际新增 880 个岭头和 220 个尺寸头，与上轮五版全量搜索的计算规模不同。不能把两个墙钟时间的差全部归因于 GPU。

## 完整性与适用范围

- 父轮 `sfgda-v7-all-03` 按 [RC4](../../SFGDA-v7/reports/EVIDENCE.md)和登记摘要只读继承，依赖代码基于 [J3](../../SFGDA-v7/joint/reports/EVIDENCE.md)。盲适配按源、种子和当前无标签目标独立进行。每次读出包含 18 个合格候选及 21 个诊断条件。方向内五种子平均，共 132 × 5 × 39 行。评分在只读联合封存后进行，两种算法核对 AUC。
- 初期合成环境检查发现提前加载线性代数模块会启动 CUDA 辅助线程，已调整为先隔离再启用设备。该次尚未接触真实实验。最终 35/35 合成单测通过，无跳过，覆盖两张显卡的后端对照、重跑、容量、真实 CUDA 合成端到端流程、聚合与损坏拒收。另做模型烟测与轻重两种容量预检。正式运行无失败或续跑。
- B 是同轮后端上的 v7 公式。对照核验后的历史 V7-0374，各 TU 划分 Accuracy 差绝对值至多 0.01195 pp，出现在 PROTEINS Edge。11 个划分的 AUC 差绝对值至多约 0.00059 pp。原始 CPU 结果保持不变，结论以同轮配对为准。
- 运行器记录未授权路径拒读和去标签的资源摘要，批准原件、逐图输出、标签和新模型保留在仓库之外。检查证据限制在本次开发版，不声称独立统计确认。

## 复现入口

工作树基线为 `54f21aa`，新增文件以 [EXECUTION.sha256](EXECUTION.sha256) 为准。远端 Linux 使用 Python 3.11.5、PyTorch 2.8.0+cu128、CUDA 12.8、NumPy 2.4.6、SciPy 1.17.1。数值库单线程，关闭 TF32。以下命令需相同受审环境、独立父目录和重新签发的外部批准。不能覆盖已有实验。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_CACHE_DISABLE=1
E=experiments/SFGDA-v7.1
export PYTHONPATH="$E/src:$E/scripts:$E/tests:experiments/SFGDA-v7:experiments/SFGDA-v7/scripts:."
SFGDA71_GPU=0 python -B -m unittest discover -s "$E/tests" -p 'test_*.py' -v
python -B "$E/scripts/run71.py" --stage smoke --gpu-indices 0 1 --model-smoke
args=(--run-id "$run_id" --out "$out" --parent "$parent" --gpu-indices 0 1
      --workers-per-gpu 12 --heavy-per-gpu 2 --heavy-cost 2)
python -B "$E/scripts/run71.py" --stage manifest "${args[@]}"
# 按清单取得独立盲批准
args+=(--approval "$blind" --approval-sha256 "$blind_pin")
python -B "$E/scripts/run71.py" --stage blind "${args[@]}"
# 主控核验实际封存及预算，取得独立评分批准
python -B "$E/scripts/run71.py" --stage score "${args[@]}" \
  --score-approval "$score" --score-approval-sha256 "$score_pin"
```

## 证据摘要

| 记录 | SHA-256 |
|---|---|
| 设计审核记录 | `19632b70b2896d601e64948fb322cfa9217ecf9466f97cf3667d96a87617a047` |
| 39 项参数登记 | `88228c3cd2a0cc1666629f4b9068064c6ee4d94ad2115bfd46c9835120045f22` |
| 执行清单 prod1 | `875851a255899cf09d09eea1739c5dbcd147e72d39e7e81151c20a247c1350b8` |
| Tier-1 独立复核 | `42e04bc87b7147c2e3d362e2912c3de329e907a81e5d8681174cfeb29397811a` |
| 评分复核 | `cc0918fce8b15fb1e4f4ebbcd1f74ae9f5c69fd70e8cb697db60d25851ed47f0` |
| 合成测试 | `897ffe3e0379c1b9cd0dca161f994205bf325ee6a15de480a27b885234b7a08d` |
| 双卡计算核对 | `8577f8b35f637dd62d149c70fca32e45c1ca2cffbb1e945c294dcf18a62ee176` |
| 合成容量测试 | `4f30ded81a4c99c78de951d6c654e57bb3c9d8ff641653879734721a58e7282e` |
| 父运行 summary | `388a2f0c680330a61448a2f2b6852d1a214b3201392ac7675e108e610ff0abaf` |
| 盲批准 | `347b142a9b0198149ddf72fee1f368ab3ac11a8b7bbbd8468e31f4a2f1bb433d` |
| 运行清单 | `c676e3617e5c47dba557e04f0f5d02604c104ec51eb3fd1747f920eead4fdfac` |
| BLIND FREEZE | `4fcfc308e2b3d7920b55c2ed0ea2e05df3066f414083e0f715fa9cf77991d630` |
| 评分批准 | `5d686e7b8ea0883250dacc0d10f01b625312b163a89ede61d9e66d9955623c13` |
| 初评收据 | `8a6e110b86073f2fc35f2cd79ca16351dbf5faeaeb4cb4c4923e7457409118f2` |
| 复算收据 | `e4f6b50101afb01d4cbcc4cd83baa15d73d1ef2702c931d7ed4f988490900476` |
| 两次评分同摘要 | `c3f137ebf6ab1656be229d29ef6b5ea6e7c80e931fa6d9cfa2c456cd81687a24` |
| 结果 summary | `7ee27e066c84a543e499330ee3caa910e0e37b98fc042e68050e65c80eee6a0e` |
| SUMMARY.md | `d7a555f76f7a412e3ccd20b916a1040a85820f974bb64ae0febb79d123f31bb2` |
| GRID.csv | `7cfcab5350809cfd538b4ed965dff6533707d767c7d67a2ebb049b8a91261439` |
| analysis.json | `7d8b03218dd4469dbea19670fb7b5cec086596dce8694ec5e67d296d625e0462` |
| DIRECTIONS.csv | `45ac5d05691a08634d6410f0badcf3298e18370e2e6464a7893cb65cc8c0e111` |
