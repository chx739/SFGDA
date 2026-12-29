# SFGDA-v2.1 实验设计稿（R3）：纯净多跳底座定标、读出尺度分解与目标端离散菜单跳深上限诊断

**文档版本**：R3（已逐条闭合 R1 `ctx_be4c32a5a56d` 全部 10 项与 R2 `ctx_14b4323a1d92` 全部 5 项阻塞发现，定稿进入 Tier-1 实现与独立源码复核）  
**定位与边界**：开发期机理定标与离散菜单上限诊断（Dev Calibration & Discrete-Menu Oracle Headroom Study）· 图级闭集二分类 · 严格 `K=0` 无源设定 · 三数据集（`Mutagenicity`、`NCI1`、`PROTEINS`）× 双域偏移（`Node`、`Edge`）· 3 配对种子（`0, 1, 2`）

> **确认集防污染与探索性声明（显式预登记）**：  
> 1. 本实验为开发期定标与研究路线诊断实验，**不产生任何确认性（Confirmatory）结论或 SOTA 宣称**；采用 3 种子（偏离 `docs/baseline.md` 主比较的 5 种子口径）用于快速定标，且 `Mutagenicity` 在历史 `v1`/`v1.1`/`v2` 中已查看过目标成绩。  
> 2. 依据 [实验 SOP](../../../docs/experiment_sop.md) §1 与 §5，**本轮运行的 `Mutagenicity`、`NCI1`、`PROTEINS` 均正式登记为开发/定标集（Dev Calibration Set），后续不再作为 `SFGDA-v3` 的零触碰独立确认集**；仓库内未触碰的 `FRANKENSTEIN`、`ogbg-molhiv`、`DD`（及未来引入的其他公开图集）在一切角色与路径中保持 **100% 封锁**，留作未来独立确认池。  
> 3. 同一数据集的 `Node` 与 `Edge` 划分共享底层图集合（存在高比例图 ID 重叠），且 12 个有向方向复用同一批源检查点与目标图集，因此本轮仅作探索性定标分析，不跨数据集混算总分，也不做独立样本假设检验。

---

## 1. 研究动机、唯一主对照与两个核心可证伪问题

`SFGDA-v1`/`v1.1`/`v2` 的盲测与独立 CPU 审计（`ctx_8f555e94a5a1`）确立了三个基础事实：
1. 在 `Mutagenicity` 中，Domain 0 平均约 `52.7` 节点、Domain 3 平均约 `14.4` 节点，平均度几乎不变（`1.93–2.10`）；`0→3` 为大→小图读出压缩（`r_G ≈ 0.10–0.53`），`3→0` 为小→大图膨胀叠加前 1% 超大图重尾散度（`62%–66%`）与深层漂移放大。**注意：本实验不在其他数据集上预先假设 `0` 或 `3` 哪端更大，所有极性均在盲封存阶段由协调器仅从无标签目标域结构摘要确定性排序导出。**
2. `v2` 最优对照 `ctrl_jk_fixed_frozen` 同时捆绑了多跳均值 `JK`、双头架构（`185k` 参数）、辅助损失 $\lambda=0.5$ 以及与 `ref_plain_gin` 不同的图级 BN 校准策略，**尚未测得统一协议下纯净单头 `Plain-JK` 与计数归一化读出的真实基线**。
3. 在设计目标端多跳自适应算法前，必须先在严格嵌套、去除“源检查点特定权重”混杂的离散单纯形菜单上，量清**纯目标依赖适配**的真实样本内机会上限（In-sample label-informed opportunity on the discrete menu）。

**本实验登记的唯一固定主对照（Primary Fixed Contrast）**：  
在全部 6 个 `(dataset, shift)` 基准上，比较统一协议、同参数量、三流独立 RNG 下的 **`plain_jk_sum` 相对 `plain_last_sum`**（主指标为配对 Accuracy，次指标为未变换原始边际分 ROC-AUC）。所有由目标标签选出的 `BestFrozen[b]`、离散菜单权重、Oracle 天花板与路线裁决均为**盲封存后的开发期诊断量**，不构成固定主方法或无标签可学习性证明。

两个核心可证伪问题：
- **Q1（纯净底座与读出尺度分解）**：在统一全源 `float64` 图级 BN 校准、统一训练超参与三流独立 RNG 下，(a) 通过 2×3 架构设计（`{Last, Uniform-JK} × {Plain 单头 sum, Dual λ=0, Dual λ=0.5}`）分离深度聚合与双头/辅损的配对差异（并附 `bridge_plain_running_bn` 作内部配对 BN 校准对照）；(b) 在纯净单头 `Plain-JK` 上对比 `sum`、$S/\sqrt{n}$、`mean`、等参双分支 `mean+sum` 及正齐次无偏置 `homog_sum`，定量评估跨三数据集、双向规模偏移下的冻结读出表现。
- **Q2（离散菜单多跳适配空间 — Strict Nested Discrete-Menu Oracle Headroom）**：在三套多跳专家家族（`hop3_shared_sum`、`hop3_shared_mean`、`solo_hop_sum`）盲封存之后，在预注册的 **232 点离散原始边际单纯形菜单 $\mathcal{W}$** 上，用**严格嵌套的 4 层级（`unif` $\le$ `global` $\le$ `source_fixed` $\le$ `domain`）**把“仅靠源检查点固定权重就能拿到的收益（`source_fixed - global`）”与“必须随目标域变化权重才能拿到的纯目标依赖机会（`domain - source_fixed`）”彻底拆开，同时精确计算单图级跳选上限 `graph_oracle`（连续单纯形上对单图 Acc 严格精确），并记录零额外训练成本的抗重尾逐层无标签漂移描述性诊断。

---

## 2. 严格 `K=0` 信息边界、权限角色隔离与三流独立 RNG

### 2.1 统一图预处理与外部原始数据钉扎

- **原始数据外部钉扎**：受信任预处理脚本 `prepare_shards.py` 除调用 [sfgda/splits.py](../../../sfgda/splits.py) 校验 `sfgda/index_sha256.json` 中的划分索引哈希与严格无重叠覆盖外，还显式计算并钉扎每个原始 TU 文件（`{name}_A.txt`、`{name}_graph_indicator.txt`、`{name}_node_labels.txt`、`{name}_graph_labels.txt`）的 SHA-256、图总数 `n`、固定类别映射与有序域图 ID 列表（`roster.json`），写入不可覆盖的外部运行清单。
- **统一预处理（零数据集分支）**：统一仅读取 1 列离散整型 `node_labels`（拒绝 `node_attributes`/`edge_labels`/`edge_attributes`）；规范化为无向简单图（去自环、无序边对去重、对称存储双有向边，保留孤立点与零边图）。仅在当前获准源训练子集上拟合有序整型词表 `vocab_tokens`，未见编码统一映射至 OOV 槽位；拼接两个图内局部度特征 $\log(1+d_v)$ 与 $d_v/(1+d_v)$，输入宽度 $F = |\text{vocab\_tokens}| + 3$。

### 2.2 六类最小权限角色与交付白名单闭合契约

严格隔离以下六类独立进程角色：
1. **受信任预处理（`prepare_shards`）**：在 Linux Landlock 沙盒中仅限只读获准三集原始目录（`Mutagenicity`/`NCI1`/`PROTEINS`）、`data/*.npy` 索引与写本运行 `inputs/` 目录，实测拒读确认池及无关路径；将原始图切分为单域无类别 `.npz` 分片与单域私有 `.txt` 标签，输出仅含词表无关几何统计的域结构摘要（`num_graphs`、节点/边数、平均度、密度）与 `roster.json`（不计算 OOV；OOV 在授权推理阶段按源词表计算）。
2. **隔离源端训练（`train_source`）**：每个 `(benchmark, source s, seed, kind)` 独立运行，在 Linux Landlock 下仅只读本源域 `inputs/{s}.npz` 与 `inputs/{s}.txt` 并写自身源输出目录，实测拒读原始数据目录、其余 3 个域的 `.npz`/`.txt` 以及其他源任务目录。输出冻结模型包（`frozen.pt`，`plain_last_sum` 同步导出 `bridge_running_bn.pt`）与源端内部留存 `source_diagnostics.json`。
3. **盲目标推理（`infer_target`）**：每个 `(benchmark, source s, target t, seed, kind)` 独立运行，重置全部模型、缓存与随机状态，通过 Linux Landlock **仅允许只读本任务指定的单个冻结模型包与单个无类别目标分片 `inputs/{t}.npz`**，实测拒读原始数据目录、全部 4 个域的 `.txt` 标签、其他域分片、其他源模型包及 `source_diagnostics.json`。
4. **无标签联合协调与盲封存（`freeze`）**：**在 Linux Landlock 沙盒中硬性拒读全部原始数据目录与全部 `.txt` 私有标签文件**（非自觉不读，而是内核级拒读）；核验 `run_id`、`version`、`revision`、代码/计划快照、原始 TU 文件与有序名册钉扎、全部 6 个基准（硬性全 6 集屏障）、`72` 个源/种子单元、`1,080` 份模型导出包角色与外部哈希、`216` 个迁移单元、`3,240` 次模型×单元评测、全部多跳原始边际表、4×复制探针、无标签漂移诊断、域尺寸极性排序以及 `source_diagnostics.json` 外部摘要；确认无缺项、无重复、无额外文件、单字节完好后写入不可覆盖的 `BLIND FREEZE.json` 并由主控钉扎其摘要。
5. **独立受限评分（`score`）**：**仅在重新独立校验 `BLIND FREEZE.json` 全部成员与摘要、且核验仓库外由主控签发、实现者不可写的独立批准凭证（`root:root`, `0444` 权限且明确包含评分授权与完整代码/设计/数据快照哈希）后启动**；在 Landlock 沙盒中只读封存清单列出的预测/边际/诊断文件与目标 `.txt` 标签并仅写 `score/`，输出规范化 UTF-8/LF JSON `score/report.json`（`sort_keys=True`、`allow_nan=False`、不含任何时间戳或非确定性字段）。
6. **全新受限独立复算与核验（`rescore` + `verify`）**：`rescore` 在另一全新隔离进程从同一 `BLIND FREEZE.json` 重新独立校验并重跑全部评分、Oracle 计算、诊断相关性与决策矩阵，**其 Landlock 规则明确拒读 `score/` 目录与 `score/report.json`**，仅写 `rescore/report.json`；只有 `verify` 进程同时读取两份报告，仅在 `score` 与 `rescore` 退出码均为 `0` 且 `score/report.json` 与 `rescore/report.json` **逐字节完全一致**（覆盖全部主表、Oracle 汇总与路线裁决输入）时，另写 `summary.json` 记录 `rescored=True`。任何不匹配立即报错停止并保留现场，严禁将任何分数回流至推理或选择。

**模型包严格闭合 Schema（交付白名单、精确存储字节校验与外部钉扎）**：
- 顶层键严格限定为 `{"model_state_dict", "input_spec", "config", "sha256_manifest"}`，拒绝任意额外字段、优化器状态或自定义元数据。
- `input_spec` 键严格限定为 `{"input_dim": int, "vocab_tokens": list[int]（严格递增无重复非空）, "has_node_attributes": False, "degree_feature_dim": 2}` 且 `input_dim == len(vocab_tokens) + 3`。
- `config` 键严格限定为 `{"kind": str, "seed": int, "variant_role": str}`，其中 `kind ∈ TRAINED_MODELS`、`seed ∈ {0, 1, 2}`、`variant_role ∈ {"trained", "bridge_running_bn"}`（仅 `plain_last_sum` 允许 `"bridge_running_bn"`）。
- `model_state_dict` 严格按 `kind` 精确匹配注册键集，并在封存与接收时逐张量断言：`type(t) is torch.Tensor`（无自定义属性 `not vars(t)`）、精确 `shape` 与 `dtype`、`layout == torch.strided`、`device.type == 'cpu'`、`requires_grad is False`、`not t.is_neg()`、`t.is_contiguous()`、`t.stride() == ref.stride()`、`t.storage_offset() == 0`、**`t.untyped_storage().nbytes() == t.numel() * t.element_size()`**（杜绝未注册额外存储字节）、全有限值；dtype 规则精确区分：权重与偏置为 `float32`，节点级 BN 浮点矩（`running_mean`/`running_var`）为 `float32`，`bridge_running_bn` 图级 BN 浮点矩为 `float32`，其余带图级 BN 的 `"trained"` 模型图级 BN 浮点矩为 `float64`，所有 BN `num_batches_tracked` 计数器为非负 `int64`，所有 `running_var >= 0`。
- 信任链与规范摘要格式：`sha256_manifest` 为对 `{k: v for k, v in bundle.items() if k not in ('sha256_manifest', 'model_state_dict')}` 的规范 UTF-8 JSON（`sort_keys=True, allow_nan=False`）字节流，依次追加按张量名升序的 `str((name, tuple(t.shape), str(t.dtype))).encode('utf-8')` 与 `t.detach().cpu().numpy().tobytes()` 所算 SHA-256；**并且推理与封存阶段必须同时比对源收据中登记的外部 `.pt` 文件 SHA-256**（绝不单凭包内自报哈希放行）。

### 2.3 三流独立确定性 RNG 与两阶段词表/初始化精确契约

针对每个 `(benchmark, source s, seed)`（`seed ∈ {0, 1, 2}`），使用三个互不干扰的确定性随机流（`seed_stride = 10007`）：
- `seed_trunk = seed * 10007 + 101`
- `seed_head = seed * 10007 + 202`
- `seed_train = seed * 10007 + 303`

严格锁定确定性后端：`torch.use_deterministic_algorithms(True)`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.backends.cudnn.benchmark = False`、`torch.backends.cudnn.deterministic = True`、训练权重 `float32`、CPU 数值库单线程。

**阶段间词表与初始化精确处理（解决留出独有词元导致的形状变化）**：
- 有序源域图名册按原始图 ID 升序排列，共 $n_s$ 张图（要求 $n_s \ge 3$ 且两类均存在）。
- **Stage 1（选轮阶段，Selection）**：
  - 划分：`perm = np.random.default_rng(seed_train).permutation(n_s)`；`cut = max(1, round(0.1 * n_s))`（Python 3 偶舍入）；`val_ids = perm[:cut]`（`len >= 1`），`train_ids = perm[cut:]`（要求 `len >= 2` 且两类均存在，且按 `batch_size=32`、`drop_last_singleton=True` 至少存在 1 个合法训练批，否则硬报错）。
  - 词表：仅在 `train_ids` 上拟合 `vocab_train`（仅出现在 `val_ids` 的词元映射至 OOV）。
  - 初始化：先用 `torch.manual_seed(seed_trunk)` 按层序初始化 $L$ 层 GIN 主干（所有 3 层模型在 Stage 1 内拥有**逐字节相同的初始主干权重**；1/2 层模型与前 1/2 层逐字节一致）；再用 `torch.manual_seed(seed_head)` 初始化读出头（`DualHead` 严格先初始化 `ext` 再初始化 `inv` 与 `attention`，使 `ext` 初始化序列对齐 `StdHead`）。
  - 批次洗牌：第 $e \in \{1,\dots,100\}$ 轮使用全新 CPU 生成器 `g_e = torch.Generator(device='cpu').manual_seed(seed_train + e)` 生成 `torch.randperm(len(train_ids), generator=g_e)`，按批大小 `32` 切片并丢弃末批长度为 `1` 的单例批（仅训练期丢弃；验证期包含全部 `val_ids`，进入 `eval()` 使用当前滑动 BN 缓冲）。
  - 选轮准则：按主预测 logits（单头为其 logits；`DualHead` 为 $z_{\text{ext}}+z_{\text{inv}}$；`Hop3Shared` 为 $\bar z = (z_1+z_2+z_3)/3$）计算 `val_correct`（使用 `float64` 边际 `m >= 0.0`）与纯主头交叉熵 `val_ce`（不含辅助损失项），按字典序 `(val_correct, -val_ce, -epoch)` 选定最优轮数 $E^\star \in \{1,\dots,100\}$。在最优检查点（`eval()`）上向 `source_diagnostics.json` 记录完整源内诊断：对全部 14 个训练模型（包括 `hop3_shared_*` 的 `head_1`/`head_2`/`head_3`/`unif` 全部 4 个输出，以及全部 3 个独立专家 `solo_hop1_sum`、`solo_hop2_sum`、`plain_last_sum`），均记录 `val_selected` 下的 `accuracy`、`roc_auc`（若 `val_ids` 仅含单类则记 JSON `null` 与 `"single_class_validation"`）与边际均方根 $\text{RMS}(m) = \sqrt{\frac{1}{n_{\text{val}}}\sum_i m_i^2}$；Stage 2 重训并校准完毕后再记录 `refit_full_source` 下的逐头全源 $\text{RMS}(m)$，并在 `hop3_shared_*` 与 `solo_hop_sum` 报告三头尺度比 `max(rms_l) / min(rms_l)`（若 `min(rms_l) == 0` 则记 JSON `null` 并附 `"zero_margin_rms"`，绝不除零）。`source_diagnostics.json` 严格封存于源端，推理进程通过 Landlock 拒读。
- **Stage 2（全源重训阶段，Refit）**：
  - 在全部 $n_s$ 张有序源图 `full_ids` 上重新拟合最终词表 `vocab_full`（注：若 `val_ids` 含独有词元，`vocab_full` 宽度可大于 `vocab_train`，故不宣称两阶段间第 1 层张量相同，而是保证**同一阶段内全部 14 个模型严格共享相同词表、相同初始主干前缀权重与相同每轮批次顺序**）。
  - 彻底重置随机流（重新以 `seed_trunk`、`seed_head` 初始化模型、重置 BN 状态与全新 Adam 优化器），在 `full_ids` 上运行恰好 $e = 1,\dots,E^\star$ 轮（每轮 `g_e = torch.Generator(device='cpu').manual_seed(seed_train + e)` 对 `full_ids` 洗牌，仅训练期丢弃长度 `1` 的末批）。
  - `plain_last_sum` 重训完毕进入 `eval()` 后，**先深拷贝一份保存为内部配对 BN 对照 `bridge_plain_running_bn`**（保留 `float32` 训练滑动图级 BN 缓冲），再对全部含图级 BN 的训练模型执行统一全源 `float64` 总体矩重校准。

---

## 3. 模型架构、因果对照边界与精确性质

### 3.1 共享骨干、读出头与图级 BN 校准细则

- **GIN 编码器（$L \in \{1,2,3\}$，宽度 `128`，`dropout=0.0`，无学习 $\varepsilon$）**：每层为 `Linear(w_in, 128) -> ReLU -> Linear(128, 128) -> ReLU -> NodeBN1d(128, eps=1e-5)` 作用于 $h_v + \sum_{u\sim v} h_u$。`Last-hop` 输出 $H^{(L)}$；`Uniform-JK`（$L=3$）输出逐节点均值 $(H^{(1)}+H^{(2)}+H^{(3)})/3$。
- **读出头定义**：
  - `StdHead(128)`（`33,538` 参）：`pool(H) -> Linear(128,128) -> GraphBN(128, eps=1e-5) -> ReLU -> Linear(128,128) -> L2Norm(eps=1e-12) -> Linear(128,2)`，其中 `pool` 为 `sum`、$S/\sqrt{n}$ 或 `mean`。
  - `MeanSumHead`（`33,538` 参，精确等参）：`mean(H) -> Linear(128,64) -> GraphBN(64)` 与 `sum(H) -> Linear(128,64) -> GraphBN(64)` 拼接为 128 维后接 `ReLU -> Linear(128,128) -> L2Norm(1e-12) -> Linear(128,2)`。
  - `HomogSumHead`（`33,026` 参，无图级 BN、少 `512` 参）：`sum(H) -> Linear(128,128, bias=False) -> ReLU -> Linear(128,128, bias=False) -> L2Norm(eps=1e-12) -> Linear(128,2, bias=True)`。
  - `DualHead`（`Ext 33,538 + Inv 66,434 = 99,972` 参）：`Ext` 为 `StdHead(sum)`；`Inv` 定义可学习注意力向量 $q \in \mathbb{R}^{128}$（以 `torch.randn(128)` 初始化），对单图节点算权重 $\alpha_v = \operatorname{softmax}_{v\in V}(h_v \cdot q / \sqrt{128})$，拼接 `[mean(H), sum_v alpha_v h_v, max_{-inf}(H)]`（384 维，最大值以 `initial=-inf` 初始化）后经 `Linear(384,128) -> LayerNorm(128, eps=1e-5) -> ReLU -> Linear(128,128) -> L2Norm(1e-12) -> Linear(128,2)`；主 logits 为 $z_{\text{ext}} + z_{\text{inv}}$。
  - `Hop3Shared`（`3 × 33,538 = 100,614` 参）：分别对 $H^{(1)}, H^{(2)}, H^{(3)}$ 接三个独立 `StdHead(128)`（全 `sum` 记 `hop3_shared_sum`，全 `mean` 记 `hop3_shared_mean`）；主 logits 为 $\bar z = (z_1 + z_2 + z_3)/3$；训练损失 $\mathcal{L}_{\text{hop3}} = \operatorname{CE}(\bar z, y) + \frac{1}{3}\sum_{\ell=1}^3 \operatorname{CE}(z_\ell, y)$。
- **全源 `float64` 图级 BN 重校准规则**：在全源域（全部 $n_s$ 张图等权、不丢弃任何样本）冻结 `eval()` 下运行一次单遍前向，对所有并行图级 BN 的预 BN 激活 $a$ 用 `torch.var_mean(a.double(), dim=0, correction=0)` 覆写其 `running_mean / running_var` 为 `float64`（覆盖 `StdHead`、`DualHead.ext`、`MeanSumHead` 的两个 64 维 BN、`Hop3Shared` 的全部三个头 BN 及 `solo_hop1/2`；节点级 BN 与 `num_batches_tracked` 保持不变；`HomogSumHead` 与 `DualHead.inv` 的 LayerNorm 无图级 BN）。推理时当图级 BN 缓冲为 `float64` 时，在 `float64` 中计算 `((a - running_mean) / sqrt(running_var + 1e-5) * weight + bias)` 再转回 `a.dtype`（完全复用 `v2` 已审定模式）。

### 3.2 引理 1（条件精确非连通拷贝不变性 — 完整边界版）

设 $G^{(k)}$ 为单图 $G$ 的 $k \ge 1$ 份互不相连副本（共享同一图归属，允许含孤立节点），在冻结确定性 `eval()` 编码器下，各副本节点局部度特征、邻域聚合与冻结节点 BN 输出完全相同，故 $\sum_{v\in V(G^{(k)})} h_v = k \sum_{v\in V(G)} h_v$。对 `HomogSumHead`，令 $u = W_2\operatorname{ReLU}(W_1 \sum_{v\in V(G)} h_v)$、$r = \|u\|_2$、$N_\varepsilon(u) = u / \max(r, \varepsilon)$（$\varepsilon = 10^{-12}$）。由无偏置线性映射与 $\operatorname{ReLU}$ 的正一阶齐次性，在实数算术下 $u(G^{(k)}) = k u$，且：
1. 若 $r = 0$，则 $N_\varepsilon(ku) = N_\varepsilon(u) = 0$，输出 logits $z(G^{(k)}) = z(G) = b_c$ 严格不变；
2. 若 $r \ge \varepsilon$，则 $kr \ge r \ge \varepsilon$，故 $N_\varepsilon(ku) = \frac{ku}{kr} = \frac{u}{r} = N_\varepsilon(u)$，输出 $z(G^{(k)}) = z(G)$ 严格不变；
3. **显式边界例外（$0 < r < \varepsilon$）**：当 $0 < r < \varepsilon$ 且 $k > 1$ 时，$\|N_\varepsilon(ku)\|_2 = \min(kr/\varepsilon, 1) > r/\varepsilon = \|N_\varepsilon(u)\|_2$，在带偏置分类层 $W_c N_\varepsilon(u) + b_c$ 下边际可能偏移甚至翻转硬标签（例如 $u=(\varepsilon/4)e_1,\ k=4$、分类器边际 $N_\varepsilon(u)_1 - 0.5$ 时边际从 $-0.25$ 翻至 $+0.5$）。  
4. **浮点敏感性区分**：上述引理针对实数算术成立；在 `float32` 矩阵乘与求和归约中，求和顺序仍可能引入微小漂移并在近零边际处导致实测翻转。因此真实目标 4× 复制探针须同时报告原始翻转计数、样本总数、最小 $|m|$、处于 $0 < r < \varepsilon$ 区间的图数（`sub_eps_count`）以及最大边际绝对漂移，且任何非零翻转均如实记为诊断发现（绝不用四舍五入的 `0.00%` 冒充零翻转证明）。$\square$

### 3.3 全部 14 个训练模型（+ 1 桥接 + 1 评分端组合）及因果解释边界

| 编号 | 模型键 (`kind`) | 模块 | 深度/聚合 | 读出头 | 损失 | 活跃参数总数（不含 BN 缓冲） |
|---:|---|---|---|---|---|---:|
| 1 | `plain_last_sum` | A & C | 3 层 Last | `StdHead(sum)` | 单 CE | `128F + 116,994` |
| 1b | `bridge_plain_running_bn` | 内部 BN 桥接 | 同 #1 校准前深拷贝 | `StdHead(sum)`（滑动 BN） | 零额外拟合 | `128F + 116,994` |
| 2 | `plain_jk_sum`（主对照分子） | A & B | 3 层 Uniform-JK | `StdHead(sum)` | 单 CE | `128F + 116,994` |
| 3 | `dual_last_noaux` | A | 3 层 Last | `DualHead` | 主 CE ($\lambda=0$) | `128F + 183,428` |
| 4 | `dual_jk_noaux` | A | 3 层 Uniform-JK | `DualHead` | 主 CE ($\lambda=0$) | `128F + 183,428` |
| 5 | `dual_last_aux` | A | 3 层 Last | `DualHead` | 主 CE + $0.5$ 双辅损 | `128F + 183,428` |
| 6 | `dual_jk_aux` | A | 3 层 Uniform-JK | `DualHead` | 主 CE + $0.5$ 双辅损 | `128F + 183,428` |
| 7 | `plain_jk_sqrt_n` | B | 3 层 Uniform-JK | `StdHead(sum/√n)` | 单 CE | `128F + 116,994` |
| 8 | `plain_jk_mean` | B | 3 层 Uniform-JK | `StdHead(mean)` | 单 CE | `128F + 116,994` |
| 9 | `plain_jk_mean_sum` | B | 3 层 Uniform-JK | `MeanSumHead` | 单 CE | `128F + 116,994` |
| 10 | `plain_jk_homog_sum` | B | 3 层 Uniform-JK | `HomogSumHead` | 单 CE | `128F + 116,482` |
| 11 | `hop3_shared_sum` | C | 3 层逐跳 $H^{(1..3)}$ | 3 × `StdHead(sum)` | $\operatorname{CE}(\bar z) + \frac{1}{3}\sum_\ell \operatorname{CE}(z_\ell)$ | `128F + 184,070` |
| 12 | `hop3_shared_mean` | C | 3 层逐跳 $H^{(1..3)}$ | 3 × `StdHead(mean)` | $\operatorname{CE}(\bar z) + \frac{1}{3}\sum_\ell \operatorname{CE}(z_\ell)$ | `128F + 184,070` |
| 13 | `solo_hop1_sum` | C | 1 层 Last | `StdHead(sum)` | 单 CE | `128F + 50,434` |
| 14 | `solo_hop2_sum` | C | 2 层 Last | `StdHead(sum)` | 单 CE | `128F + 83,714` |
| C3 | `solo_hop_sum`（评分端组合） | C | 独立 1/2/3 层（#13, #14, #1） | 各自 `StdHead(sum)` | 零额外拟合 | `384F + 251,142`（同 $F$ 含复用 #1） |

**因果解释边界（严禁过度归因）**：
- `bridge_plain_running_bn` 仅隔离 `v2.1` 单次重训中**图级 BN 全源重校准 vs 训练期滑动 BN** 的内部配对效应，不作为历史 `v1.1/v2` `ref_plain_gin` 的精确复现（因历史版含额外占流初始化与单流耦合洗牌）。
- Module A 为 2×3 架构设计：在固定架构内比较 `Last vs JK`，在固定深度聚合内比较 `Dual-noaux vs Plain`（同时改变容量与池化）以及 `Dual-aux vs Dual-noaux`（辅助损失嵌套于 `DualHead` 内）。
- Module B 中 `sum`、`sqrt_n`、`mean` 在相同 `StdHead` 初始化下精确隔离池化缩放因子；`MeanSumHead` 改变分支连接结构；`HomogSumHead` 额外去掉图级 BN、两层偏置与 512 参数。
- Module C 中 `hop3_shared_*` 与 `solo_hop_sum` 同时改变共享主干、优化损失、选轮检查点与总容量；逐跳辅助损失鼓励各跳胜任，但并不自动保证每跳独立高准或方向一致（需事后查 `source_diagnostics.json` 验证）。

**去重总拟合与封存逻辑规模**：`6` 基准 × `4` 源 × `3` 种子 = `72` 源/种子单元；`72 × 14 = 1,008` 个训练模型（`2,016` 次选轮/重训轨迹，零 OOF 折）+ `72` 桥接导出 = `1,080` 模型包；`6 × 12 × 3 = 216` 迁移单元；`216 × 15 = 3,240` 模型×单元评测。

---

## 4. 唯一规范边际传输、严格嵌套离散菜单 Oracle 与无标签诊断

### 4.1 唯一规范 `float64` 边际与传输校验契约

1. **原始边际计算**：所有模型在盲推理阶段先将两类 logits 转为 `float64`，计算有限原始边际 $m_i = z_{i,1}^{\text{f64}} - z_{i,0}^{\text{f64}}$（`hop3_shared_*` 同步导出 3 列矩阵 $M \in \mathbb{R}^{n \times 3}$ 对应跳序 `(1, 2, 3)`）。
2. **唯一组合算术路径（训练选轮、推理、评分、复算完全一致）**：
   - 均匀基线 $u=(1/3,1/3,1/3)$：`m_unif = ((m_1 + m_2) + m_3) / 3.0`（左结合加法后单次除以 `3.0`）；
   - 离散网格点 $w=(k_1/20, k_2/20, k_3/20) \in \Delta_2^{(20)}$：`m_w = (((k_1 * m_1) + (k_2 * m_2)) + (k_3 * m_3)) / 20.0`（整型分子相乘、左结合加法后单次除以 `20.0`，断言全有限）。
3. **单一指标契约（消除 `m>=0` 与 `expit(m)>=0.5` 冲突）**：
   - 硬分类：严格使用 `y_hat = (m >= 0.0)`（IEEE-754 下正负零均判正类）；由此直接计算 `accuracy`、`recall_0`、`recall_1`、`balanced_accuracy`、`positive_rate`（全部基于布尔 `y` 与布尔 `y_hat`）。
   - `roc_auc`：直接在**未变换的 `float64` 原始边际 `m`** 与布尔标签 `y` 上按严格平局给半（`0.5`）计算（避免 $|m|>37$ 与 $-10^{-18}$ 处 `expit` 舍入失真）。
   - `nll` 与 `15-bin ece`：仅此两项取自 `sfgda.metrics.binary_metrics(y, expit(m), threshold=0.5, bins=15)`（保留 `1e-15` NLL 概率截断与正类概率 15 箱定义）。
   - 缺失类保护：若任何目标域意外仅含单类，所有依赖两类的指标记 JSON `null`，评分器直接中止 AUC 依赖 Oracle 与决策判定并输出明确状态 `"indeterminate_single_class_target"`（绝不以 `0` 替代、绝不静默丢弃方向）；非有限 `NaN/Inf` 一律硬报错。
4. **双绑定盲传输校验**：
   - 每模型/单元继续输出 `sfgda.predictions.save_predictions` 标准概率文件 `pred.npz`（`scores = expit(m_primary)`）；
   - 同步输出受 SHA-256 哈希钉扎的专用边际文件 `margins.npz`，强制校验精确有序 `ids`、`unit`、`checkpoint`、`kind`、`hop_order`（单输出为 `(0,)`，`hop3` 为 `(1,2,3)`）、`dtype == float64`、形状 `(n,)` 或 `(n,3)`、全有限，以及 `np.array_equal(pred_scores, expit(m_primary))`；`copy_probe.npz` 与 `diagnostics.json` 同样纳入外部摘要钉扎。任一字段篡改、行交换、漏项或重复均在触碰标签前直接阻断。

### 4.2 严格嵌套的 4 层级离散菜单 Oracle Headroom（仅由独立评分器在 `BLIND FREEZE` 后计算）

**离散菜单 $\mathcal{W}$**：$\Delta_2^{(20)} = \{(k_1/20, k_2/20, k_3/20) : k_\ell \in \mathbb{Z}_{\ge 0},\ \sum k_\ell = 20\}$（231 点）并精确均匀点 $u = (1/3, 1/3, 1/3)$，共 **232 个确定性候选**（$20$ 不能被 $3$ 整除，故 $u$ 唯一不重合）。
> **严格宣称边界（仅限规范 `float64` 232 点菜单）**：在本菜单上的最大化值仅是**按 §4.1 规范 `float64` 算术求值的这 232 个原始边际候选在所测冻结专家上的精确上限**。因 `float64` 临近零点的舍入可改变符号平局（例如极端小量 $2^{-60}$ 处 `float64` 菜单准确率可高于实数连续单纯形最优值），**本实验不对实数连续单纯形 $\Delta_2$ 最优值作上/下界宣称**（仅引理 2 在实数算术下对单张图的单图准确率精确成立）。所有 Oracle 指标仅使用盲封存的原始边际分 `m`（不做任何源端 RMS 缩放；`source_diagnostics.json` 仅作事后核验各跳源验证能力与边际尺度比之用）。

**精确有理数比较与三套独立全序并列决胜（与 `plan.json` 逐项完全一致）**：
- 每单元 `Acc(w)` 用精确有理数 `Fraction(correct_count, n)` 表示；`AUC(w)` 用精确有理数 `Fraction(twice_wins, 2 * n_pos * n_neg)` 表示（平局加 1 分子、正负对数乘 2 分母）；
- 候选权重到均匀点的 $L_1$ 距离 $\|w - u\|_1 = |w_1 - 1/3| + |w_2 - 1/3| + |w_3 - 1/3|$ 用精确 `Fraction` 计算（$u$ 距离恒为 `0`，严格最小）；
- 字典序决胜键：对网格点用整型元组 `(k_1, k_2, k_3)`（$u$ 因距离 `0` 已在上一级唯一胜出）。
- 三套完整决胜键（跨 `global`/`source_fixed`/`domain` 以及 `dir_mean` 严格复用对应键序）：
  - **Suite U-Acc**（及 `dir_mean_acc`）：`("exact_acc_desc", "exact_auc_desc", "exact_l1_to_unif_asc", "lex_int_tuple_asc")`；
  - **Suite U-AUC**（及 `dir_mean_auc`）：`("exact_auc_desc", "exact_acc_desc", "exact_l1_to_unif_asc", "lex_int_tuple_asc")`；
  - **Suite S-CellSafe**（及 `dir_mean_safe`）：`("exact_utility_desc", "exact_min_delta_acc_auc_desc", "exact_delta_acc_desc", "exact_l1_to_unif_asc", "lex_int_tuple_asc")`。

**两套严格嵌套的 4 层级上限体系**（对每个基准 $b$、专家家族 $E$、种子 $s_{\text{seed}}$，在 4 个嵌套作用域上评估：**`unif`** $\subseteq$ **`global`** [12 方向共享 1 权重] $\subseteq$ **`source_fixed`** [每个源 $s$ 的 3 个目标方向共享 1 权重，剥离源检查点混杂！] $\subseteq$ **`domain`** [单迁移单元 $s\to t$ 独立权重]）：

1. **Suite U（无约束单指标嵌套上限）**：
   - 在作用域 $\mathcal{C}$ 内按 Suite U-Acc 键最大化精确平均 Acc，得 `acc_unif <= acc_glob <= acc_src <= acc_dom`；
   - 在作用域 $\mathcal{C}$ 内按 Suite U-AUC 键最大化精确平均 AUC，得 `auc_unif <= auc_glob <= auc_src <= auc_dom`；
   - **纯目标依赖单指标机会（固定源检查点，先按 3 种子取基准均值）**：$A_{E,b} = \overline{\text{Acc}}(\text{dom\_acc}) - \overline{\text{Acc}}(\text{src\_acc}) \ge 0$，$C_{E,b} = \overline{\text{AUC}}(\text{dom\_auc}) - \overline{\text{AUC}}(\text{src\_auc}) \ge 0$（同时单独报告源检查点贡献 `src - glob >= 0`）。
2. **Suite S（逐单元双指标联合安全嵌套上限 — 全部层级采用同一安全约束）**：
   - 对任意作用域 $\mathcal{C}$，定义**逐单元安全可行集** $\mathcal{W}_{\text{safe}}(\mathcal{C}) = \{w \in \mathcal{W} : \forall c \in \mathcal{C},\ \text{Acc}_c(w) \ge \text{Acc}_c(u) \land \text{AUC}_c(w) \ge \text{AUC}_c(u)\}$。因 $u \in \mathcal{W}_{\text{safe}}(\mathcal{C})$，故恒非空且严格嵌套：$\mathcal{W}_{\text{safe}}(\text{glob}) \subseteq \mathcal{W}_{\text{safe}}(\text{src}) \subseteq \mathcal{W}_{\text{safe}}(\text{dom})$！
   - 在全部层级上统一按 Suite S-CellSafe 键最大化同一联合效用函数：
     $$U_{\mathcal{C}}(w) = \frac{1}{2|\mathcal{C}|}\sum_{c\in\mathcal{C}}\Big[\big(\text{Acc}_c(w) - \text{Acc}_c(u)\big) + \big(\text{AUC}_c(w) - \text{AUC}_c(u)\big)\Big].$$
   - **嵌套定理保证**：对每个种子均有 $0 = U(\text{unif}) \le U(\text{glob\_cellsafe}) \le U(\text{src\_cellsafe}) \le U(\text{dom\_cellsafe})$ 恒成立，因而跨 3 种子基准均值 $\overline{U}_{\text{src},E,b}$ 与 $\overline{U}_{\text{dom},E,b}$ 同样满足 $0 \le \overline{U}_{\text{src},E,b} \le \overline{U}_{\text{dom},E,b}$！
   - 由此定义**无负值、无越界、聚合顺序唯一**的核心诊断量：
     - 域级逐单元安全总 Acc 增量：$S_{E,b} = \overline{\text{Acc}}(\text{dom\_cellsafe}_{E,b}) - \overline{\text{Acc}}(\text{unif}_{E,b}) \ge 0$；
     - **纯目标依赖安全效用净增量**（按逐单元贡献分解，跨 12 方向×3 种子均值精确还原基准量）：对单单元 $c=(s\to t, \text{seed})$ 定义 $u^{\text{adapt}}_c = U_c(w^\star_{\text{dom}}(c)) - U_c(w^\star_{\text{src}}(s, \text{seed}))$，则基准均值 $U^{\text{adapt}}_{E,b} = \frac{1}{36}\sum_c u^{\text{adapt}}_c = \overline{U}_{\text{dom},E,b} - \overline{U}_{\text{src},E,b} \ge 0$；
     - **基准级源端安全效用份额（明确定义为均值之比）**：$R^{\text{src\_share}}_{E,b} = \overline{U}_{\text{src},E,b} / \overline{U}_{\text{dom},E,b} \in [0, 1]$（仅当总分母 $\overline{U}_{\text{dom},E,b} > 0$ 时定义；分母为 $0$ 时记 JSON `null` 且份额谓词为 `False`）。
3. **跨种子方向统一上限（`dir_mean`，剥离单种子过拟合，单列汇报）**：
   - 对每个方向 $s\to t$ 先将每个候选 $w \in \mathcal{W}$ 的 3 个种子精确 Acc 与精确 AUC 取均值，再在均值上分别按 Suite U-Acc、Suite U-AUC 及 Suite S-CellSafe 键运行 `dir_mean_acc`、`dir_mean_auc` 以及均值级双指标安全 `dir_mean_safe`（明确标注为 3 种子均值级安全，与逐单元嵌套 Suite S 区分）。
4. **单图级跳选上限（`graph_oracle` — 引理 2 连续单纯形精确上限）**：
   - **引理 2（单图连续单纯形 Acc 等价性，已由独立复核全部 250 穷举案例验证通过）**：在 $\hat y(m)=\mathbf{1}\{m\ge 0\}$ 下，$\exists w\in\Delta_2:\hat y(w^\top m_i)=y_i \iff \exists\ell\in\{1,2,3\}:\hat y(m_{i,\ell})=y_i$。由此定义 $\text{Acc}^{\text{graph-oracle}} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\{\exists\ell:\hat y_{i,\ell}=y_i\}$（满足恒等式 `1 - all_wrong_rate = all_correct_rate + disagree_rate`）与 $G_{E,b} = \overline{\text{Acc}}^{\text{graph-oracle}} - \overline{\text{Acc}}(\text{unif}) \ge 0$。
   - **严格独占纠错事件（显式要求纠正均匀基线错误）**：记三跳硬判分歧 $D_i = \mathbf{1}\{\neg(\hat y_{i,1}=\hat y_{i,2}=\hat y_{i,3})\}$；定义跳 $\ell$ 的**严格独占均匀纠错**事件（`sole_correct_uniform_rescue`）：
     $$E_{i,\ell}^{\text{rescue}} = \mathbf{1}\big\{\hat y_{i,\ell}=y_i \ \land\ (\forall j\ne\ell,\ \hat y_{i,j}\ne y_i) \ \land\ \hat y_{i,\text{unif}}\ne y_i\big\}$$
     （三跳严格互斥、蕴含 $D_i=1$ 且排除均匀均值本已判对的图如 `(3,-1,-1), y=1`；同时另存不要求 `unif` 错的 `sole_correct` 作为描述性附栏）。在指定方向 $d$ 上将 3 种子事件计数池化除以池化分歧计数：$\text{ex\_rate}_{E,b}(d,\ell) = (\sum_{\text{seed},i} E_{i,\ell}^{\text{rescue}}) / (\sum_{\text{seed},i} D_i)$（若分母为 0 或极性平坦则记 JSON `null` 且对应谓词为 `False`）。

### 4.3 逐字节确定性无标签结构、漂移、重尾与复制探针定义

1. **无标签目标域结构摘要与推理端 OOV**：`prepare_shards` 对每张非空简单图（节点数 $N\ge 1$，唯一无向边数 $M\ge 0$）计算单图平均度 $2M/N$、单图密度 $2M/[N(N-1)]$（$N=1$ 时为 `0.0`），并在各域独立取等权均值；节点级 `token_oov_rate = oov_nodes / total_nodes` 仅在 `infer_target` 中按对应源模型交付的 `input_spec.vocab_tokens` 计算。
   - **无标签极性排序（协调器在盲封存时从独立域摘要导出，绝不跨推理进程暴露其他域）**：`node` 偏移按域平均节点数排序、`edge` 偏移按域平均唯一无向边数排序（并列按较小域 ID 排前），记最大域 $d_{\max}(b)$、最小域 $d_{\min}(b)$；若四域均值完全相等则记 `"flat_unsupported"`。定义压缩极端方向 $c_{\text{comp}}(b)=(d_{\max}(b)\to d_{\min}(b))$、膨胀极端方向 $c_{\text{exp}}(b)=(d_{\min}(b)\to d_{\max}(b))$。
2. **明确模型-诊断映射**：
   - **逐层节点漂移**：对 `plain_last_sum`、`plain_jk_sum`、`hop3_shared_sum`、`hop3_shared_mean`、`solo_hop1_sum`、`solo_hop2_sum` 共 6 个模型，提取各层（$1..\!L$）第二 ReLU 后、节点 BN 前激活 $a_{v,j}^{(\ell)}$，相对冻结节点 BN 缓冲 $(\mu_s, v_s, \varepsilon=10^{-5})$ 在 `float64`（`correction=0`）下定义标准化残差 $u_{v,j}^{(\ell)} = (a_{v,j}^{(\ell)} - \mu_{s,j}^{(\ell)}) / \sqrt{v_{s,j}^{(\ell)} + 10^{-5}}$，并计算：
     - 池化节点通道均值漂移 $\mu_\ell = \sqrt{\frac{1}{128}\sum_{j=1}^{128} \frac{(\mu_{t,j}-\mu_{s,j})^2}{v_{s,j}+10^{-5}}}$；
     - 严格正几何平均 SD 比率 $r_{\text{geom},\ell} = \exp\!\big(\frac{1}{256}\sum_{j=1}^{128}\log\frac{v_{t,j}+10^{-5}}{v_{s,j}+10^{-5}}\big)$、聚合 SD 比率 $r_{\text{agg},\ell} = \sqrt{\frac{\sum_j v_{t,j}+10^{-5}}{\sum_j v_{s,j}+10^{-5}}}$ 及零方差通道数 `zero_var_channels`；
     - 逐图截断/未截断标准化 RMS $S_{i,\ell}^{\text{clip}} = \sqrt{\text{mean}_{v\in V_i,\,j=1..128}\min((u_{v,j}^{(\ell)})^2, 25.0)}$ 与 $S_{i,\ell}^{\text{raw}} = \sqrt{\text{mean}_{v\in V_i,\,j=1..128} (u_{v,j}^{(\ell)})^2}$，取全目标图**中位数**（偶数样本取中间两值均值）与**均值**；
     - **跨全家族统一相对超额漂移 $e_\ell$**：对 `hop3_shared_sum`、`hop3_shared_mean`（及 `plain_last_sum`、`plain_jk_sum`），取该 3 层检查点自身第 $1,2,3$ 层中位数 $S_{\text{med},1..3}^{\text{clip}}$ 计算 $e_\ell = \log(S_{\text{med},\ell}^{\text{clip}}+10^{-6}) - \operatorname{median}_{j\in\{1,2,3\}}\log(S_{\text{med},j}^{\text{clip}}+10^{-6})$；对 `solo_hop_sum` 家族，取三个独立成员各自的**末层**中位数（`solo_hop1_sum` 第 1 层、`solo_hop2_sum` 第 2 层、`plain_last_sum` 第 3 层）按完全相同的对数中心化公式计算 `solo_terminal_e_l`。
   - **图级读出漂移与双杠杆率**：对上述 6 个模型的每个图级 BN 头（`hop3_shared_*` 分别记录 `head_1/2/3`），在预图 BN 激活 $a_i$ 上相对冻结 `float64` 图级 BN 缓冲计算 $\mu_G$、SD 比率 $r_G = \sqrt{\frac{\sum_j v_{t,j}+10^{-5}}{\sum_j v_{s,j}+10^{-5}}}$、$|\log r_G|$，以及两种明确区分的前 1% 杠杆率（取 $k = \max(1,\lceil n/100\rceil)$ 张图，并列按较小图 ID；总散度 $T = \sum_i \|a_i-\bar a\|_2^2 = 0$ 时记 JSON `null` 并附 `"zero_total_scatter"`）：
     - `scatter_leverage_top1pct`：$\|a_i-\bar a\|_2^2$ 最大的 $k$ 张图占总散度 $T$ 之比；
     - `size_leverage_top1pct`：`num_nodes` 最大的 $k$ 张图（并列按更大无向边数 $M$ → 更小 `gid`）占总散度 $T$ 之比。
   - **4× 拷贝探针**：在同一授权推理通道内对 `plain_jk_homog_sum`、`dual_last_aux`（`inv` 分支）、`dual_jk_aux`（`inv` 分支）分别执行 $k=4$ 非连通拷贝前向（共享单图归属），记录原始翻转数、样本总数 `n`、最小 $|m|$、`sub_eps_count`（对全部三个模型统一记其各自 `L2Norm(eps=1e-12)` 前倒数第二层向量满足 $0 < \|u_i\|_2 < 10^{-12}$ 的图数）与最大 $|\Delta m|$。
   - **解封后描述性方向相关性（严格标注探索性、不可推论单图路由）**：对每个 `(benchmark, family, hop)`，先按 12 个方向各自对 3 个种子取均值（若某方向任一种子缺失有效信号或结果则整方向排除，记 `valid_count`），其中适配效用目标列采用逐单元贡献 $u^{\text{adapt}}_c = U_c(w^\star_{\text{dom}}(c)) - U_c(w^\star_{\text{src}}(s,\text{seed}))$ 的方向 3 种子均值（12 方向均值精确还原基准 $U^{\text{adapt}}_{E,b}$）；再用平均秩计算无标签信号（`med_clip_l`, `e_l` / `solo_terminal_e_l`, `mu_G`, `abs_log_r_G`, `scatter_leverage_top1pct`, `size_leverage_top1pct`, `hop_disagree`）与对应 `hop_l` 误差/AUC、`dom_cellsafe` 权重 $w^\star_\ell$ 及方向均值 $u^{\text{adapt}}_{s\to t}$ 的 Spearman 相关；若 `valid_count < 3` 或任一向量为常数（`ptp == 0`），返回 JSON `null` 并附 `null_reason` 与 `valid_count`，严禁输出 `NaN`。

---

## 5. 确定性四分支研究路线裁决矩阵（与 `plan.json` 逐项同构）

本裁决**仅用于内部开发路线选择，不具备任何确认池解锁权限**。全部比较在精确有理数率空间 `[0, 1]` 内完成（零浮点舍入边界误差；显示时再乘 100 报百分点），跨 6 基准均值仅作开发期路线统计量（不作为跨集总榜分数）。

定义基准 $b \in \{1..6\}$ 的后验诊断冻结上界 **`BestFrozen[b]`**：在 Module A∪B 全部 **10 个去重冻结训练模型**（不含 `bridge_plain_running_bn` 与 Module C 专家）中，按最高精确基准 Acc → 最高精确基准 AUC → 固定键序选出唯一代表；记 $V_{E,b} = \overline{\text{Acc}}(\text{dom\_cellsafe}_{E,b}) - \overline{\text{Acc}}(\text{BestFrozen}[b])$。各专家家族在 `plan.json` 中固定顺序为 `("hop3_shared_sum", "hop3_shared_mean", "solo_hop_sum")`。

按严格优先级 `1 → 2 → 3 → 4` 判定（若任一基准触发 `"indeterminate_single_class_target"` 则直接输出 `"INDETERMINATE"`）：

1. **`PATH_1_DOMAIN_HOP_TTA`**（单一专家家族 $E$ 独立满足全部四项，不混拼家族）：
   $$\Big(\#\{b: S_{E,b} \ge 0.02\} \ge 4 \ \lor\ \overline{S}_E \ge 0.02\Big) \ \land\ \Big(\overline{U}^{\text{adapt}}_E \ge 0.01\Big) \ \land\ \Big(\overline{A}_E \ge 0.01 \land \overline{C}_E \ge 0.005\Big) \ \land\ \Big(\#\{b: V_{E,b} > 0\} \ge 4\Big).$$
   若多家族达标，全部列出并按固定家族序选代表。
2. **`PATH_1_INSTANCE_HOP_ROUTING`**（分支 1 未命中，且存在单一专家家族 $E$ 在至少 `4/6` 个**同一批基准** $b$ 上同时满足）：
   $$G_{E,b} \ge 0.05 \ \land\ \text{extreme\_polarity}(b) \ne \text{"flat\_unsupported"} \ \land\ \forall d \in \{c_{\text{comp}}(b), c_{\text{exp}}(b)\},\ \forall \ell \in \{1, 3\},\ \text{ex\_rate}_{E,b}(d, \ell) \ge 0.03.$$
3. **`KILL_DISCRETE_HOP_MENU_PIVOT`**（分支 1、2 均未命中，且满足以下二选一；**明确限定于所测冻结专家与 232 点离散原始边际菜单**）：
   $$\Big(\forall E,\ \#\big\{b : U^{\text{adapt}}_{E,b} < 0.005 \ \lor\ \big(R^{\text{src\_share}}_{E,b} \ne \text{null} \land R^{\text{src\_share}}_{E,b} \ge 0.80\big)\big\} \ge 4\Big)$$
   $$\lor\ \Big(\#\big\{b : \forall E,\ V_{E,b} \le 0\big\} \ge 4\Big).$$
4. **`MIXED_SIGNAL_INSPECT`**（全部 6 基准完整有效且分支 1–3 均未触发时的默认分支）。

---

## 6. 合成测试与 SOP 必检清单

实现代码须在远端 CPU/GPU 上通过全部共享单测与本版合成/负向测试，方可进入全新上下文独立 Tier-1 逐行复核：
1. **三流 RNG 与两阶段词表隔离单测**：含留出独有词元（`held-out-only token`）、小源域 `n ∈ {3, 25, 33}`、缺训练类硬报错、单类验证集（`val_auc=null` 仍正常选轮）测试；验证同一阶段内全部 3 层模型主干初始权重逐字节相同、`solo_hop1/2` 前缀逐字节一致、`DualHead.ext` 对齐 `StdHead` 且同阶段批次洗牌一致。
2. **精确参数计数与图级 BN 校准单测**：断言全部 14 模型参数量与 §3.3 精确公式零误差一致；验证 `StdHead`、`DualHead.ext`、`MeanSumHead` 双 64 维 BN、`Hop3Shared` 三头 BN、`solo_hop1/2` 的全源 `float64` 总体矩校准（含常数通道与末批单例）精确等于直接全批计算，且 `bridge_plain_running_bn` 保留校准前 `float32` 缓冲。
3. **引理 1 完整五区段与浮点敏感性单测**：测试 $r \in \{0, \varepsilon/4, \varepsilon/2, \varepsilon, 2\varepsilon\}$ 与 $k \in \{1, 4\}$，验证 $r=0$ 与 $r\ge\varepsilon$ 精确不变、$0<r<\varepsilon$ 出现预期尺度敏感并正确计数 `sub_eps_count`；验证孤立节点与零边图无 NaN。
4. **规范边际契约、引理 2 与严格嵌套 Oracle 单测**：验证 `(-1e-18, 0)` 与 `(38, 39)` 上直接 `m>=0` 与未变换 `m` 的 AUC 精确正确；在独立暴力枚举上验证精确 `Fraction` 比较、三套独立全序并列决胜、嵌套定理 `0 <= U_glob <= U_src <= U_dom`、`Acc_unif <= Acc_glob <= Acc_src <= Acc_dom`、`AUC_unif <= AUC_glob <= AUC_src <= AUC_dom`、R1 两个反例与 R2 Blocker 1 并列路由反例（`(-1,3,3),(3,-3,-3),(1,3,3),(2,-3,-3)`）在精确决胜序下一致无歧义；验证 `R_src_share` 为基准均值之比、逐单元 $u^{\text{adapt}}_c$ 均值精确还原 $U^{\text{adapt}}_{E,b}$、`sole_correct_uniform_rescue` 排除 `(3,-1,-1), y=1`、以及决策矩阵全部 4 分支 + `"INDETERMINATE"`、严格不等号边界（如 `U_adapt == 1/200` 不触发 `< 5/1000`）、零分母、重叠分支与多家族达标。
5. **SOP 六角色 Landlock 隔离、存储字节检验、单任务标签微扰与逐字节复算单测**：验证嵌套模型包 Schema 拒收额外字段、篡改张量、错误角色与**带多余底层存储字节的切片张量（如 516 字节伪装 512 字节）**；**逐角色验证 Linux Landlock 真实拒读**：`prepare_shards` 拒读未授权路径、`train_source` 拒读他域分片/标签与原始目录、`infer_target` 拒读原始目录/全部 `.txt` 标签/他域分片/他模型/`source_diagnostics.json`、`freeze` 拒读原始目录与全部 `.txt` 标签、`rescore` 拒读 `score/report.json`；验证单任务固定源下扰动目标标签完全不改变盲封存预测与无标签诊断；验证编码置换不变性与统一容量预处理；验证端到端 6 基准联合 `BLIND FREEZE` → 独立评分 → 新进程逐字节复算 `rescored=True`、篡改单字节阻断以及双 RTX 4080 SUPER 确定性一致。
