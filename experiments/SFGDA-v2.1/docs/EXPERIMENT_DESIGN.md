# SFGDA-v2.1 实验预注册设计（R3）

**状态**：R3 已定稿（闭合两轮独立设计复核 `ctx_be4c32a5a56d` 与 `ctx_14b4323a1d92` 全部阻塞项），进入远端 Tier-1 实现、合成/Landlock 单测、全新上下文独立源码复核 `VERDICT: PASS` 与主控仓库外签批阶段。

完整数学定义、引理证明、精确参数审计、嵌套 Oracle 定理与四分支裁决公式见 [DESIGN_DRAFT_CN.md](DESIGN_DRAFT_CN.md)。

---

## 1. 唯一固定主对照、核心可证伪问题与探索边界

- **实验定位**：开发期纯净底座定标与离散菜单多跳上限诊断（Dev Calibration & Discrete-Menu Oracle Headroom Study），采用 **3 配对种子（`0, 1, 2`）**（相对 `docs/baseline.md` 主比较的 5 种子口径作快速定标偏离，**仅产出开发探索结论，不作确认性或 SOTA 宣称**）。`Mutagenicity` 曾在 `v1`/`v1.1`/`v2` 中查看过目标成绩；同数据集 `Node` 与 `Edge` 划分共享底层图且 12 方向复用模型与目标集。
- **唯一固定主对照（Primary Fixed Contrast）**：在全部 6 个 `(dataset, shift)` 基准上，比较统一全源 `float64` 图级 BN 校准与三流独立 RNG 下的 **`plain_jk_sum` 相对 `plain_last_sum`**（主指标为配对 Accuracy，次指标为未变换 `float64` 原始边际分 ROC-AUC）。所有由目标标签选出的 `BestFrozen[b]`、离散菜单权重、Oracle 上限与路线裁决均为盲封存后的开发诊断量。
- **核心问题 Q1（纯净底座与尺度分解）**：通过 2×3 架构设计（`{Last, Uniform-JK} × {Plain sum, Dual λ=0, Dual λ=0.5}`，外加校准前深拷贝内部 BN 对照 `bridge_plain_running_bn`）与 5 种纯净 `Plain-JK` 读出尺度对照（`sum`、$S/\sqrt{n}$、`mean`、精确等参 `mean+sum`、正齐次无偏置 `homog_sum`），测清冻结多跳与计数归一化底座的真实表现。
- **核心问题 Q2（严格嵌套离散菜单多跳适配上限）**：在 `hop3_shared_sum`、`hop3_shared_mean` 与独立组合 `solo_hop_sum` 三套多跳专家体系上，于 6 基准联合 `BLIND FREEZE` 后由独立评分器在按规范 `float64` 求值的 232 点离散原始边际菜单 $\mathcal{W} = \Delta_2^{(20)} \cup \{u\}$ 上计算严格嵌套的 4 层级上限（`unif` $\le$ `global` $\le$ `source_fixed` $\le$ `domain`，仅表征该离散菜单在所测冻结专家上的精确上限，不对实数连续单纯形最优值作界宣称），彻底剥离“源检查点固定权重收益”与“纯目标依赖适配机会”，并计算单图级精确 Acc 上限 `graph_oracle`（引理 2）与零额外训练成本的抗重尾无标签漂移描述性相关性。

---

## 2. 数据集、确认池隔离与六角色最小权限边界

- **本轮开发定标范围（硬性全 6 基准联合封存屏障，3 种子 `0..2`）**：
  - `Mutagenicity`（`node`, `edge`，`node_labels`，类别 `(0, 1)`）
  - `NCI1`（`node`, `edge`，`node_labels`，类别 `(0, 1)`）
  - `PROTEINS`（`node`, `edge`，`node_labels`，类别 `(1, 2)`）
- **确认池 100% 封锁**：上述三集本轮记为开发/定标集，后续不再作零触碰确认集；`FRANKENSTEIN`、`ogbg-molhiv`、`DD`（及未来外部新数据集）在全部角色与路径中严格拒读。
- **外部钉扎与最小权限交付**：
  - 受信任预处理除核验 `sfgda/index_sha256.json` 外，显式钉扎全部原始 TU 文件（`_A.txt`, `_graph_indicator.txt`, `_node_labels.txt`, `_graph_labels.txt`）SHA-256 与有序 `roster.json`。
  - 交付模型包顶层键严格限定为 `{"model_state_dict", "input_spec", "config", "sha256_manifest"}`，逐张量强制校验精确存储字节数（`untyped_storage().nbytes() == numel() * element_size()`）、无自定义属性、严格键集/形状/dtype 与外部源收据摘要双重校验；严禁交付源图、合成图、源标签、源先验、原型、`p3_head` 或 `source_diagnostics.json`。
  - 全六角色进程（`prepare_shards`、`train_source`、`infer_target`、无标签 `freeze`、`score`、`rescore`）均实施 Linux Landlock 最小权限拒读（`freeze` 内核级拒读全部 `.txt` 标签与原始目录，`rescore` 内核级拒读 `score/` 报告）。
- **盲封存后独立评分授权门**：只有在无标签协调器核验全部 6 基准、72 源/种子单元、1,080 模型包与 3,240 模型×单元评测完整并写入不可覆盖 `BLIND FREEZE.json`，且主控在仓库外由非实现者持有的只读批准记录（`root:root`, `0444`，绑定完整代码/设计/数据快照与独立复核 `PASS` 结论）明确授予评分权限后，才允许独立评分与全新进程逐字节复算，且仅在双方退出码为 `0` 且 `score/report.json == rescore/report.json` 逐字节一致时记录 `rescored=True`。

---

## 3. 模型清单、去重预算与失败策略

- **训练模型（14 个）+ 内部 BN 桥接（1 个，零额外拟合）+ 评分端组合（1 个，零额外拟合）**：
  - Module A：`plain_last_sum`（校准前导出 `bridge_plain_running_bn`）、`plain_jk_sum`、`dual_last_noaux`、`dual_jk_noaux`、`dual_last_aux`、`dual_jk_aux`；
  - Module B：`plain_jk_sum`（复用）、`plain_jk_sqrt_n`、`plain_jk_mean`、`plain_jk_mean_sum`（`128F+116,994`）、`plain_jk_homog_sum`（`128F+116,482`）；
  - Module C：`hop3_shared_sum`、`hop3_shared_mean`、`solo_hop1_sum`、`solo_hop2_sum`（与 `plain_last_sum` 在评分端构成 `solo_hop_sum`）。
- **总拟合预算**：`6 基准 × 4 源 × 3 种子 × 14 模型 = 1,008` 训练模型（`2,016` 次选轮/重训轨迹，零 OOF 折）；双 RTX 4080 SUPER 各 12 进程（单线程 BLAS）并发执行。
- **失败处理**：源训练子集缺类、样本数不足（$<3$ 或训练 $<2$ 或无合法训练批）、非有限损失/边际/统计量、Schema 或摘要不匹配、Landlock 失败、或复算字节不一致一律立即中止并保留现场；验证集单类记 JSON `null` 仍可正常按主头正确数/CE 选轮；目标域若意外单类则输出 `"indeterminate_single_class_target"` 阻断 AUC 决策。
