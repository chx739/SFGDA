# SFGDA-v3 实验预注册设计（R3 定稿）

**状态**：R3 已逐条关闭 R1（`ctx_d2030b1f0450`）与 R2（`ctx_2d66cfe4ac4b`）独立 Codex 审阅的全部阻塞意见并锁定终稿；确认池（`FRANKENSTEIN` / `ogbg-molhiv` / `DD`）保持 **100% 封锁**；待进入 Tier-1 实现、远端合成测试与独立源码复核 `PASS`。

本预注册严格对应 [DESIGN_DRAFT_CN.md](DESIGN_DRAFT_CN.md)（`SpecShift-GDA`，R3），属**源端可控、带样本外聚合类统计标量（主架构 15 个、分离干诊断 11 个）的图级闭集无源域适应（`K=0`，零源图/零合成图交付，目标端零反向传播）**，默认外部主对比基线为 **USBD（KDD '26）**。

---

## 1. 核心科学问题与可证伪假设

**核心问题**：在仅交付单个冻结 3 层 GIN 骨干（`128F + 284,684`）与 15 个严格嵌套 5 折样本外（Nested OOF-CV）聚合标量的条件下，两阶段闭式无源适配 **SpecShift-GDA**（阶段一：目标 RMS 排序均衡 + 无监督跨尺度多跳频谱共识；阶段二：固定源缩放 Soft-BBSE 先验校准）能否解耦结构协变量偏移与结构耦合标签偏移，在严格保持 `float64` ROC-AUC 不降的前提下跨数据集稳定提升整图分类准确率？

**科学假设（与放行门控分开报告，避免将点阈值混作统计显著性）**：
- **H1（单骨干多视角排序增益）**：单共享骨干 `specshift_shared` 经阶段一频谱共识后，在全部 6 个开发基准上相对 `plain_last_sum` 提升 ROC-AUC，并在坍缩发生时有效压低坏头权重（定理 1）。
- **H2（固定源缩放 Soft-BBSE 先验恢复与 Accuracy 兑现）**：严格嵌套 5 折 OOF-CV + 固定源缩放 $\max(s_m, \varepsilon)$ 的 Soft-BBSE 能显著降低强标签偏移基准（`NCI1`/`PROTEINS`）的目标先验 MAE，并在同冻结权重上使 `V3 默认` 击败 `ctrl_frozen_raw_6unif`、`ctrl_frozen_6unif` 与 `ctrl_spec_only`（定理 2），同时严格保持 `float64` ROC-AUC 恒等（定理 3）。
- **H3（联合偏移下优于常规竞争范式）**：`V3 默认` 6 基准平均 Acc 同时胜过 `ctrl_mlls_em`、`ctrl_im_simplex`、`ctrl_prior_src_match` 与 `ctrl_ttbn_plain`。
- **H4（共享干效率与确认池零调参泛化）**：评估 `specshift_shared` 相对双编码器诊断 `dualenc_scalehop` 的共享干干涉幅度，并在 Phase 1 门控通过后于 5 组独立确认基准（`FRANKENSTEIN` N/E、`ogbg-molhiv` N/E、`DD` N）零调参检验正迁移。

---

## 2. 数据集登记、统一输入接口与两阶段隔离

- **Phase 1（开发验证与全量超参搜索集，5 种子 `0..4`，6 基准）**：
  1. `Mutagenicity`（`node` / `edge`，`node_labels`，`(0, 1)`，Accuracy % / ROC-AUC %）
  2. `NCI1`（`node` / `edge`，`node_labels`，`(0, 1)`，Accuracy % / ROC-AUC %）
  3. `PROTEINS`（`node` / `edge`，`node_labels`，`(1, 2)`，Accuracy % / ROC-AUC %）
- **Phase 2（独立确认池，门控通过前 100% 封锁，5 种子 `0..4`，5 基准）**：
  1. `FRANKENSTEIN`（`node` / `edge`，连续 `node_attributes`，Accuracy %）
  2. `ogbg-molhiv`（`node` / `edge`，多列整数 `node_attributes`，`(0, 1)`，主指标 **ROC-AUC %**）
  3. `DD`（**仅 `node`**，`node_labels`，`(1, 2)`，Accuracy %；`DD edge` 仓库无划分索引，显式标 `unavailable`）
- **统一输入接口与架构红线**：无向简单图规范化；离散整数列按当前训练子集词表 one-hot + OOV；连续实值属性按当前训练子集均值/标准差（下限 $10^{-6}$）标准化；末尾固定拼接 2 维局部度特征 $[\log(1+d_v), d_v/(1+d_v)]$。全部数据集共享同一 3 层带偏置 GIN（`hidden_dim=128`, `dropout=0.0`），首层线性投影仅适配输入维度 $F$，严禁按数据集名、路径、规模或类别含义做架构分流。

---

## 3. 源端嵌套 OOF 校准、15 标量交付与目标隔离

- **确定性随机数流、优化器与严格嵌套 5 折 OOF-CV**：全部 4 个训练家族统一使用 **Adam（`lr=1e-3`, `weight_decay=1e-12`, `betas=(0.9,0.999)`, `eps=1e-8`）**、批大小 `32`（跳过单样本尾批）与相同并列选轮规则（`val_correct` 最大 $\to$ `val_ce` 最小 $\to$ `epoch` 最小）。每种子设 4 条独立基流 `(trunk_s, head_s, split_s, shuf_s) = seed * 10007 + (101, 202, 303, 404)`；外折切分用 `split_s`，外折 $k$ 内层切分用 `split_s + 1000*(k+1)`，第 $k$ 折第 $e$ 轮洗牌用 `shuf_s + 1000*k + e`（重训 $k=5$）。源域按 `gid` 升序分层切为 $K_{\text{cv}} = \min(5, n_0, n_1)$ 折（任一类 $< 2$ 直接中止）。每个外折 $k$ 在其外训练集内按每类留出精确 $v_c = \max(1, \lfloor 0.10\,n_c\rfloor)$ 例做 90%/10% 切分（仅在内训练集拟合词表/标准化、训练并按 `float64` 总体矩重算 `GraphBN`，仅在内验证集选轮 $e_k^\star \in \{1..100\}$），随后对外折 $k$ 推理收集严格样本外边际 $M_{\text{oof}}$；最终取 $E^\star = \operatorname{median\_int}(e_1^\star..e_{K_{\text{cv}}}^\star)$ 全源重训。
- **按名册精简的交付白名单（零闲置标量）**：`specshift_shared`（Phase 1）交付 15 标量（$\pi_S$、$s_1..s_6$、`ens6`/`sum3` 各 4 标量，全在 147 网格消费）；`dualenc_scalehop` 仅交付 11 标量（不含未使用的 `sum3`）；Phase 2 `specshift_shared` 按 `V3_DevBest` 实际依赖交付 11 或 15 标量；`plain_last_sum` 与 `plain_jk_mean_sum` 不含 OOF 标量。严禁交付源图、源标签、合成图、嵌入或样本缓存。
- **阶段一 / 阶段二尺度分离**：阶段一 `Spec-Weight` 用目标 RMS 均衡 `float64` 边际构造 $s^{\text{spec}}$；阶段二 `SpecShift-Cal`（及匹配对照 `ctrl_mlls_em`）**严格使用源端固定常量 $\max(s_m, \varepsilon)$** 构造点态 i.i.d. 摘要分数 $u_T^{\text{src}}$，确保纯标签偏移一致性与 Hoeffding 集中严格成立。
- **隔离、盲封存与复算**：适配进程经 Linux Landlock 实测拒读源数据与目标标签；无标签协调器生成联合 `BLIND FREEZE` 后，经二阶段独立签批执行 `score` 与全新 `rescore`，要求退出码 0 且报告逐字节一致（`rescored=True`）。

---

## 4. 全量超参搜索（147 组）、8 项对照与拟合预算

- **全量目标端网格（精确 147 组，零额外神经拟合）**：
  - 7 排序键：`(none, 0.0)` 1 组 + `{offdiag_rowsum, rank1_offdiag, cross_scale} × {0.5, 1.0}` 6 组（`rank1_offdiag` 为 $[0, 0.5]^6$ 盒约束 3 起点 200 轮循环坐标下降，起点②使用 $\max(\widehat\Sigma_{\text{off}}, 0)$ 最大特征子空间对 $\mathbf{1}_6$ 的基底无关正交投影，分母 $\le \varepsilon$ 保留旧值，回退链：`rank1_offdiag -> offdiag_rowsum -> uniform`）；
  - 21 阈值键：`(none, 0.0, identity)` 1 组 + `(none, 0.0, {quantile, bayes_logit})` 2 组 + `{ens6, sum3, rawprob_sum} × {0.5, 0.75, 1.0} × {quantile, bayes_logit}` 18 组；
  - 合计 `7 × 21 = 147` 组规范五元组（Phase 1 360 单元共 `52,920` 组评测），所有阈值变体的 ROC-AUC 均直接在冻结 `float64` $s^{\text{spec}}$ 上计算，二分类预测规则统一为 $s_i^{\text{final}} \ge 0$。
- **预注册主配置（`V3 默认`）**：`(offdiag_rowsum, 1.0, ens6, 1.0, quantile)`。
- **事后统一最优（`V3 统一最优` / `V3_DevBest`）**：在 Phase 1 6 基准精确未舍入 12 方向 5 种子均分上取 Accuracy 最大者（并列依次比 ROC-AUC、五元组字典序），显式标注开发探索最优，仅在门控通过后与 `V3 默认` 一并零调参迁移至 Phase 2。
- **8 项固定目标对照**：`ctrl_frozen_raw_6unif`（零目标统计原始均值）、`ctrl_frozen_6unif`、`ctrl_spec_only`、`ctrl_bbse_only`、`ctrl_prior_src_match`、`ctrl_mlls_em`（匹配固定源缩放 + Saerens EM）、`ctrl_im_simplex`（200 步单纯形指数梯度）、`ctrl_ttbn_plain`（整域 `float64` 总体 BN 矩重算）。
- **总神经拟合预算**：Phase 1 为 `specshift_shared`(720) + `plain_last_sum`(240) + `plain_jk_mean_sum`(240) + `dualenc_scalehop`(1,440) = **`2,640` 次**（目标 147 组搜索与 8 项对照合计 `0` 次额外训练）；Phase 2 为 5 确认基准 × 20 单元 × `10` 次拟合 = **`1,000` 次**（门控通过前不运行）。

---

## 5. 唯一可执行放行门控与默认 USBD 汇报格式

- **Phase 1 → Phase 2 唯一布尔放行规则**（需联合封存、`rescored=True`、零缺失指标后自动执行，4 项全真放行，否则 `HOLD_DEV_STOP`）：
  1. `g_beat_plain`：`V3 默认` Acc 严格胜 `plain_last_sum` $\ge 5/6$ 基准，均值 $\Delta\text{Acc} \ge +0.015$ 且 $\Delta\text{AUC} \ge +0.010$；
  2. `g_beat_frozen`：`V3 默认` 对 `ctrl_frozen_raw_6unif` 与 `ctrl_frozen_6unif` 各自均满足 $\ge 5/6$ 胜、均值 $\Delta\text{Acc} \ge +0.008$、单基准最差差值 $\ge -0.005$；
  3. `g_beat_competitors`：`V3 默认` 6 基准平均 Acc 严格高于 `ctrl_mlls_em` 且严格高于 `ctrl_im_simplex`；
  4. `g_prior_recovery`：Soft-BBSE（`ens6`）在 `NCI1` N/E + `PROTEINS` N/E 四基准平均先验 MAE 比源常数 $\pi_S$ 降低 $\ge 0.030$。
- **固化十二方向结果表与 USBD 对照**：按 [SUMMARY.md 模板](../../_template/reports/SUMMARY.md) 呈现 12 方向总表（表尾依次 `V3 统一最优`、`V3 默认`、`USBD`、`相对 USBD`、`胜出方向`，点差与胜出数显式归属 `V3 默认` 并附 `V3 统一最优` 说明）。在独立同划分 USBD（修复官方仓缺失模块与 `edge_weight` 后）复现完成前，未复现单元标 `—`，仅在附行对已公开的 `Mutagenicity`/`NCI1` `0→{1,2,3}` 口径（`x/3`）列 USBD 原文背景值，绝不跨 `PROTEINS` 外推或混算权限。
