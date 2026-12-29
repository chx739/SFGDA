# SFGDA-v1.1 实验预注册设计（已纳入 Codex 设计复核修订）

**状态**：已完成独立 Codex 设计复核（`ctx_8647a2ab2222`）并逐条修订闭环，待用户确认后进入 Tier-1 实现、远端合成单测、独立源码复核 `PASS` 与主控仓库外签批。

完整理论推导、公式 (1'–7') 与顶会开源骨架核验见 [DESIGN_DRAFT_CN.md](DESIGN_DRAFT_CN.md)。

## 1. 研究问题与可证伪假设

在严格 `K=0` 且仅交付冻结源模型与**单个标量 $\widehat\rho$** 的无源图分类设定下，检验：
- **H1（底座解耦）**：对齐 GALA/ASSESS 尺度不变骨架（3 层 GIN `dropout=0.0` + `sum` 池化 + L2 归一化 `proj_head`）+ 全目标池化 TT-BN（`ttbn_source_gin`），能否修复 `v1` 的跨尺寸坍缩。
- **H2（零空间保真的无回流各向异性恢复）**：保度不变坐标 $z_v=f_{\text{exo}}(x_v, d_v)$ + 保留子空间内加性无迹分解 $M(\alpha,a)=\alpha I_d + \operatorname{svec}^{-1}(U_{\tau,\perp}a)$（双重谱盒约束，精确保持 $\ker D$ 不变）+ 对比最优 1D 标量 $\widehat\alpha_0 I_d$ 的留出门控，能否在 TT-BN 底座上优于未解耦度量并保持 Proposition 1 严格成立（限定于 Step 3 IG-ST 之前）。
- **H3（覆盖残差门控的因果有效性）**：唯一主方法 `ig_v11_full` 在匹配源检查点与 $M_{\text{pred}}$ 下，能否稳定击败 `ttbn_im_uniform_geom`、`ctrl_conf_gate_im`、`ctrl_random_gate_im` 与 `ctrl_reverse_gate_im`。
- **H4（独立留出联合盲测确认）**：Phase 1 通过 4 条锁定数值门槛后，在从未参与开发的 `NCI1` 与 `PROTEINS`（Node & Edge）联合盲封存后一次性独立评分复算。

## 2. 数据集与开发/确认边界

- **Phase 1 开发验证集（Dev，严格标注开发探索）**：`Mutagenicity`（`node` & `edge`，各 12 方向 × 5 种子，输入 `node_labels`，类别 `(0, 1)`）。
- **Phase 2 独立确认集（Confirm，联合 `BLIND FREEZE` 后统一解封）**：
  - `NCI1`（`node` & `edge`，各 12 方向 × 5 种子，输入 `node_labels`，类别 `(0, 1)`）；
  - `PROTEINS`（`node` & `edge`，各 12 方向 × 5 种子，输入 `node_labels`，类别 `(1, 2)`）。
- 全部划分使用 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json) 强校验索引；USBD 原文表格数值仅作背景参照。

## 3. 源模型交付白名单与目标端隔离

- **严格单标量交付白名单**：`model_state_dict`、`rho_hat`（移除 `rho_ce`）、`input_spec`（递归固定 schema：`{input_dim: int, vocab_tokens: list[int], has_node_attributes: bool, degree_feature_dim: int}`）、`config`、`sha256_manifest`。
- **源端留存（不交付目标端）**：聚合标量曲线 `source_gain_curve.json`（含 SHA-256）。
- **目标端隔离**：适配子进程在 Linux Landlock 沙箱下只读交付模型包与单域无类别 `.npz` 分片，实测拒读源分片、源/目标标签与 `source_gain_curve.json`，严格 `K=0`。

## 4. 锁定超参与 10 项匹配对照

- 骨干：3 层 GIN，`hidden_dim=128`，`dropout=0.0`，`sum` pooling，`BatchNorm1d`，2 层 `proj_head` + L2 归一化；`d=4`（主设定，同步诊断 `d=8`），`H=4`，`eps=1e-6`。
- 源端训练：源内 90%/10% 切分按源验证 Acc 选最优源检查点，`beta=0.2`，`max_epochs=100`，`batch_size=32`，Adam `lr=1e-3`，`wd=1e-12`，`K_train=8`；源内节点数三分位 3 群留群重放**全群池化 TT-BN + 式 (2'–5')** 选唯一标量 $\widehat\rho$。
- 目标端盲适应：全目标池化 TT-BN（顺序无关）；3 折轮换 `K_eval=64`，`tau=1e-3`，`lambda=1e-2`，`mu_min=0.1`，`mu_max=10.0`；无退化平滑门控 $u(G)=\exp(-2 r_{\text{uncov}}(G))\cdot(0.2+0.8\cdot\mathbf 1\{\text{sign}(m_0)=\text{sign}(m_{\text{geo}})\})$；全目标确定性批梯度 IG-ST 仅更新 BN 仿射、`proj_head` 与分类头（冻结 3 层 GIN 卷积与 $f_{\text{exo}}$），Adam `lr=1e-3`，固定 `T_adapt=20` 步，`lambda_div=1.0`，`lambda_anc=0.05`。
- 10 项固定对照：`plain_source_gin`、`ttbn_source_gin`、`ttbn_im_uniform_plain`、`ig_v11_geom_only`、`ig_v11_geom_raw_M`、`ttbn_im_uniform_geom`、`ctrl_conf_gate_im`、`ctrl_random_gate_im`、`ctrl_reverse_gate_im`、`ig_v11_no_base` + 唯一主方法 `ig_v11_full`。

## 5. 锁定 Phase 1 → Phase 2 数值门槛与验收

- **Phase 1 放行硬门槛**：(1) Node 与 Edge 各自 12 方向 Acc 均值上，`ig_v11_full` 相对 `ttbn_im_uniform_geom`、`ctrl_random_gate_im`、`ctrl_conf_gate_im` 均 $\ge 0.00$ 点；(2) 两划分均值上至少领先三者 `+0.30` 点且领先 `ctrl_reverse_gate_im` 至少 `+0.50` 点；(3) 两划分平均 `positive_rate` 均在 `[0.15, 0.85]` 且 `balanced_accuracy` 优于 `ttbn_source_gin`；(4) 两划分 12 方向 Acc 均领先 `v1` 最优变体（`58.14% / 57.44%`）至少 `+3.0` 点。
- **并发与验收**：遵循 SOP，每张空闲 GPU 挂 12 进程（双卡 24 进程），单线程 BLAS，全新上下文独立 Codex 源码复核 `PASS` + 仓库外不可写批准凭证 + 非 root 运行 + `BLIND FREEZE` + 独立评分 + 逐字节复算 `rescored=True`。
