# 无源图域适应中，如何用可识别几何指导稳定适应？

*Decoupled Identifiable Geometry and Residual-Gated Adaptation for Source-Free Graph Classification (SFGDA-v1.1)*

**研究设计稿（v1.1 修订定稿，已纳入独立 Codex 设计复核意见与顶会骨架核验） · 图级分类 · 单源白盒模型 · 批量无标签目标图 · K=0**

---

## 0. 承接 v1 的实证复盘与近两年顶会开源骨架核验

### 0.1 `SFGDA-v1` Phase 1 实证复盘（`Mutagenicity`，`rescored=True`）
1. **已证实的机制（保留）**：
   - 目标图保度 2-edge 交换确实张成**非满秩、各向异性**的设计子空间（`d=4` 保留秩 `6.0–6.7/10`，`d=8` 保留秩 `12.6–13.6/36`，留出结构检查通过率 `97.8%–100.0%`，纯标量退化回 $I_d$）。
   - 式 (11) 覆盖残差在真实分子图上准确预测了误改风险：高残差（未覆盖）分桶在直接校准下误改最严重（Node `-3.73%`、Edge `-2.75%`），去常规分支时 Node 呈单调 `+0.56% → +0.21% → -0.08%`。
   - 源端净纠错率幅度 $\widehat\rho$ 有效抑制了 $\rho=1$ 的负迁移（比 `rho=1` 高 `+1.02` / `+1.27` 点）。
2. **已证伪的瓶颈（v1.1 针对性重写）**：
   - **瓶颈 A（冻结 BN + 未归一化常规分支 + 高 Dropout 的底座坍缩）**：`v1` 的 `plain_source_gin` 在 `Mutagenicity` 12 方向仅 `47.59% / 50.57%`，去掉未适应常规分支 $b_c(G)$ 直接跳升 `+6.23 / +4.03` 点。
   - **瓶颈 B（完整 3-hop GNN 换边捷径与密度-温度混淆）**：3 层 GNN 对小分子换边图重编码引发源端表示破坏（Node `0→1` 暴跌 `-22.3` 点）与 3-hop 密度放大；改用 0-hop 无回流快捷势直接跳升 `+7.19 / +4.13` 点。
   - **瓶颈 C（纯 $4\times 4$ 矩阵微调自由度不足）**：`ig_full_netcorr` 相对 `joint_frozen_id` 净增益仅 `+0.00 / +0.25` 点。

### 0.2 近两年顶会开源 SFGDA 骨架核验（直接对齐真实代码）
逐行核对 **GALA**（TPAMI 2024，`luo-junyu/GALA`）与 **ASSESS**（ICML 2025，`YushengZhao/ASSESS`）官方实现，发现两者在图级无源适应底座上高度一致，精准解释了 `v1` 底座落差：
- **核心骨架共性**：`GIN` 编码器（`dropout=0.0`）+ **`sum` 全局池化**（保留分子子结构计数信息）+ 2 层 `proj_head` + **`F.normalize(y_proj, dim=1)` 单位球面 L2 归一化**（彻底消除跨尺寸偏移时的全局范数爆炸！）+ 2 层分类 MLP；且 ASSESS 在源端使用**源内验证切分**挑最优源检查点，在目标端**冻结编码器卷积层、仅微调投影头/分类头/仿射层（20 轮）**，配合先验锚定 `(W - W_S)^2` 与子图样本选择掩码。
- **`SFGDA-v1.1` 的明确定位**：采用与 GALA/ASSESS 同等级的尺度不变 `GIN + sum pool + L2-norm proj_head` 统一底座，但将 ASSESS 中启发式的神经互信息样本筛选替换为**由保度换边 Proposition 1 与式 (11) 严格导出的无标签可识别覆盖残差门控**，同时保持比 USBD 更严格的隐私边界（仅交付冻结模型与单个标量 $\widehat\rho$，零合成源图）。

---

## 1. Research Question

**在无源且严格 K=0 设定下，当我们把“可识别几何恢复”升级为（1）尺度不变图底座 + 全目标池化 TT-BN、（2）保度严格不变的外生+度数坐标与保持零空间不变性的加性温度–各向异性分解，以及（3）基于式 (11) 覆盖残差与度量一致性的无标签门控轻量自训练后，可识别几何门控能否在完全匹配源检查点与几何初始化的条件下，因果地超越均匀自训练、纯置信度门控、随机置换门控与反向门控？**

四个可独立证伪的子问题：
1. **底座解耦（H1）**：尺度不变 `sum-pool + L2-norm` 底座 + 全目标池化 TT-BN（`ttbn_source_gin`）能修复多少 `v1` 的跨尺寸基线落差？
2. **零空间保真的无回流各向异性恢复（H2）**：保度不变坐标 $z_v = f_{\text{exo}}(x_v, d_v)$ + 保留子空间内无迹各向异性分解 $M(\alpha, a)=\alpha I_d + \Delta(a)$（精确保持 $\ker D$ 零空间不变！）+ 对比最优 1D 标量 $\widehat\alpha_0 I_d$ 的留出门控，能否在 TT-BN 底座上消除 `v1` 的小图退化并优于未解耦度量？
3. **覆盖残差门控自训练的因果有效性（H3，核心主假设）**：在**相同联合源检查点与相同 $M_{\text{pred}}$** 下，主方法 `ig_v11_full` 能否稳定击败**均匀门控 `ttbn_im_uniform_geom`**、**纯置信度门控 `ctrl_conf_gate_im`**、**同值多重集随机置换门控 `ctrl_random_gate_im`** 与 **同值多重集反向秩门控 `ctrl_reverse_gate_im`**？
4. **独立留出确认（H4）**：仅在 `Mutagenicity`（Dev）通过锁定数值门槛后，将全部固定超参一次性盲测并联合封存于未参与开发的 `NCI1` 与 `PROTEINS`（Confirm）上，检验结论是否可复现。

---

## 2. Motivation

### 2.1 分层治理：尺幅漂移交给底座与 TT-BN，结构误判交给可识别几何门控
跨尺寸/密度偏移同时存在：（i）一阶/二阶激活幅值与范数漂移（应由 `F.normalize` 单位球面投影 + 无标签全目标池化 TT-BN 直接消除）；（ii）高阶结构 OOD 导致的过自信伪标签误判（常规均匀信息最大化/TENT/SHOT 会将此类误判不断放大）。

### 2.2 保度换边下的“零近似”坐标与“零空间保真”温度解耦
- **坐标严格保度不变**：保度 2-edge 交换 $(i,j),(k,l)\to(i,l),(k,j)$ 严格保持每个节点的度数 $d_v$ 不变。令 $\tilde x_v=[x_v, \log(1+d_v), d_v/(1+d_v)]$，$z_v = f_{\text{exo}}(\tilde x_v)\in\mathbb R^d$，则 $z_v(G_t^+)\equiv z_v(G_t^-)$ 精确成立，快捷势差 $B_t = \operatorname{sym}[(z_i-z_k)(z_j-z_l)^\top]$ **零近似误差、零边泄露、零 3-hop 密度放大**。
- **为什么不能事后乘 $d/\operatorname{tr}(\widehat M)$ 做迹归一化（吸收 Codex 设计复核 CRITICAL #1 修正）**：
  若只观测到 $M_{11}$（$M_{22}\in\ker D$），拟合得到 $\widehat M=\operatorname{diag}(2,1)$ 后直接乘 $d/\operatorname{tr}(\widehat M)=2/3$ 会得到 $\operatorname{diag}(4/3, 2/3)$，**非法篡改了未观测零空间分量 $M_{22}$**，破坏 Proposition 1！
  正确做法是在凸优化内直接做**加性正交分解**：将保留子空间 $\operatorname{span}(U_\tau)$ 正交拆分为全局标量方向 $I_d$ 与**保留子空间内的无迹正交基** $U_{\tau,\perp} = \operatorname{span}(U_\tau)\cap\{v:\langle v, \operatorname{svec}(I_d)\rangle=0\}$，直接拟合 $M(\alpha,a) = \alpha I_d + \operatorname{svec}^{-1}(U_{\tau,\perp}a)$，部署时丢弃 $\alpha$ 仅保留 $\bar M = I_d + \operatorname{svec}^{-1}(U_{\tau,\perp}a)$。这样 $\bar M$ **同时精确满足 $\operatorname{tr}(\bar M)=d$ 且 $\bar M - I_d \in \operatorname{span}(U_\tau)$，对任意 $\ker D$ 方向改动恒为零**！

---

## 3. Method (`SFGDA-v1.1` / `DIGA-SFGDA`)

### 3.1 尺度不变统一骨干与双路径分类接口
- **统一骨干**：3 层纯 PyTorch GIN，`hidden_dim=128`，`dropout=0.0`（对齐 GALA/ASSESS 分子图设定），每层 `GINConv -> ReLU -> BatchNorm1d`，**`sum` 全局池化**，接 2 层 `proj_head` 并做 **L2 单位球面归一化** $\hat h_G = \operatorname{normalize}(\text{proj\_head}(h_G)) \in \mathbb S^{127}$。
- **保度不变坐标与局部通道**：$z_v = f_{\text{exo}}([x_v, \log(1+d_v), d_v/(1+d_v)])\in\mathbb R^d$（主设定 $d=4$；同步诊断 $d=8$）；无向边对称特征 $a_{uv}=[h_u+h_v, |h_u-h_v|]$ 经 $g_\theta$ 与 softmax 输出 $H=4$ 通道权重 $\omega_{uv,h}$ 及边权归一化距离张量 $Q_h(G) = \frac{\sum_{(u,v)\in E}\omega_{uv,h}(z_u-z_v)(z_u-z_v)^\top}{\epsilon+\sum_{(u,v)\in E}\omega_{uv,h}}$。
- **双路径分类器（式 1'）**：
  $$f_c(G; M, \psi) = \underbrace{\psi_c^\top \hat h_G + \beta_c}_{\tilde b_c(G)} + \sum_{h=1}^H W_{ch}\langle M, Q_h(G)\rangle_F, \tag{1'}$$
  其中 $\tilde b_c(G)$ 为两层 MLP 或线性分类头作用在单位球面嵌入 $\hat h_G$ 上（源端固定 $M_S=I_d$），另保留 $\tilde b_c\equiv 0$ 的消融 `ig_v11_no_base`。

### 3.2 精确无回流四元组观测与零空间保真温度解耦（式 2'–5'）
1. **精确势差（式 2'）**：固定尝试 $K$ 次对称无放回保度 2-edge 交换（源端 $K_{\text{train}}=8$，目标端 $K_{\text{eval}}=64$，无效记 $v_t=0$ 不重抽），
   $$B_t = \operatorname{sym}\big[(z_i - z_k)(z_j - z_l)^\top\big], \qquad \ell_G(M) = \frac1K\sum_{t=1}^K v_t \log\!\big(1+\exp[-r_t\langle M, B_t\rangle_F]\big). \tag{2'}$$
2. **加性标量 + 无迹保留子空间凸优化（式 3'）**：在拟合折 $U$ 上计算 $F=\frac{D^\top D}{|U|K}$ 与保留基 $U_\tau$（$\tau=10^{-3}$），构造其内部无迹子空间标准正交基 $U_{\tau,\perp} = \{v\in\operatorname{span}(U_\tau) : \langle v, \operatorname{svec}(I_d)\rangle = 0\}$。联合求解凸问题：
   $$\begin{aligned}
   (\widehat\alpha, \widehat a) &= \arg\min_{\alpha, a} \frac1{|U|}\sum_{G\in U}\ell_G\big(M(\alpha, a)\big) + \frac{\lambda}{2}\big(d(\alpha-1)^2 + \|a\|_2^2\big), \\
   M(\alpha, a) &= \alpha I_d + \Delta(a),\qquad \Delta(a) = \operatorname{svec}^{-1}(U_{\tau,\perp} a), \\
   \text{s.t.}\quad & \mu_- I_d \preceq \alpha I_d + \Delta(a) \preceq \mu_+ I_d, \qquad \mu_- I_d \preceq I_d + \Delta(a) \preceq \mu_+ I_d,
   \end{aligned} \tag{3'}$$
   其中 $\mu_-=0.1, \mu_+=10.0, \lambda=10^{-2}$。**双重谱盒约束同时保证拟合度量与部署度量 $\bar M = I_d + \Delta(\widehat a)$ 均严格正定，且 $\operatorname{tr}(\bar M)=d$、$\bar M - I_d \in \operatorname{span}(U_\tau)$（精确零空间不变！）**。
3. **对比最优 1D 标量基线的各向异性留出检查（式 4'–5'）**：在同一拟合折 $U$ 上令 $a=0$ 求解最优纯标量 $\widehat\alpha_0 = \arg\min_{\alpha\in[\mu_-,\mu_+]} \frac1{|U|}\sum_{G\in U}\ell_G(\alpha I_d)+\frac{\lambda}{2}d(\alpha-1)^2$。在检查折 $V$ 上计算整图各向异性改善 $g_G^{\text{aniso}} = \ell_G(\widehat\alpha_0 I_d) - \ell_G(M(\widehat\alpha, \widehat a))$，仅当 $|V|\ge 2$ 且 $\overline{g^{\text{aniso}}} > \operatorname{sd}(g_G^{\text{aniso}})/\sqrt{|V|}$ 时采纳 $\widetilde\Delta = \Delta(\widehat a)$，否则 $\widetilde\Delta = 0$。部署几何度量为：
   $$\bar M = I_d + \widetilde\Delta, \qquad M_{\text{pred}} = (1-\widehat\rho)I_d + \widehat\rho \bar M = I_d + \widehat\rho \widetilde\Delta. \tag{5'}$$
   （注：同时保留未丢弃 $\widehat\alpha$ 的对照 `ig_v11_geom_raw_M`，即直接使用 $M_{\text{raw}} = (1-\widehat\rho)I_d + \widehat\rho M(\widehat\alpha, \widehat a)$，检验温度解耦的独立作用。）

### 3.3 源端训练、留群 TT-BN 重放与单标量交付
1. **源端训练**：在单源域内按 90%/10% 固定种子切分源内训练/源内验证（100% 仅用源标签，对齐 ASSESS 防过拟合，绝不触碰目标域），用 Adam（`lr=1e-3, wd=1e-12, batch_size=32, max_epochs=100`）优化 $\mathcal L_S = \operatorname{CE}(f(G; I_d), y) + \beta\ell_G(I_d)$（$\beta=0.2$），按源内验证准确率保留源检查点。由于 $\ell_G(I_d)$ 仅反传至 $f_{\text{exo}}$，**绝不污染 3 层 GIN 卷积权重**。
2. **源内留群重放选唯一标量 $\widehat\rho$**：按节点数三分位将源域分为 3 互斥群，每轮留出 1 群隐藏标签，先对留出群执行与目标端完全一致的**全群池化 TT-BN 校准**，再运行式 (2'–5') 得到折外 $f_i^0 = f(G_i; I_d)$ 与 $\Delta_i = f(G_i; \bar M_i) - f_i^0$；收集全部折外预测后按 1D 精确交点最大化源端净纠错率 $J_S(r)$ 得到唯一标量 $\widehat\rho\in[0,1]$（并列取最小；无正增益取 `0.0`）。源端收益曲线 `source_gain_curve.json` 单独存于交付包外。
3. **严格单标量交付白名单**：最终在全部源图上重训并冻结，仅交付递归锁定 schema 的允许字段：
   - `model_state_dict`、`rho_hat`（**严格单标量，移除 `rho_ce`**）、`input_spec`（`{input_dim: int, vocab_tokens: list[int], has_node_attributes: bool, degree_feature_dim: int}`）、`config`、`sha256_manifest`。

### 3.4 目标端三步确定性盲适应（严格 K=0，Landlock 隔离）
- **Step 1：全目标域池化 TT-BN（顺序无关、确定性）**
  将全部 `BatchNorm1d` 切为全目标统计模式，在无标签目标域 $\mathcal D_T$ 的全部节点上计算精确总体均值与方差（无 mini-batch 顺序依赖、无标签、不改权重），写入 `running_mean`/`running_var` 后切回 `eval()` 锁定。
- **Step 2：三折轮换无回流几何校准与可识别性诊断（固定编码器前向）**
  按固定种子将 $\mathcal D_T$ 分 3 互斥折轮换执行式 (2'–5')，得到每张目标图 $G$ 的 $m_0(G)$、$m_{\text{geo}}(G)$、归一化覆盖残差 $r_{\text{uncov}}(G) = \frac{\|(I_p - P_\tau) q_G\|_2}{\|q_G\|_2 + \varepsilon} \in [0, 1]$ 及弱方向误差放大因子 $\kappa(G) = \sqrt{q_G^\top F_\tau^\dagger q_G}$。
- **Step 3：无退化可识别残差门控的确定性全量轻量自训练（IG-ST）**
  构造**无零中位数退化风险、有界平滑**的单图可靠性权重（式 6'）：
  $$u(G) = \exp\!\big(-2\, r_{\text{uncov}}(G)\big) \cdot \Big(0.2 + 0.8\cdot\mathbf 1\big\{\operatorname{sign}(m_0(G)) = \operatorname{sign}(m_{\text{geo}}(G))\big\}\Big) \in [0.2 e^{-2},\ 1]. \tag{6'}$$
  > **无退化与等分布对照保证**：因为 $r_{\text{uncov}}(G)\in[0,1]$ 无需除以可能为零的中位数，即使半数以上图 $r_{\text{uncov}}=0$ 也永不除零爆炸。更关键的是，定义：
  > - `ctrl_random_gate_im`：对向量 $\{u(G)\}_{G\in\mathcal D_T}$ 做固定种子随机置换；
  > - `ctrl_reverse_gate_im`：按 $u(G)$ 升序与降序配对（第 $k$ 大与第 $k$ 小互换，精确**同值多重集反向秩**）。
  > 由此 `ig_v11_full`、`ctrl_random_gate_im`、`ctrl_reverse_gate_im` 三者具有**完全一致的权重多重集、完全一致的均值/方差与有效样本量**，唯一差别在于“把高权重给低残差图、随机图还是高残差图”！

  冻结 3 层 GIN 卷积权重与 $f_{\text{exo}}$，固定 $M_{\text{pred}}$，仅微调轻量参数 $\phi = \{\text{BN 仿射 } (\gamma,\beta),\ \text{proj\_head},\ \text{分类头 } (\psi, \beta_c, W)\}$（对齐 ASSESS 仅更新编码器之外参数的实践），在**全目标域 $\mathcal D_T$ 上执行确定性全批梯度下降**（Adam，`lr=1e-3`，固定 $T_{\text{adapt}}=20$ 步，零 mini-batch 顺序噪声，无目标早停）：
  $$\mathcal L_{\text{IG-ST}}(\phi) = \frac{\sum_{G\in\mathcal D_T} u(G)\, H(\hat p_\phi(G))}{\sum_{G\in\mathcal D_T} u(G) + \varepsilon} - \lambda_{\text{div}}\, H(\bar p_\phi) + \lambda_{\text{anc}}\, \|\phi - \phi_S\|_2^2, \tag{7'}$$
  锁定 $\lambda_{\text{div}}=1.0$、$\lambda_{\text{anc}}=0.05$。

### 3.5 理论边界声明（严格限定适用范围，不夸大定理）
- **Proposition 1（精确限定于 Step 3 IG-ST 之前的固定模型分差）**：在 Step 1 TT-BN 锁定后、Step 3 更新 $\phi$ 之前，因为 $z_v = f_{\text{exo}}(x_v, d_v)$ 精确保度不变且式 (3') 强制 $\Delta(\widehat a)\in\operatorname{span}(U_{\tau,\perp})\subset\operatorname{span}(U_\tau)$，Proposition 1 与式 (11) 对固定前向分数 $f_c(G; M, \phi_S)$ **无近似误差严格成立**。
- **Step 3 IG-ST 的科学定位**：一旦 Step 3 更新 $\phi$（含 BN 仿射与 $W$），$h_v, \omega_{uv,h}, Q_h, q_G$ 随之变化，因此 **Step 3 不在 Proposition 1 的静态覆盖范围内**；Step 3 属于**受可识别残差启发式门控的适应阶段**，其有效性完全交由下方全匹配因果对照表实证裁决。

---

## 4. 严格匹配因果对照表与锁定数值放行门槛

### 4.1 十项因果拆解对照（同骨干容量、同 5 种子、同 `K=0` 盲评分复算）

| 对照键 | 源检查点 | TT-BN | 几何校准 ($\bar M, \widehat\rho$) | IG-ST 轻量自训练 | 门控权重 | 隔离检验的因果变量 |
|---|---|---|---|---|---|---|
| `plain_source_gin` | 常规源训 | 否 | 否 | 否 | — | 原始冻结源基线 |
| `ttbn_source_gin` | 常规源训 | **是** | 否 | 否 | — | 纯 TT-BN 收益（H1） |
| `ttbn_im_uniform_plain` | 常规源训 | **是** | 否 | **是** | 均匀 $1$ | 无任何几何的标准 TT-BN+IM 强基线 |
| `ig_v11_geom_only` | 联合源训 | **是** | **是（无迹解耦 $\bar M$）** | 否 | — | 纯无回流零空间保真几何校准（H2） |
| `ig_v11_geom_raw_M` | 联合源训 | **是** | **是（含温度 $M(\widehat\alpha,\widehat a)$）** | 否 | — | 温度解耦的独立作用 |
| `ttbn_im_uniform_geom` | **联合源训** | **是** | **是（同 $M_{\text{pred}}$）** | **是** | **均匀 $1$** | **严格匹配对照 1**：同源模型+同几何，仅去门控 |
| `ctrl_conf_gate_im` | **联合源训** | **是** | **是（同 $M_{\text{pred}}$）** | **是** | **纯置信度 $|2\hat p_0-1|$** | **严格匹配对照 2**：证明可识别残差超越简单置信度 |
| `ctrl_random_gate_im` | **联合源训** | **是** | **是（同 $M_{\text{pred}}$）** | **是** | **同值随机置换 $u(G)$** | **严格匹配对照 3**：同权重多重集，打乱对应图 |
| `ctrl_reverse_gate_im` | **联合源训** | **是** | **是（同 $M_{\text{pred}}$）** | **是** | **同值反向秩 $u(G)$** | **严格匹配对照 4**：高残差图主导自训练（反向证伪） |
| `ig_v11_no_base` | 无 $\tilde b_c$ 联合 | **是** | **是（$\tilde b_c=0$）** | **是** | 可识别 $u(G)$ | 纯几何主干消融 |
| **`ig_v11_full`（唯一主方法）** | **联合源训** | **是** | **是（无迹解耦 $\bar M$）** | **是** | **可识别 $u(G)$** | **唯一预注册主方法（H3, H4）** |

> **与 USBD 的对比口径**：按 [docs/baseline.md](../../../docs/baseline.md) 登记规范，USBD 原文表格数值（`0→{1,2,3}`）仅作**背景参照**单列，不作为同口径实测胜负声明；正式因果结论全部基于上表同协议、同划分、逐字节复算 `rescored=True` 的配对实测。

### 4.2 锁定的数值放行与止损门槛（防止事后移门柱）

- **Phase 1（开发验证集：`Mutagenicity` Node + Edge，严格标为 Dev）进入 Phase 2 的硬门槛**（必须**同时满足**以下 4 条）：
  1. **逐划分非负性**：在 `Mutagenicity Node` 和 `Mutagenicity Edge` 两个划分的 12 方向 Acc 均值上，`ig_v11_full` 相对 `ttbn_im_uniform_geom`、`ctrl_random_gate_im` 与 `ctrl_conf_gate_im` 均不得出现负增量（每个划分 $\Delta \ge 0.00$ 点）；
  2. **跨划分净增益**：两个划分平均后，`ig_v11_full` 须同时超过 `ttbn_im_uniform_geom`、`ctrl_random_gate_im`、`ctrl_conf_gate_im` 至少 **`+0.30` 个百分点**，且超过 `ctrl_reverse_gate_im` 至少 **`+0.50` 个百分点**；
  3. **无类别坍缩**：主方法在两划分 12 方向上的平均 `positive_rate` 均位于 **`[0.15, 0.85]`** 内，且 `balanced_accuracy` 优于 `ttbn_source_gin`；
  4. **实质超越 `v1`**：`ig_v11_full` 在 `Mutagenicity` Node & Edge 的 12 方向 Acc 均值均须高于 `v1` 最优变体 `ig_shortcut_eq5`（`58.14% / 57.44%`）至少 **`+3.0` 个百分点**。
- **Phase 2（独立盲测确认集：`NCI1` + `PROTEINS`，Node & Edge）联合封存规则**：
  - 仅在 Phase 1 全部 4 条门槛通过且经主控审定后启动；
  - `NCI1`（Node/Edge）与 `PROTEINS`（Node/Edge）全部四组任务在读取任何确认集标签前**联合完成全部盲适配与 `BLIND FREEZE`**，随后统一独立评分与逐字节复算 `rescored=True`，避免挑数据集汇报。
- **止损条件**：若 Phase 1 未满足上述任一条门槛，立即停止 Phase 2 扩展，按实测对照如实定位失效环节（TT-BN 底座不足、温度解耦无效、还是残差门控未跑赢均匀/置信度/随机门控）。
