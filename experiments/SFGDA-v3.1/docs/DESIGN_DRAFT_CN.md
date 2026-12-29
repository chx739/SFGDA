# SFGDA-v3.1 顶会级方法设计稿（R2 修订稿：SpecRFF-GDA）

> **方法名称**：**SpecRFF-GDA**（*Exemplar-Free Multi-Scale Random Fourier Graph Kernel & Spectral-Energy Adaptive Random-Walk Manifold Smoothing for Source-Free Graph Domain Adaptation*）
> **版本与状态**：`SFGDA-v3.1` · `R2`（已逐条吸收 R1 独立 Codex 设计与数学审阅全部阻断项 B1–B6 及补充建议，待全新上下文独立 Codex `gpt-6.3-astra ultra` 复核锁定；Phase 2 独立确认池 `FRANKENSTEIN` / `ogbg-molhiv` / `DD` 仍 100% 封锁）
> **前置探索证据**：详见 [EXPLORATION_LOG_CN.md](EXPLORATION_LOG_CN.md)（完整区分正式 `rescored=True` 归档证据与 `UNREVIEWED_EXPLORATION` 先导开发探针）。
> **协议定位**：**受信提供方协议下的严格无源样本 / 无源节点嵌入（Exemplar-Free, `K=0`）图级闭集无源域适应**——源端仅交付严格封闭白名单的纯参数化模型包（输入编码规范、固定随机数流种子、4 个源节点 RMS 缩放标量、`specrff_main`/`ctrl_rff_narrow` 另含 4 个源距离中位数标量与 RFF 常量规范、以及原始线性分类权重 $w, b$；零源图、零源节点嵌入、零 $X_S$、零对偶系数 $\alpha$、零合成图；注：已学习权重、词表与聚合标量属模型参数/统计量，不宣称差分隐私或不可重构定理）；目标端仅访问当前单个无标签目标分片，执行零反向传播的闭式稀疏流形平滑。默认外部背景对照为 **USBD（KDD '26）**原文已发表 `0→{1,2,3}` 单元格（独立 `K=20` 合成基轨道），同划分历史深度 GNN 锚点引用已封存的 `SFGDA-v3` `rescored=True` 正式报告（在核验同划分索引摘要后作历史参考，本次实验遵循用户指令不重复训练 100 轮深度 GNN）。

---

## 1. 问题定义、既有范式失效线索与五角色安全隔离

### 1.1 严格无源图域适应（Exemplar-Free `K=0` SF-GDA）与五角色边界

设输入为无向简单图空间 $\mathcal{G}$，每张图 $G = (V, E, X)$ 含节点数 $n = |V| \ge 1$、无向无自环边集 $E$ 与节点特征矩阵 $X \in \mathbb{R}^{n \times F}$。每个基准按节点数或边数划分为 4 个固定域 $\{0, 1, 2, 3\}$，构成 12 个有序源→目标任务 $(s \to t,\, s \ne t)$。源域 $\mathcal{D}_S = \{(G_i^S, y_i^S)\}_{i=1}^{N_S}$（$y_i^S \in \{0, 1\}$，**源训练子集明确注册为当前源域全部样本，零内部验证集、零 OOF 划分、零目标相关决策**）与无标签目标域 $\mathcal{D}_T = \{G_j^T\}_{j=1}^{N_T}$ 之间存在显著图规模/密度协变量偏移与结构耦合标签先验偏移（$\pi_S \ne \pi_T$）。

严格**五角色**权限隔离与读写清单（全部目录分离、最小权限、负向拒读经合成测试验证）：
1. **受信准备者（Trusted Preparer）**：唯一可读取原始数据集与仓库划分索引的特权预处理进程。核验 [sfgda/index_sha256.json](../../../sfgda/index_sha256.json) 摘要、各划分内 `gid` 唯一性/越界/非空/域间互斥与预期覆盖、节点/边划分跨视图重叠审计收据（SOP §1）、以及 Phase 1 与历史 `SFGDA-v3` 划分摘要一致性，随后将**无标签图输入分片**与**受保护标签文件**物理拆分至分离目录；
2. **源训练者（Source Provider）**：仅获准读取当前单源域的无标签输入分片与当前源域标签文件，严禁读取任何其他域、目标分片、目标标签或历史运行产物；输出经封闭递归白名单校验的模型包 $\mathcal{P}_S$，并在包外独立写入训练与数值收敛收据；
3. **盲适配者（Blind Target Adapter）**：在 Linux Landlock（低 ABI 辅以 `seccomp` 禁 `truncate`）沙箱中，实测拒读全部源分片、源诊断/收敛收据、全部标签文件、其他模型家族/工人输出与评分目录，仅读取当前获准并验签的模型包 $\mathcal{P}_S$ 与当前单个无标签目标分片（含目标 `gid` 用于确定性排序），严格 $K=0$，跨任务显式重置全部内存与随机数状态；
4. **无标签协调器（Unlabeled Coordinator）**：零标签读取权限，核验全部计划拟合、覆盖完整性、外层交付包摘要、数值零异常收据与目标预测摘要，完整后生成不可覆盖的联合 `BLIND FREEZE` 清单；
5. **独立评分者（Independent Scorer）**：仅在核验联合 `BLIND FREEZE` 与独立的二阶段评分批准凭证后，独占读取目标真实标签与冻结预测，在独立全新进程中先后执行 `score` 与 `rescore`，仅当两者均退出码 0、报告逐字节一致且无缺失注册指标时记录字面布尔 `rescored=True`。任何真实标签结果严禁回流至本次运行。

### 1.2 前期实证暴露的三类失效线索（候选工作假设，非普适因果宣称）

前期从 `SFGDA-v1` 至 `v3` 与 `PAMA-GDA` / 路线 A / 方向 1 的实证与证伪记录（详见 [EXPLORATION_LOG_CN.md](EXPLORATION_LOG_CN.md)）指向三类在图规模偏移下高频出现的问题：
1. **池化后非线性统计量失配**：`sum_pool` 后接 `GraphBN + ReLU + MLP` 在 3×–4× 图规模偏移下易发生通道漂移与激活截断；在目标端重算 `TT-BN` 或 39 种抗重尾 `PW-BN` 均未在开发集上超越冻结源模型；
2. **结构耦合标签偏移下的熵最小化退化**：在目标规模与类别先验高度耦合的图域适应任务中，`IM` / `PA-IM` 在无标签反向传播中易向单一多数类坍缩并拉低 ROC-AUC；
3. **显式源原型的隐私越界与单窄核高维退化**：交付源端最远点节点原型 $C_k$ 会导致高跳中心高度唯一归属单张源图（91%–97%），违背严格无源交付边界；同时单一窄带宽 RBF 在高维弥散连续属性（如纯合成 `F=780` 压力测试）上遭遇高维距离集中退化。

---

## 2. SpecRFF-GDA 方法论（零源样本、全统一、闭式凸解）

**SpecRFF-GDA** 将源端表示与目标端适配统一于**多尺度多跳随机傅里叶再生核希尔伯特空间（Multi-Scale Multi-Hop RKHS）**与**图流形随机游走谱滤波**框架中。**除获准的数据加载入口（`load_tu`/`load_ogb`）与输入模态编码（离散列词表 vs 连续属性标准化）外，下游全部架构宽度、跳深、特征构造、求解目标与超参在全部数据集上 100% 统一，零数据集/规模分流**（$P \le N_S$ 与 $P > N_S$ 求解分支及确定性分块归约仅为代数等价的资源调度选择）。

### 2.1 统一原生 `float64` 输入接口（严格源端拟合）

- **原生 `float64` 构造**：严禁像 `SFGDA-v3` 那样先分配 `float32` 再转型；从特征编码与度特征拼接起点即全程使用 **`float64`**，规范化为确定性双向无自环简单图，保持原始局域节点顺序 $0 \dots n-1$，不使用任何边标签或边属性。
- **按源训练全集拟合 `input_spec`**（不含任何样本行、计数或 `gid`）：
  - `categorical_vocab`（单列或多列整数节点特征）：对每列收集当前源域升序唯一 `int64` 词表 `vocab_tokens`，编码为 one-hot 并在每列末尾固定预留 1 维 OOV 槽位；
  - `continuous_zscore`（连续实值节点属性，原始宽度 $F_{\text{raw}}$）：在当前源域全部节点上计算总体均值 $\mu$ 与总体标准差（`ddof=0`，下限 $10^{-6}$），执行 $(x - \mu)/\sigma$ 标准化；
- **固定拼接 2 维局部度特征**：末尾拼接 $[\log(1+d_v),\, d_v/(1+d_v)]$（`float64`），得节点输入矩阵 $X \in \mathbb{R}^{n \times F}$（其中连续模态 $F = F_{\text{raw}} + 2$，例如原始 780 维连续特征对应 $F = 782$、主模型维数 $P = 4,096 + 2F = 5,660$）。

### 2.2 阶段一（源端）：无 BatchNorm 多跳编码 + 零源样本多尺度 RFF + 直接线性通道

#### (a) 确定性随机数流与固定顺序规范（CPU `float64`）
锁定 CPU 生成器为 `numpy.random.Generator(numpy.random.PCG64(stream_seed))`（NumPy 版本登记于批准收据），所有权重按行优先（C-order）形状顺序抽取并先抽后缩放；每次模型拟合或目标任务前均显式无状态重建生成器，**严禁按图、按分块或按网格点重抽**：
- **编码器流** `enc_seed = r * 10007 + 101`（$r \in \{0,1,2,3,4\}$）：严格按序抽取 `W_0 (F, 128)`、`b_0 (128,)`、`W_1 (128, 128)`、`b_1 (128,)`、`W_2 (128, 128)`、`b_2 (128,)`、`W_3 (128, 128)`、`b_3 (128,)`（均为 `standard_normal` `float64`），随后对每个 $b_k$ 乘以 `bias_scale = 0.25`；
- **源 RFF 流** `src_rff_seed(k) = r * 10007 + 202 + 37*k`（$k = 0..3$ 独立流）：对配置列表中每个子带 $(\eta_b, m_b)$ 按序抽取 `Z_b = standard_normal((128, m_b))` 与 `phi_b = uniform(0.0, 2*pi, size=(m_b,))`，随后令 $\Omega_{k,b} = Z_b / \max(\eta_b d_{\text{med},k}, 10^{-4})$；
- **目标亲和 RFF 流** `tgt_rff_seed(k) = r * 10007 + 505 + 37*k`（$k = 0..3$ 独立流）：总宽度锁定 **`M_T = 512` / 跳**，子带顺序 `[(0.20, 256), (0.80, 256)]`，按完全相同的先 `Z_b` 后 `phi_b` 顺序抽取，令 $\Omega_{k,b}^T = Z_b / \max(\eta_b d_{\text{med},k}^T, 10^{-4})$，输出缩放因子为 **$\sqrt{2/512}$**。

#### (b) 无 BatchNorm 多跳节点编码与全局源 RMS（零分块均化误差）
统一潜维 $D = 128$、自环偏置 $\epsilon_{\text{hop}} = 0.314159265$、增益 `1.5`。在源域全部节点（按图 `gid` 升序 + 局域节点索引全局排序，按确定性节点/边块流式累加，严禁构造稠密节点邻接矩阵）上**先精确累加全局平方和再开方**得到 4 个正标量 $s_0, s_1, s_2, s_3$（严禁对各分块 RMS 取均值！）：
$$s_0 = \max\!\left(\sqrt{\frac{1}{D \cdot N_{\text{node}}^S}\sum_{v \in V_S}\|x_v W_0\|_2^2},\; 10^{-6}\right),\qquad u_v^{(0)} = \tanh\!\left(1.5\,\frac{x_v W_0}{s_0} + b_0\right)$$
对 $k = 1, 2, 3$：
$$z_v^{(k)} = (1 + \epsilon_{\text{hop}})\,u_v^{(k-1)} + \sum_{j \in \mathcal{N}(v)} u_j^{(k-1)},\qquad s_k = \max\!\left(\sqrt{\frac{1}{D \cdot N_{\text{node}}^S}\sum_{v \in V_S}\|z_v^{(k)} W_k\|_2^2},\; 10^{-6}\right),\qquad u_v^{(k)} = \tanh\!\left(1.5\,\frac{z_v^{(k)} W_k}{s_k} + b_k\right)$$
节点中间激活仅驻留于源训练进程本地临时内存以供下一跳计算、距离中位数采样与图级读出使用；读出完成后即刻释放，**绝不写入交付包或磁盘缓存**。目标端复用同种子再生 $(W_k, b_k)$ 与源端 4 个标量 $(s_0..s_3)$。

#### (c) 精确中点中位数距离标量（`float64` 全局确定性采样）
对每跳 $k \in \{0, 1, 2, 3\}$，在按 `(gid, local_node_idx)` 全局升序排列的 $N_{\text{node}}^S$ 个节点上（拒绝 $N_{\text{node}}^S = 0$）：若 $N_{\text{node}}^S \le 512$ 取全部索引，否则取 512 个精确整数全局前缀索引 $\lfloor j(N_{\text{node}}^S - 1)/511 \rfloor$（$j = 0..511$，含首尾）。以显式 `float64` 差值计算所有上三角对 $(i < j)$ 的欧氏距离平方 $D_{ij}^2 = \|u_i^{(k)} - u_j^{(k)}\|_2^2$，筛选严格正集 $D_{\text{nz}}^2 = \{D_{ij}^2 : D_{ij}^2 > 10^{-8}\}$：
- 若 $D_{\text{nz}}^2$ 非空，对其排序后取**常规中点中位数**（`numpy.median`：奇数取中项，偶数取中间两平方值的算术平均，而非下中位数），令 $d_{\text{med},k} = \max(\sqrt{\operatorname{median}(D_{\text{nz}}^2)}, 10^{-4})$；
- 若 $N_{\text{node}}^S < 2$ 或 $D_{\text{nz}}^2$ 为空，回退 $d_{\text{med},k} = 1.0$。

#### (d) 多尺度 Bochner RFF + 直接 0/1 跳线性均值通道
对 `specrff_main`，每跳 $k \in \{0,1,2,3\}$ 采用三尺度谱混合 $\mathcal{B}_{\text{ms3}} = [(0.15, 512), (0.50, 256), (1.50, 256)]$（总宽 $M = 1,024$ / 跳，分带流式计算以控内存）：
$$\psi_k(v) = \sqrt{\frac{2}{M}}\,\Big[\cos\!\big(u_v^{(k)}\Omega_{k,b} + \phi_{k,b}\big)\Big]_{b=1}^3 \in \mathbb{R}^{M},\qquad \Phi_k^{\text{sum}}(G) = \sum_{v \in V(G)} \psi_k(v) \in \mathbb{R}^{M}$$
同时无条件拼接直接 0/1 跳度归一化线性均值特征（共 $2F$ 维，对任意图 $G$ 节点均值行随机算子）：
$$\bar{x}^{(0)}(G) = \frac{1}{|V(G)|}\sum_{v \in V(G)} x_v,\qquad \bar{x}^{(1)}(G) = \frac{1}{|V(G)|}\sum_{v \in V(G)} \frac{1}{1+d_v}\!\left(x_v + \sum_{j \in \mathcal{N}(v)} x_j\right)$$
整图特征按固定块序拼接为 $\Phi(G) = [\Phi_0^{\text{sum}}, \Phi_1^{\text{sum}}, \Phi_2^{\text{sum}}, \Phi_3^{\text{sum}}, \bar{x}^{(0)}, \bar{x}^{(1)}] \in \mathbb{R}^{P}$（$P = 4,096 + 2F$）。对照模型 `ctrl_rff_narrow` 使用单窄带 `[(0.15, 1024)]` 且无直接线性块（$P = 4,096$）；`ctrl_lin_sgc` 仅使用 $[\bar{x}^{(0)}, \bar{x}^{(1)}]$（$P = 2F$）。

#### (e) 无抵消精确 Primal / $t$-公式 Woodbury 修正牛顿法与严格失败合同
源端求解唯一严格凸 L2 逻辑回归（$\lambda_{\text{reg}} = 1.0$，截距无惩罚，从 $(w^{(0)}, b^{(0)}) = (\mathbf{0}, 0)$ 出发；若当前源域实际出现的类别数 $< 2$ 则立即报错中止，单类仅含 1 个少数类样本时数学合法且允许）：
$$\min_{w \in \mathbb{R}^P,\, b \in \mathbb{R}}\; \mathcal{L}(w, b) = \sum_{i=1}^{N_S} \operatorname{softplus}(u_i) + \frac{\lambda_{\text{reg}}}{2}\|w\|_2^2,\qquad z_i = \Phi(G_i^S)^\top w + b,\quad u_i = (1 - 2y_i^S) z_i$$
- **无抵消一阶残差与二阶曲率**：令 $\sigma_{\text{pos}}(x) = \exp(-\operatorname{logaddexp}(0, -x))$，则 $r_i = p_i - y_i^S = (1 - 2y_i^S)\sigma_{\text{pos}}(u_i)$（完全避免正尾 $1 - p_i$ 减法抵消），精确未截断梯度 $g_w = X_S^\top r + \lambda_{\text{reg}} w$、$g_b = \mathbf{1}^\top r$；精确曲率 $h_i = \exp(-\operatorname{logaddexp}(0, -z_i) - \operatorname{logaddexp}(0, z_i))$；统一截断对角阵 $s_i = \max(h_i, 10^{-14})$、$S = \operatorname{diag}(s)$。两条分支求解完全相同的**修正牛顿线性系统** $H_{\text{mod}}\Delta = g$（目标值 $\mathcal{L}$ 与停止梯度 $g$ 始终使用未截断精确值）：
  - **小特征分支（$P \le N_S$）**：构造 $(P+1)\times(P+1)$ 精确对称海森 $H_{\text{mod}} = \begin{bmatrix}\lambda_{\text{reg}} I_P + B^\top B & B^\top a \\ a^\top B & a^\top a\end{bmatrix}$（$a = S^{1/2}\mathbf{1},\, B = S^{1/2} X_S$，必要时按固定行块累加 $B^\top B$），经 Cholesky 分解与三角求解得 $(\Delta w, \Delta b)$；
  - **宽特征分支（$P > N_S$，无抵消 $t$-公式 Woodbury）**：为彻底消除常规 Woodbury 中 $g_w - \dots$ 与 $g_b - v^\top u_1$ 在病态矩阵下的灾难性抵消，采用代数完全恒等且零新增超参的 **$t$-公式**：
    $$M = I_{N_S} + \lambda_{\text{reg}}^{-1} B B^\top = L_M L_M^\top,\qquad t = r \oslash a - B w,\qquad q = L_M^{-1} a,\qquad \tilde{t} = L_M^{-1} t$$
    $$\Delta b = \frac{q^\top \tilde{t}}{q^\top q},\qquad \Delta w = w + \frac{1}{\lambda_{\text{reg}}} B^\top L_M^{-\top}\big(\tilde{t} - q\,\Delta b\big)$$
    全部逆作用仅经三角求解完成，且 $q^\top q = \|L_M^{-1} a\|_2^2 \ge \|a\|_2^2 / (1 + \lambda_{\text{reg}}^{-1}\|B\|_2^2) > 0$。
- **步长合法性校验与无抵消 Armijo 线搜索**：
  1. 线性系统校验：要求 $(\Delta w, \Delta b)$ 全有限、严格下降 $g_w^\top \Delta w + g_b \Delta b > 0$，且满块修正海森相对残差 $\|H_{\text{mod}}\Delta - g\|_\infty / \max(1.0, \|g\|_\infty) \le 10^{-6}$（按矩阵-向量乘 $v_{\text{lin}} = B\Delta w + a\Delta b$、$(H_{\text{mod}}\Delta)_w = \lambda_{\text{reg}}\Delta w + B^\top v_{\text{lin}}$、$(H_{\text{mod}}\Delta)_b = a^\top v_{\text{lin}}$ 以 $O(N_S P)$ 精确计算，绝不在宽分支分配 $P\times P$ 阵；任一失败立即中止，禁止静默放行）；
  2. 稳定对数损失差：对候选更新 $\theta_{\text{cand}} = \theta - \alpha \Delta$（$\delta w = -\alpha \Delta w,\, \delta b = -\alpha \Delta b,\, d_i = (1-2y_i^S)(x_i^\top \delta w + \delta b)$），当 $|d_i| < 0.5$ 时采用无抵消公式 $\Delta \ell_i = \operatorname{log1p}(\sigma_{\text{pos}}(u_i)\operatorname{expm1}(d_i))$，否则采用 $\operatorname{logaddexp}(0, u_i + d_i) - \operatorname{logaddexp}(0, u_i)$；正则差采用精确式 $\Delta \text{pen} = \lambda_{\text{reg}}\,\delta w^\top(w + \tfrac{1}{2}\delta w)$，总差 $\Delta \mathcal{L} = \sum_i \Delta \ell_i + \Delta \text{pen}$ 采用确定性补偿求和（Neumaier/Kahan）；
  3. 试探序列：按 $j = 0, 1, \dots, 30$（共 31 次试探：1 次满步 + 至多 30 次折半，$\alpha = 2^{-j}$）选取**首个**有限且满足 $\Delta \mathcal{L} \le -10^{-4}\alpha(g_w^\top\Delta w + g_b\Delta b)$ 的步长；
- **唯一闭环收敛与失败合同（消除容差灰区）**：
  - 每次更新前及第 `max_iter = 100` 次更新后均重算精确未截断梯度残差 $r_g = \max(\|g_w\|_\infty, |g_b|)$；
  - **仅当 $r_g \le 10^{-10}$ 且全部参数有限时记为成功收敛**；
  - 凡 Cholesky 失败、块残差超标、非下降方向、31 次 Armijo 耗尽、非有限值或第 100 步更新后仍 $r_g > 10^{-10}$，一律**失败闭环中止（fail-closed）**、写入详细失败收据并阻断整个运行放行。

#### (f) 封闭递归交付包白名单（`schema_version = "sfgda_v31_pkg_v1"`）
- **`specrff_main` 与 `ctrl_rff_narrow` 精确顶层键**：`{schema_version, model_id, input_spec, encoder_spec, rff_spec, primal_w, primal_b, config, sha256_manifest}`；
- **`ctrl_lin_sgc` 精确顶层键**：`{schema_version, model_id, input_spec, target_encoder_spec, primal_w, primal_b, config, sha256_manifest}`。其中 **`target_encoder_spec`** 仅含 `{seed, dim=128, eps_hop, tanh_gain, bias_scale, scales[4]}`（由同源训练节点无标签确定性计算并经单测验证与 `specrff_main` 逐位一致，**不含 `med_ds` 与 `rff_spec`**），仅授权给 `ctrl_lin_sgc/rw` 用于在目标端构造与主模型完全一致的非线性目标亲和图；`ctrl_lin_sgc/raw` 严禁读取 `target_encoder_spec`（其 5 种子确定性输出可能完全一致，计入计划拟合数但绝不视作 5 次独立随机证据）；
- **递归封闭校验与规范摘要**：导出方与导入方双向独立拒收任何额外嵌套键、重复 JSON 键、pickle/object 载荷、视图残留底层存储（`primal_w` 必须导出新拷贝的连续拥有 `float64` 向量并核验精确字节数 `8*P`）、非有限叶节点、源路径/样本数/样本 ID/RNG 状态/投影行/距离矩阵或训练收据（训练与收敛收据独立存放于包外供协调器核验）。`sha256_manifest` 对除自身外的规范升序紧凑 ASCII 元数据及各数组成员的精确小端 IEEE-754 原始字节、dtype 与 shape 计算规范 SHA-256；外层交付包文件摘要由协调器独立认证。

---

### 2.3 阶段二（目标端 `K=0`）：无源样本目标亲和图 + 瑞利商自适应随机游走平滑

目标端按 `gid` 升序排列当前单个无标签目标分片 $\mathcal{D}_T = \{G_1^T, \dots, G_{N_T}^T\}$（拒绝 $N_T = 0$、重复 `gid` 或空图 $|V|=0$；允许含节点但无结构边的图），所有操作严格在 `float64` 下完成：

1. **冻结初稿分数**：按各自模型规范计算初稿边际 $s_{0,j} = \Phi_{\text{model}}(G_j^T)^\top w + b$（`ctrl_rff_narrow/raw` 仅用自身单窄带权重；`ctrl_lin_sgc/raw` 仅用自身线性均值权重）。
2. **构建无源样本目标亲和图 $W_T$**（`specrff_main`、以及采用匹配目标几何的 `ctrl_rff_narrow/rw` 与 `ctrl_lin_sgc/rw` 均由各自交付包中的 `seed` 与源 `scales[4]` 再生完全一致的 4 跳目标节点编码 $U_T^{(k)}$）：
   - 按 §2.2(c) 完全相同的全局 512 节点中点中位数规则仅在目标域上求 4 个标量 $d_{\text{med},k}^T$；
   - 以目标流 `tgt_rff_seed(k)` 生成双尺度目标 RFF $\mathcal{B}_T = [(0.20, 256), (0.80, 256)]$（总宽 `512` / 跳，系数 $\sqrt{2/512}$），对每跳计算整图 `sum` 与 `mean` 共 8 个向量块并各自按 $\operatorname{unit}(v) = \mathbf{0}$ 若 $\|v\|_2 \le 10^{-12}$ 否则 $v / \|v\|_2$ 归一化（注：在非零截断外 $\operatorname{unit}(\text{sum}/n) = \operatorname{unit}(\text{sum})$，该 8 块等效于赋予 RFF 通道 `8/10` 权重、中心化直接线性通道 `2/10` 权重，本版本有意保留此配权以与先导探索严格一致）；
   - **`rff_plus_lin`（默认模式）**：另拼入经**等图权目标域中心化**（双遍参考平移均值 `m_ref + mean(m - m_ref)` 减少求和舍入，不宣称无限精度免疫）后的直接 0/1 跳线性均值块 $\tilde{m}_0(G_j)$、$\tilde{m}_1(G_j)$（各自 $\operatorname{unit}(\cdot)$ 归一化；由于 0/1 跳均值算子行随机，精确算术下任意加性后编码平移 $\delta$ 在 $\tilde{m}_0, \tilde{m}_1$ 中精确抵消），将全部 10 块拼接后再做总 $\operatorname{unit}(\cdot)$ 归一化得 $z_j^T$；
   - **`rff_only`（对照模式）**：仅将 8 个归一化目标 RFF 块拼接后做总 $\operatorname{unit}(\cdot)$ 归一化得 $z_j^T$；
   - **确定性分块 Top-$k$ 稀疏亲和图**：按行块（每块 $\le 2,048$ 行）计算精确 `float64` 余弦内积 $\tilde{S}_{ij} = \langle z_i^T, z_j^T \rangle$（强制 $\tilde{S}_{ii} = 0$），在**每个完整行内**仅保留严格正非对角项 $\{\tilde{S}_{ij} > 0,\, j \ne i\}$，按**先降序 `float64` 相似度、后升序唯一 `gid`**（在指数化前打破平局）一次性精确选取 $k_{\max} = \min(25, N_T - 1, \#\{\tilde{S}_{ij}>0\})$ 个近邻并复用其前 $k \in \{10, 15, 25\}$ 项前缀；取 $W_{ij}^{\text{dir}} = (\tilde{S}_{ij})^p$（$p \in \{1, 2\}$，复用同一余弦值），加权并集对称化 $W_T = \frac{1}{2}(W^{\text{dir}} + (W^{\text{dir}})^\top)$（缺失边权为 0，单向边权减半），记 $d_i = \sum_j (W_T)_{ij}$ 与活跃非孤立集 $I_+ = \{i : d_i > 0\}$。
3. **无标签 $D$-中心化瑞利商启发式 $\hat{\gamma}_{\text{Ray}}$（仅适用于 `ray_*` 规则）**：
   - 每个模型/对照均基于**自身**初稿边际 $s_0$ 计算。记 $d_{\text{sum}} = \sum_{i} d_i$。若 $d_{\text{sum}} \le 10^{-12}$，置 $\rho = 0$；否则令 $\bar{s}_0^D = (d^\top s_0) / d_{\text{sum}}$、$\tilde{s}_0 = s_0 - \bar{s}_0^D \mathbf{1}$、$q_{\text{den}} = \sum_i d_i \tilde{s}_{0,i}^2$；若 $q_{\text{den}} \le 10^{-18}$ 置 $\rho = 0$，否则以无抵消平方和计算：
     $$\rho(s_0) = \operatorname{clip}\!\left(\frac{\frac{1}{2}\sum_{i,j} (W_T)_{ij}(\tilde{s}_{0,i} - \tilde{s}_{0,j})^2}{q_{\text{den}}},\; 0,\; 2\right),\qquad \hat{\gamma}_{\text{Ray}}(s_0) = \operatorname{clip}\!\left(\frac{c_{\text{ray}}\,\rho(s_0)}{\max(1 - 0.5\,\rho(s_0),\, 0.25)},\; 0,\; 3.0\right)$$
4. **可执行拉普拉斯算子与稀疏 PPR 不动点求解（严格隔离孤立点与恒定回退边界）**：
   令 $J = \operatorname{diag}(\mathbb{I}[d_i > 0])$、$C = \operatorname{diag}(d_i^{-1/2}\text{ on }I_+,\, 0\text{ else})$、$D_+^{-1} = \operatorname{diag}(d_i^{-1}\text{ on }I_+,\, 0\text{ else})$，统一定义两个可执行算子：
   - **随机游走（`rw`，主方法）**：$T_{\text{rw}} = D_+^{-1} W_T$，$L_{\text{rw}} = J - T_{\text{rw}}$；
   - **对称归一化（`sym`，对照）**：$T_{\text{sym}} = C W_T C$，$L_{\text{sym}} = J - T_{\text{sym}} = C(D - W_T)C$（确保孤立点同样满足 $f_i = s_{0,i}$，不会被误乘 $\frac{1}{1+\gamma}$ 收缩！）。
   - **回退与执行规则（消除常值捷径冲突）**：
     - 若 $\gamma = 0$ 或亲和图无边（$I_+ = \varnothing$），两者均直接返回 $f = s_0$（0 次迭代）；
     - 瑞利保护（$d_{\text{sum}} \le 10^{-12}$ 或 $q_{\text{den}} \le 10^{-18} \implies \rho = 0, \gamma = 0$）**仅适用于 `ray_*` 规则**；
     - 对任何**固定 $\gamma > 0$ 规则**（包括 `sym / "1.0"` 与 `rw / "0.25".."4.0"`），只要 $I_+ \ne \varnothing$ 一律**原样执行注册迭代**，**严禁在常值 $s_0$ 下跳过 `sym`**！
   - **稀疏迭代与单一闭环阈值**：从 $f^{(0)} = s_0$ 出发，记 $T \in \{T_{\text{rw}}, T_{\text{sym}}\}$、$L \in \{L_{\text{rw}}, L_{\text{sym}}\}$，最多执行 `max_iter = 500` 步：
     $$f_i^{(t+1)} = \begin{cases}\dfrac{s_{0,i} + \gamma (T f^{(t)})_i}{1+\gamma}, & i \in I_+ \\ s_{0,i}, & i \notin I_+\end{cases}$$
     每步计算实际缩放无穷残差 $r_{\text{ppr}}^{(t)} = \|(I + \gamma L) f^{(t)} - s_0\|_\infty / \max(1.0, \|s_0\|_\infty)$，**仅当 $r_{\text{ppr}}^{(t)} \le 10^{-12}$ 且全有限时成功停止**；超过 500 步未达标或出现非有限值立即**失败闭环中止**。二分类决策为精确 `float64` 判定 $\hat{y}_j = \mathbb{I}[f_j \ge 0.0]$，ROC-AUC 在 $f$ 上以精确整数 `wins2` 计算。

---

## 3. 严格数学理论与证明

### 定理 1（条件多尺度 Bochner RKHS 无偏性、紧方差界与仿射线性保真）
固定源端编码器、节点嵌入及不依赖 RFF 抽样的带宽 $\sigma_{k,b} > 0$；考虑理想化独立随机特征实验（每坐标频率 $\omega_j \sim \mathcal{N}(0, \sigma_{k,b}^{-2} I_D)$ 与相位 $\phi_j \sim \operatorname{Unif}[0, 2\pi)$ 独立，各子带定额 $m_b$，$\sum_{b=1}^3 m_b = M = 1,024$，5 个确定性种子为该分布的固定实现）。令 $\psi_k(u) = \sqrt{\frac{2}{M}}[\cos(\omega_j^\top u + \phi_j)]_{j=1}^M$、$K_b(u, u') = \exp(-\|u - u'\|_2^2 / (2\sigma_{k,b}^2))$、$\alpha_b = m_b / M$（主模型权重为 $(\frac{1}{2}, \frac{1}{4}, \frac{1}{4})$）。则：
1. **无偏核逼近与精确紧方差**：对任意 $u, u' \in \mathbb{R}^D$，
   $$\mathbb{E}\big[\langle \psi_k(u), \psi_k(u') \rangle\big] = \sum_{b=1}^3 \alpha_b K_b(u, u') \triangleq K_{\text{ms}}^{(k)}(u, u')$$
   $$\operatorname{Var}\big[\langle \psi_k(u), \psi_k(u') \rangle\big] = \frac{1}{M^2}\sum_{b=1}^3 m_b\!\left(1 - K_b(u,u')^2 + \frac{1}{2}K_b(u,u')^4\right) \le \frac{1}{M}$$
   由线性性，整图加性读出 $\langle \Phi_k^{\text{sum}}(G), \Phi_k^{\text{sum}}(G') \rangle$ 是节点加性核 $\sum_{v\in G}\sum_{v'\in G'} K_{\text{ms}}^{(k)}(u_v^{(k)}, u_{v'}^{(k)})$ 的无偏估计，且由节点对协方差 Cauchy-Schwarz 不等式有整图级方差界 $\operatorname{Var}\le (|V(G)|\,|V(G')|)^2 / M$。（注：后续 L2 归一化、kNN、逻辑回归与自适应平滑不继承上述无偏性；零源样本交付性质属 §2.2(f) 的序列化与流程不变量，独立于 Bochner 定理。）
2. **范数集中性与仿射线性可表示性**：对任意固定节点 $u$ 满足 $\mathbb{E}[\|\psi_k(u)\|_2^2] = 1$ 与确定性上界 $\|\psi_k(u)\|_2^2 \le 2$；对任意不依赖 RFF 抽样的有限节点集 $U$ 及 $t > 0$，由 Hoeffding 不等式与联合界得：
   $$\Pr\!\left(\max_{u \in U}\big|\|\psi_k(u)\|_2^2 - 1\big| \ge t\right) \le 2|U|\exp\!\left(-\frac{M t^2}{2}\right)$$
   此外，将直接线性块 $[\bar{x}^{(0)}(G), \bar{x}^{(1)}(G)]$ 拼接进 $\Phi(G)$ 并保留无惩罚截距 $b$ 后，任意 $\mathbb{R}^F$ 中的仿射线性均值预测器 $a^\top \bar{x}^{(0)}(G) + c$ 均可由将其他块权重置零精确表示（有限样本正则训练不保证必恢复该解，不宣称无条件抗坍缩保证）。

**证明**：对单坐标 $Z = 2\cos(\omega^\top u + \phi)\cos(\omega^\top u' + \phi) = \cos(\omega^\top(u-u')) + \cos(\omega^\top(u+u') + 2\phi)$。在固定 $\omega$ 条件下，对 $\phi \sim \operatorname{Unif}[0, 2\pi)$ 求期望得和角项均值为 $0$、二阶矩为 $\frac{1}{2}$、与差角项交叉期望为 $0$。对 $\omega \sim \mathcal{N}(0, \sigma_b^{-2}I_D)$，由高斯特征函数得 $\mathbb{E}[\cos(\omega^\top\Delta)] = K_b$ 且 $\mathbb{E}[\cos^2(\omega^\top\Delta)] = \frac{1}{2}(1 + \mathbb{E}[\cos(2\omega^\top\Delta)]) = \frac{1}{2}(1 + K_b^4)$。故 $\mathbb{E}[Z] = K_b$、$\mathbb{E}[Z^2] = 1 + \frac{1}{2}K_b^4$、$\operatorname{Var}(Z) = 1 - K_b^2 + \frac{1}{2}K_b^4 \in [\frac{1}{2}, 1]$。各坐标独立相加除以 $M$ 即得期望与精确方差界 $\le 1/M$；对整图核 $\sum_{p=1}^{|V||V'|} \hat{K}_p$，由 $\operatorname{Cov}(\hat{K}_p, \hat{K}_q) \le \sqrt{\operatorname{Var}(\hat{K}_p)\operatorname{Var}(\hat{K}_q)} \le 1/M$ 得整图方差 $\le (|V||V'|)^2/M$。取 $u' = u$ 得 $Y_j = 2\cos^2(\omega_j^\top u + \phi_j) \in [0, 2]$ 独立且 $\mathbb{E}[Y_j] = 1$，故 $\mathbb{E}[\|\psi_k(u)\|_2^2]=1$、$\|\psi_k(u)\|_2^2 \le 2$，对均值 $\frac{1}{M}\sum_{j=1}^M Y_j$ 应用区间长 $2$ 的 Hoeffding 不等式并跨 $u \in U$ 取联合界立得集中不等式。仿射可表示性由块拼接与自由截距 $b$ 直接成立。$\blacksquare$

---

### 定理 2（严格凸性、子水平强制性与修正牛顿 Primal-$t$ 公式代数恒等性）
设源域同时包含两类样本（$\sum_i y_i^S \in \{1, \dots, N_S-1\}$）且 $\lambda_{\text{reg}} > 0$。则：
1. **严格凸强制与唯一全局极小**：在实算术下，$\mathcal{L}(w, b)$ 在 $\mathbb{R}^{P+1}$ 上严格凸（任意非零方向 $(a_w, a_b)$ 的二阶方向导数为 $\lambda_{\text{reg}}\|a_w\|_2^2 + \sum_i h_i (x_i^\top a_w + a_b)^2 > 0$，注：自由截距方向无全局一致强凸常数）且强制，从而存在**唯一**全局极小值点 $(w^*, b^*)$；
2. **修正牛顿 $t$-公式代数恒等性**：对任意共同的严格正对角阵 $S = \operatorname{diag}(s)$（$s_i > 0$，例如统一地板 $s_i = \max(h_i, 10^{-14})$），令 $a = S^{1/2}\mathbf{1}$、$B = S^{1/2} X_S$、$A = \lambda_{\text{reg}} I_P + B^\top B$、$v = B^\top a$、$M = I_{N_S} + \lambda_{\text{reg}}^{-1} B B^\top = L_M L_M^\top$，则 §2.2(e) 的 $t$-公式步长 $(\Delta w, \Delta b)$ 与直接求解 $(P+1)\times(P+1)$ 修正牛顿线性系统 $H_{\text{mod}}\Delta = g$ **代数完全恒等**，且分母满足 $q^\top q = \|L_M^{-1} a\|_2^2 \ge \frac{\|a\|_2^2}{1 + \lambda_{\text{reg}}^{-1}\|B\|_2^2} > 0$。（注：有限精度浮点收敛性不由凸性自动保证，须按 §2.2(e) 实测未截断梯度残差 $\le 10^{-10}$ 闭环检验。）

**证明**：(1) 对任意实数 $C \ge 0$ 与子水平集 $\{(w,b) : \mathcal{L}(w,b) \le C\}$：由每项逻辑损失 $\operatorname{softplus}(u_i) > 0$ 得 $\frac{\lambda_{\text{reg}}}{2}\|w\|_2^2 \le C \implies \|w\|_2 \le \sqrt{2C/\lambda_{\text{reg}}}$，从而对全部样本有 $|x_i^\top w| \le R_C \triangleq \max_i \|x_i\|_2 \sqrt{2C/\lambda_{\text{reg}}}$。取任一负样本 $i_-$（$y_{i_-}^S = 0$），$\operatorname{softplus}(x_{i_-}^\top w + b) \le C \implies b \le R_C + \log(e^C - 1)$；取任一正样本 $i_+$（$y_{i_+}^S = 1$），$\operatorname{softplus}(-x_{i_+}^\top w - b) \le C \implies b \ge -R_C - \log(e^C - 1)$。故任意子水平集闭且有界（强制），结合连续性与严格凸性即得唯一极小值点。
(2) 记 $t = r \oslash a - B w$，直接展开得 $g_w = B^\top(r \oslash a) + \lambda_{\text{reg}} w = (\lambda_{\text{reg}} I_P + B^\top B) w + B^\top t = A w + B^\top t$ 与 $g_b = a^\top(r \oslash a) = v^\top w + a^\top t$。由矩阵恒等式 $A^{-1} B^\top = \lambda_{\text{reg}}^{-1} B^\top M^{-1}$ 与 $I_{N_S} - B A^{-1} B^\top = M^{-1} = L_M^{-\top} L_M^{-1}$，由块方程第一行 $A \Delta w + B^\top a \Delta b = A w + B^\top t$ 解得 $\Delta w = w + A^{-1} B^\top (t - a \Delta b) = w + \lambda_{\text{reg}}^{-1} B^\top M^{-1}(t - a\Delta b)$；代入第二行 $v^\top \Delta w + a^\top a \Delta b = v^\top w + a^\top t$ 后 $v^\top w$ 精确消去，整理得 $a^\top(I - B A^{-1} B^\top)a\,\Delta b = a^\top(I - B A^{-1} B^\top)t \iff (q^\top q)\Delta b = q^\top \tilde{t}$，回代即得 $\Delta w = w + \lambda_{\text{reg}}^{-1} B^\top L_M^{-\top}(\tilde{t} - q\Delta b)$。最后由 $\lambda_{\max}(M) \le 1 + \lambda_{\text{reg}}^{-1}\|B\|_2^2$ 得 $q^\top q = a^\top M^{-1} a \ge \|a\|_2^2 / (1 + \lambda_{\text{reg}}^{-1}\|B\|_2^2) > 0$。$\blacksquare$

---

### 定理 3（随机游走平滑的平移等变性、连通分量极值原理、变分等价、线性收缩与 `L_sym` 对比）
设 $W_T \in \mathbb{R}_{\ge 0}^{N_T \times N_T}$ 对称且对角为零，$d_i = \sum_j (W_T)_{ij}$，$I_+ = \{i : d_i > 0\}$，$L_{\text{rw}}$ 与 $L_{\text{sym}}$ 按 §2.3 第 4 步定义。则对任意 $\gamma \ge 0$：
1. **M-矩阵可逆与行随机算子**：$I + \gamma L_{\text{rw}}$ 在 $I_+$ 上为严格对角占优 Z-矩阵（占优余量 $1$）、在 $I_+^c$ 上为单位阵，故非奇异，且 $P_\gamma^{\text{rw}} = (I + \gamma L_{\text{rw}})^{-1}$ 在 $I_+$ 上展开为 Neumann 级数 $(1-\beta)\sum_{j\ge 0}\beta^j T_{\text{rw}}^j$（$\beta = \gamma/(1+\gamma)$），逐元非负行随机，满足 $P_\gamma^{\text{rw}}\mathbf{1} = \mathbf{1}$ 与逐连通分量度加权均值守恒 $d_{\mathcal{C}}^\top (P_\gamma^{\text{rw}} s_0)_{\mathcal{C}} = d_{\mathcal{C}}^\top (s_0)_{\mathcal{C}}$；
2. **精确平移等变性与逐分量最大模原理**：固定 $W_T$ 下，对任意 $c \in \mathbb{R}$ 有 $P_\gamma^{\text{rw}}(s_0 + c\mathbf{1}) = P_\gamma^{\text{rw}} s_0 + c\mathbf{1}$（注：该等变性不意味着零阈值分类结果平移不变，且重算平移输入后的 $W_T$ 属不同操作），且对每个连通分量 $\mathcal{C}$ 内所有 $i \in \mathcal{C}$ 成立 $\min_{j\in\mathcal{C}} s_{0,j} \le (P_\gamma^{\text{rw}} s_0)_i \le \max_{j\in\mathcal{C}} s_{0,j}$；孤立点 $i \notin I_+$ 恒有 $(P_\gamma^{\text{rw}} s_0)_i = s_{0,i}$。由于中心化瑞利商 $\rho(s_0 + c\mathbf{1}) = \rho(s_0)$，复合自适应算子在固定 $W_T$ 下同样保持精确平移等变性。
   - **与 `L_sym` 的本质对比**：对 $P_\gamma^{\text{sym}} = (I + \gamma L_{\text{sym}})^{-1}$，当 $\gamma > 0$ 时，$L_{\text{sym}}$ 在每个活跃连通分量上的零空间由 $\sqrt{d_{\mathcal{C}}}$ 张成，因此常值向量 $\mathbf{1}$ 精确保持不变**当且仅当每个活跃连通分量内部都是正则图**（不同分量可具不同度数）；在任意非正则分量（如星形图）上必有 $P_\gamma^{\text{sym}}\mathbf{1} \ne \mathbf{1}$。
3. **变分等价与图能量平滑**：在 $I_+$ 上，$f^* = P_\gamma^{\text{rw}} s_0$ 唯一极小化严格凸二次能量
   $$\mathcal{J}(f) = \frac{1}{2}\sum_{i \in I_+} d_i (f_i - s_{0,i})^2 + \frac{\gamma}{4}\sum_{i,j \in I_+} (W_T)_{ij}(f_i - f_j)^2$$
   （有序双重求和系数 $\gamma/4$），且必降低加权拉普拉斯能量：$f^{*\top} L f^* = \sum_j \frac{\lambda_j \hat{s}_{0,j}^2}{(1+\gamma\lambda_j)^2} \le s_0^\top L s_0$（$\gamma > 0$ 且正模态能量非零时严格小于；注：能量平滑本身不蕴含分类准确率提升）。
4. **精确稀疏迭代收缩与残差误差证书**：在实算术下，从 $f^{(0)} = s_0$ 出发：
   - **`rw` 迭代**在**无穷范数**下精确按 $\beta = \gamma/(1+\gamma)$ 线性收缩（对任意图含二分图均成立）：$\|f^{(t)} - P_\gamma^{\text{rw}} s_0\|_\infty \le \beta^t \|s_0 - P_\gamma^{\text{rw}} s_0\|_\infty$，且任意候选解满足严格误差证书 $\|f - P_\gamma^{\text{rw}} s_0\|_\infty \le \|(I+\gamma L_{\text{rw}})f - s_0\|_\infty$；
   - **`sym` 迭代**因对称矩阵 $T_{\text{sym}}$ 谱落于 $[-1, 1]$，在**2-范数**下精确按 $\beta$ 收缩（注：在无穷范数下星形图单步可扩张，绝不套用无穷范数收缩证明），且残差 $r = (I + \gamma L_{\text{sym}})f - s_0$ 满足误差界 $\|f - P_\gamma^{\text{sym}} s_0\|_2 \le \|r\|_2 \le \sqrt{|I_+|}\,\|r\|_\infty$。

**证明**：(1)–(2) $I+\gamma L_{\text{rw}}$ 在 $I_+$ 上对角为 $1+\gamma$、非对角绝对值和为 $\gamma$，故 $I+\gamma L_{\text{rw}} = (1+\gamma)(I - \beta T_{\text{rw}})$，因 $\|T_{\text{rw}}\|_\infty = 1$ 且 $\beta \in [0, 1)$，Neumann 级数绝对收敛并逐元非负；$T_{\text{rw}}\mathbf{1}_{I_+} = \mathbf{1}_{I_+}$ 与 $d_{\mathcal{C}}^\top T_{\text{rw},\mathcal{C}} = d_{\mathcal{C}}^\top$ 给出行随机性、平移等变性、分量极值与度加权均值守恒。对 `L_sym`，$(L_{\text{sym}} x)^\top x = \frac{1}{2}\sum_{i,j} W_{ij}(x_i/\sqrt{d_i} - x_j/\sqrt{d_j})^2 = 0$ 当且仅当 $x_i/\sqrt{d_i}$ 在各连通分量上为常数，故常值 $x = \mathbf{1}$ 处于零空间当且仅当各活跃分量内 $d_i$ 为常数。
(3) $\nabla_{f_{I_+}}\mathcal{J}(f) = D_{I_+}(f - s_0) + \gamma(D_{I_+}-W_{I_+})f = 0 \iff (I+\gamma L_{\text{rw}})f_{I_+} = s_{0,I_+}$；能量不等式由定理 4 广义特征展开直接成立。
(4) 对 `rw`，误差 $e^{(t+1)} = \beta T_{\text{rw}} e^{(t)}$（孤立行 $e_i \equiv 0$）且 $\|T_{\text{rw}}\|_\infty = 1$ 给出无穷范数收缩；由 $\|P_\gamma^{\text{rw}}\|_\infty = 1$ 得 $\|f - P_\gamma^{\text{rw}} s_0\|_\infty = \|P_\gamma^{\text{rw}}((I+\gamma L_{\text{rw}})f - s_0)\|_\infty \le \|(I+\gamma L_{\text{rw}})f - s_0\|_\infty$。对 `sym`，$\|T_{\text{sym}}\|_2 \le 1$ 给出 2-范数收缩与 $\|(I+\gamma L_{\text{sym}})^{-1}\|_2 \le 1 \implies \|e\|_2 \le \|r\|_2 \le \sqrt{|I_+|}\,\|r\|_\infty$。$\blacksquare$

---

### 定理 4（目标流形谱滤波条件风险下降与连通图瑞利商单调性）
在非孤立图集 $I_+$（$|I_+|=m \ge 2$，含 $c \ge 1$ 个活跃连通分量）上，设 $D = \operatorname{diag}(d_{I_+})$、$L = D - W_{I_+}$。将对称阵 $D^{-1/2} L D^{-1/2}$ 的标准正交特征向量经 $D^{-1/2}$ 拉回得完备 $D$-标准正交基 $\{u_j\}_{j=1}^m$（$L u_j = \lambda_j D u_j$，$u_j^\top D u_l = \delta_{jl}$，$0 = \lambda_1 = \dots = \lambda_c < \lambda_{c+1} \le \dots \le \lambda_m \le 2$；零模态由全局常数向量 $u_1 \propto \mathbf{1}$ 与 $c-1$ 个分量对比向量张成，所有零模态滤波增益恒为 $1$）。设 $s_0 = f^* + \varepsilon$，在**给定 $W_T$ 条件下**满足 $\mathbb{E}[\hat{\varepsilon}_j \mid W_T] = 0$、$\mathbb{E}[\hat{\varepsilon}_j^2 \mid W_T] = \sigma_\varepsilon^2 > 0$（$\hat{v}_j = u_j^\top D v$），且当 $f^*$ 随机时满足有限二阶矩与条件正交 $\mathbb{E}[\hat{f}_j^* \hat{\varepsilon}_j \mid W_T] = 0$。则：
1. **精确谱滤波器与条件 $D$-MSE 风险**：对任意确定性 $\gamma \ge 0$，$\widehat{(P_\gamma^{\text{rw}} s_0)}_j = \frac{1}{1+\gamma\lambda_j}\hat{s}_{0,j}$，且条件风险满足
   $$R(\gamma \mid W_T) \triangleq \mathbb{E}\big[\|P_\gamma^{\text{rw}} s_0 - f^*\|_D^2 \mid W_T\big] = \sum_{j=1}^m \left[\left(\frac{\gamma \lambda_j}{1+\gamma\lambda_j}\right)^2 \mathbb{E}[\hat{f}_j^{*2} \mid W_T] + \left(\frac{1}{1+\gamma\lambda_j}\right)^2 \sigma_\varepsilon^2\right]$$
2. **局部必降条件风险**：只要 $W_{I_+} \ne 0$（无自环活跃图上有 $\sum_{j=1}^m \lambda_j = m > 0$）且 $\sigma_\varepsilon^2 > 0$，必有 $R'(0^+ \mid W_T) = -2\sigma_\varepsilon^2 \sum_{j=1}^m \lambda_j = -2\sigma_\varepsilon^2 m < 0$，存在 $\gamma_0 > 0$ 使 $(0, \gamma_0)$ 上严格降低条件 $D$-MSE。
3. **正模态 Wiener 最优性与连通图（$c = 1$）瑞利商单调性**：令正模态集 $J_+ = \{j : \lambda_j > 0\}$（$r = |J_+| = m - c \ge 1$），设光滑先验 $\mathbb{E}[\hat{f}_j^{*2} \mid W_T] = \tau^2 / \lambda_j$（$\tau^2 > 0, j \in J_+$）并保持零模态不变。则在所有保零模态的逐模态标量线性滤波器中，最小化正模态条件 $D$-MSE 的最优增益精确为 $h^*(\lambda_j) = \frac{1}{1 + \gamma^*\lambda_j}$（$\gamma^* = \sigma_\varepsilon^2 / \tau^2$）。进一步，**当活跃目标图连通（$c = 1$）时**，全局 $D$-中心化精确消除全部零模态，期望瑞利商比（$S = \sum_{j\in J_+}\lambda_j$、$H = \sum_{j\in J_+}\lambda_j^{-1}$）为
   $$\bar{\rho}(\gamma^*) \triangleq \frac{\mathbb{E}[\tilde{s}_0^\top L \tilde{s}_0 \mid W_T]}{\mathbb{E}[\tilde{s}_0^\top D \tilde{s}_0 \mid W_T]} = \frac{r + \gamma^* S}{H + \gamma^* r}$$
   其关于 $\gamma^* \in [0, \infty)$ 的导数分子为 $S H - r^2 \ge 0$，**当且仅当至少存在两个不等的正特征值时严格单调递增**。

**证明**：(1)–(2) 由 $D$-正交 Parseval 恒等式及 $\mathbb{E}[\hat{f}_j^*\hat{\varepsilon}_j \mid W_T] = 0$ 直接展开得 $R(\gamma \mid W_T)$（无需模态间独立假设）；对 $\gamma$ 在 $0^+$ 求导且由 $\operatorname{tr}(D^{-1/2} L D^{-1/2}) = \operatorname{tr}(I_m - T_{\text{sym}}) = m$ 得 $R'(0^+ \mid W_T) = -2\sigma_\varepsilon^2 m < 0$。
(3) 对 $j \in J_+$ 最小化 $(1-h_j)^2(\tau^2/\lambda_j) + h_j^2\sigma_\varepsilon^2$ 得 $h_j^* = (1 + \gamma^*\lambda_j)^{-1}$。当 $c=1$ 时仅有唯一零模态 $u_1 \propto \mathbf{1}$，全局 $D$-中心化 $\tilde{s}_0 = s_0 - \bar{s}_0^D\mathbf{1}$ 精确投影到正模态子空间 $\operatorname{span}\{u_j : j \in J_+\}$，代入 $\mathbb{E}[\hat{s}_{0,j}^2 \mid W_T] = \tau^2(\lambda_j^{-1} + \gamma^*)$ 约去 $\tau^2$ 得 $\bar{\rho}(\gamma^*)$；其导数 $\bar{\rho}'(\gamma^*) = (S H - r^2)/(H + \gamma^* r)^2 \ge 0$，由 Cauchy-Schwarz 不等式，严格大于 0 当且仅当 $\{\lambda_j\}_{j\in J_+}$ 不全相等。$\blacksquare$

> **非连通图边界反例与诚实启发式声明**：
> - **非连通图反例（$c > 1$）**：当活跃图有 $c > 1$ 个连通分量时，全局 $D$-中心化仍会在分母保留 $c-1$ 个分量对比零模态的信号/噪声能量（记为 $A\tau^2 + (c-1)\sigma_\varepsilon^2$），此时 $\bar{\rho}_{\text{global}}(\gamma^*) = \frac{r + \gamma^* S}{H + A + \gamma^*(r + c - 1)}$，其导数符号为 $S(H+A) - r(r+c-1)$，**可以严格递减**（例如无权边 $K_2$ 与三点路径 $P_3$ 并集，特征值 $(0,0,1,2,2)$，$A=0$ 时 $\bar{\rho}_{\text{global}}(t) = (3+5t)/(2+4t)$ 严格递减；若改用逐连通分量 $D$-中心化则恢复单调性）。为保持与已验证估计器一致并避免引入分量碎片敏感性，本版本保留全局 $D$-中心化估计器，同时将连通分量数 $c$、孤立点比例、正度数范围、$\gamma$ 截断/饱和比例、分量对比能量占比、$\|P_1^{\text{sym}}\mathbf{1} - \mathbf{1}\|_\infty$ 与加权拉普拉斯能量比 $f^\top L f / s_0^\top L s_0$ 登记为**只读机制诊断指标**（不参与任何调参或放行决策）；
> - **启发式定位**：期望之比不等于经验瑞利商之期望，$\gamma^* = 0$ 时 $\bar{\rho}(0) = r/H > 0$ 而 Wiener 最优为 $0$，且默认 $c_{\text{ray}} = 2$ 在 $\rho \ge 6/7$ 时饱和于 $\gamma = 3.0$；此外固定 $\gamma$ 的局部 $D$-MSE 下降不蕴含数据依赖 $\hat{\gamma}_{\text{Ray}}$ 或分类准确率/AUC 的必然提升。因此 $\hat{\gamma}_{\text{Ray}}$ 严格定位为**受谱理论启发的可证伪启发式**，必须在全量闭式网格中与固定 $\gamma \in \{0.25..4.0\}$ 正面实证检验。

---

## 4. 消融对照体系、全量超参搜索（109 组）、复杂度与资源规划

### 4.1 训练模型名册（零 100 轮深度 GNN 训练，每源仅 3 次凸拟合）

| 模型标识 | 源分类器特征定义（全数据集统一零分流） | 活跃参数量 | 源端拟合数 / 源-种子 | 目标亲和图几何与对照作用 |
|---|---|---:|---:|---|
| **`specrff_main`**（主模型） | 4 跳三尺度 RFF `[(0.15,512),(0.50,256),(1.50,256)]`（4,096）+ 直接 0/1 跳线性均值（$2F$） | `4,097 + 2F` | 1 次凸拟合 | 主方法载体（承载 `V31 默认`、109 组闭式搜索与同体目标消融） |
| **`ctrl_rff_narrow`**（窄带宽等宽对照） | 4 跳单窄尺度 RFF `[(0.15,1024)]`（4,096），无多尺度、无直接线性通道 | `4,097` | 1 次凸拟合 | **打包消融**（同时移除多尺度频带与直接线性通道，不可拆分为两项独立效应）：检验两者联合机制的必要性（尤以 `FRANKENSTEIN` 高维连续特征为试金石）；`/rw` 变体使用自身 `encoder_spec` 再生共同 `rff_plus_lin` 目标图并在自身初稿分数上算 $\hat{\gamma}_{\text{Ray}}$ |
| **`ctrl_lin_sgc`**（纯线性均值对照） | 仅直接 0/1 跳度归一化线性均值 $[\bar{x}^{(0)}, \bar{x}^{(1)}]$（$2F$） | `1 + 2F` | 1 次凸拟合 | 检验多跳非线性 RFF 核相对纯线性均值分类器的结构增益；`/raw` 仅用自身线性权重，`/rw` 经获准的 `target_encoder_spec` 构造匹配的非线性目标亲和图（明确定位为“纯线性源分类器 + 匹配非线性目标图”） |

* **历史同划分深度 GNN 参考锚点（严格分列，不作本次同跑头对头显著性宣称）**：
  - 引用已封存 `SFGDA-v3` 正式运行 `sfgda-v3-phase1-01`（`rescored=True`，`report.json` SHA-256 `60d44964b4aa3c8b1c53b423c6f0292c0229e885c1ff8c5cbf414a3a10e61663`、`summary.json` SHA-256 `022637fe5ad373d6221a1ef2cead8826178110d449a642cb76fdb337ae2b6924`、`analysis.json` SHA-256 `20a549147e199b096f7de4cda8e66aa710fcf7afc0836647bbec1cb575248b49`），在核验 Phase 1 划分摘要一致后作历史同划分参考（注意架构、优化、容量、随机流与拟合预算均不同）。其 `analysis.json` 精确 6 基准均值（6 位小数锁定于 `configs/plan.json`）：`plain_last_sum` (`0.642161 / 0.678568`)、`plain_jk_mean_sum` (`0.663297 / 0.695138`)、`dualenc_scalehop_raw` (`0.662606 / 0.709559`，对应键 `dualenc_scalehop/ctrl_frozen_raw_6unif`)、`V3_default` (`0.642535 / 0.702009`)、`V3_DevBest` (`0.665621 / 0.704928`，对应键 `grid/none/0.0/rawprob_sum/1.0/bayes_logit`)、`ctrl_ttbn_plain` (`0.603327 / 0.681415`)、`ctrl_im_simplex` (`0.639488 / 0.688644`)、`ctrl_mlls_em` (`0.658942 / 0.702009`)。
  - **默认外部主对比基线**：**USBD（KDD '26）**原文公开 `0→{1,2,3}` 背景值（独立 `K=20` 合成基轨道，仅 `Mutagenicity` N/E `70.73 / 69.77`、`NCI1` N/E `62.57 / 63.50`，4 列表共 12 个已发表单元格，均值 `66.64%`；其余未发表单元格严格留 `—`，每列胜出按 `x/3` 记，不跨协议混算总分）。

### 4.2 全量目标端闭式超参搜索（精确 109 组，规范摘要锁定）

在 `specrff_main` 的冻结初稿分数 $s_0$ 上，单次无标签推理闭式穷举精确去重 5 元组 `(affinity_mode, knn, sim_pow, laplacian, gamma_rule)`（规范排序列表紧凑 ASCII JSON SHA-256 锁定为 **`3d818aab1fdf09c621b9d9bef4d99fddec9321fa3768fefc4e549a62536573b1`**；小域退化或截断重合绝不删减键）：
1. **冻结零适配点（1 组）**：`("none", 0, "none", "none", "0.0")`（即 `ctrl_frozen_specrff`）；
2. **平滑网格（`2 × 3 × 2 × 9 = 108` 组）**：`{"rff_only", "rff_plus_lin"} × {10, 15, 25} × {"cos1", "cos2"} × ({("rw", g) : g in {"0.25","0.5","1.0","2.0","4.0","ray_1.0","ray_2.0","ray_3.0"}} ∪ {("sym", "1.0")})`。
- **预注册主配置（`V31 默认`）**：`("rff_plus_lin", 15, "cos1", "rw", "ray_2.0")`；
- **规范控制别名与清晰机制对比轴**（零额外模型或格点）：
  - `ctrl_frozen_specrff` = `specrff_main` + `("none", 0, "none", "none", "0.0")`
  - `ctrl_sym_laplacian` = `specrff_main` + `("rff_plus_lin", 15, "cos1", "sym", "1.0")`
  - `ctrl_fixed_gamma1` = `specrff_main` + `("rff_plus_lin", 15, "cos1", "rw", "1.0")`（与 `ctrl_sym_laplacian` 正交隔离算子 `L_rw` vs `L_sym`；与 `V31 默认` 正交隔离自适应 $\hat{\gamma}_{\text{Ray}}$ vs 固定 $\gamma=1$）
  - `ctrl_rff_only_aff` = `specrff_main` + `("rff_only", 15, "cos1", "rw", "ray_2.0")`（同时与 `("rff_only", 15, "cos1", "rw", "1.0")` 配合做固定 $\gamma$ 下的亲和图对比）
  - 其余 4 个跨模型对照：`ctrl_rff_narrow/raw`、`ctrl_rff_narrow/rw`、`ctrl_lin_sgc/raw`、`ctrl_lin_sgc/rw`（均在 `configs/plan.json` 中使用精确类型化五元组键定义，无自由字符串解析）。
- **逻辑评测规模（源拟合复用于 3 个目标方向）**：
  - **Phase 1**：6 基准 × 4 源 × 5 种子 = 120 源-种子单元 × 3 模型 = **360 次凸拟合**；6×12×5 = 360 方向-种子单元，含 `360 × 109 = 39,240` 主网格评测 + `360 × 4 = 1,440` 跨模型对照评测 = **40,680 条逻辑评测记录**；
  - **Phase 2**：5 基准 × 4 源 × 5 种子 = 100 源-种子单元 × 3 模型 = **300 次凸拟合**；5×12×5 = 300 方向-种子单元 × 9 个锁定变体（5 个主模型别名 + 4 个跨模型对照；若 `V31_DevBest` 与其他 4 个主别名之一重合则验证输出逐位一致、不替换替补键，每单元实际 8 或 9 项独立计算）= **2,700 条逻辑评测记录**。
- **开发集事后统一最优（`V31 统一最优` / `V31_DevBest`）**：仅当 Phase 1 `valid == True` 时，从 109 个网格键中以精确有理数 `Fraction` 唯一选取 `min(grid_109, key=(-six_mean_acc, -six_mean_auc, typed_tuple))`（字符串槽按字节升序 ASCII 保留 `".0"` 拼写，整数槽按整数升序，杜绝首次出现依赖）；明确标注为事后开发探索。

### 4.3 解析复杂度、确定性分块与实测预检预算（不作未验证耗时/显存承诺）

- **计算与存储解析上界**（以大规模域 $N \approx 10,282$、主模型 $P \approx 4,096 + 2F$ 为例，未接触任何确认集原始数据）：
  - 逻辑回归每步修改牛顿：$O(N P^2 + P^3)$（$P \le N$）或 $O(N^2 P + N^3)$（$P > N$），主工作存储 $O(N P + \min(N, P)^2)$（单份 $N \times P$ `float64` 矩阵在 $P=4,096$ 下约 `321 MiB`，$(P+1)^2$ 系统约 `128 MiB`，另计缩放与 Cholesky 缓冲）；
  - 节点多跳与 RFF 流式归约：严禁构造稠密节点邻接矩阵；采用双上限确定性分块（每块至多 `2,048` 张图且节点数 $\le 32,768$，单张超大巨图按确定性节点/边块与 RFF 子带流式累加，保持精确全局 `(gid, local_node_idx)` 前缀索引与归约顺序），上一跳节点激活在下一跳与池化完成后即刻释放；
  - 目标亲和图与稀疏 PPR：全对精确余弦代价 $O(N_T^2 d_z)$，按至多 `2,048 × N_T` 行块流式计算并一次性抽取每行稳定 Top-25，随后按 `(affinity_mode, k)` 依次构造稀疏 CSR（$\operatorname{nnz} \le 2 N_T k$，如 $N_T=10,282, k=25$ 单份 CSR 约 `5.9–7.9 MiB`，另计排序/对称化与迭代缓冲），单次 PPR 代价 $O(t N_T k)$，完成后即释放，绝不分配稠密 $N_T \times N_T$ 矩阵。
- **预检与并发绑定**：在正式运行前先于 CPU 合成最坏形状分析内存峰值，再在获准的对应阶段执行远端预检以实测确定重任务并发数（遵循 `AGENTS.md` 按 vCPU 70%–80% 与显存安全上限下调至 4–8 或 12 进程、CPU 数值库强制单线程），并将设备、并发与允许重试策略绑定进批准凭证，全程记录实测峰值内存、迭代步数、耗时与执行计数。

---

## 5. 可证伪科学假设、精确有理数评分与唯一放行/确认合同

### 5.1 科学假设（与门控及对照精确对齐）
- **H1（目标端流形平滑增益）**：`V31 默认` 在 Phase 1 6 基准上相对自身冻结源端 `ctrl_frozen_specrff` 实现 6/6 基准 ROC-AUC 严格正增益（$\Delta \text{AUC} > 0$）以及显著的 6 基准均值 Accuracy / ROC-AUC 提升（区分 6/6 AUC 胜出与 6/6 Acc 胜出）；
- **H2（随机游走算子与瑞利自适应实证检验）**：在 Phase 1 6 基准均值上，`V31 默认` 优于同亲和图对称归一化 `ctrl_sym_laplacian`（注：主门控同时改变算子与 $\gamma$；我们另以 `ctrl_fixed_gamma1` vs `ctrl_sym_laplacian` 独立隔离算子效应，以 `V31 默认` vs `ctrl_fixed_gamma1` 描述性报告自适应效应）；
- **H3（超越纯线性并跨越历史深度 GNN 描述性参考线）**：`V31 默认` 在 6/6 基准双指标上显著超过同跑 `ctrl_lin_sgc/raw` 与 `ctrl_lin_sgc/rw`，并跨越历史 `SFGDA-v3 rescored=True` 冻结锚点绝对阈值（`plain_jk_mean_sum` 均 Acc $+1.50$ pp、`dualenc_scalehop_raw` 均 AUC $+1.00$ pp；注：`V3_DevBest` 均 Acc 为 `0.665621` 高于 `plain_jk_mean_sum`，该 `+1.50` 描述仅针对 `plain_jk_mean_sum` 冻结锚点，且属无显著性检验的描述性阈值）；
- **H4（跨模态冷确认池组均值泛化）**：若 Phase 1 达标并经主控独立核验签批后开启 Phase 2，`V31 默认` 在 3 个 TU 确认基准组均值（Accuracy）与 2 个 OGB 确认基准组均值（ROC-AUC）上零调参严格超越锁定对照；由于组均值允许单个基准回落，报告将单独列示 `FRANKENSTEIN` N/E 两个高维连续模态基准及 `ctrl_rff_narrow` 打包对比明细。

### 5.2 精确有理数评分、`valid` 完整性谓词与 Phase 1 放行门控
- **精确有理数 `Fraction` 聚合**：独立评分者按 `gid` 对齐冻结输出，以 `float64 f >= 0.0` 计整数 `correct / n`，以等值分组计精确整数 `wins2`（两倍严格胜出加平局数）得 `Fraction(wins2, 2 * n_pos * n_neg)`（若目标单类缺省则仅由评分者记为 `null`，严禁插补 `0.5` 或静默丢弃单元格）。依次对每方向 5 种子取有理数均值、每基准 12 方向等权取均值、各规定基准组等权取均值，全程保持精确有理数直至所有比较与规范序列化完成，仅在人类展示时舍入。
- **完整性谓词 `valid`**：当且仅当以下全部满足时 `valid = True`：获准真实运行、精确名册与全部计划拟合（360/300）及逻辑预测行（40,680/2,700）完整、全部外层摘要验签通过、零数值异常（全部逻辑回归 $r_g \le 10^{-10}$、全部 PPR $r_{\text{ppr}} \le 10^{-12}$、零非有限值、零未获准重试）、联合不可覆盖 `BLIND FREEZE` 完整、独立 `score` 与全新进程 `rescore` 均退出码 0 且评分报告逐字节一致且字面 `rescored is True`、零缺失注册指标。任一失败立即判 `INVALID_RUN_BLOCKED`（Phase 1）或 `HOLD_CONFIRM`（Phase 2），阻断全部下游。
- **Phase 1 唯一布尔放行门控（全部归属 `V31 默认`，精确分数比较）**：
  记 $A(C), U(C)$ 为 6 维精确差值向量（`V31 默认` 减对照 $C$ 的各基准 Accuracy 与 ROC-AUC），$\mu$ 为 6 基准等权均值，$A_0, U_0$ 为 `V31 默认` 绝对 6 基准均值：
  1. **`g_beat_frozen_rff`**：$\mu A(\text{frozen}) \ge \tfrac{5}{1000}$ 且 $\mu U(\text{frozen}) \ge \tfrac{10}{1000}$ 且 $\min_b U_b(\text{frozen}) > 0$（6/6 基准严格正 AUC **增益**）；
  2. **`g_beat_linear_ctrl`**：对 $C \in \{\text{ctrl\_lin\_sgc/raw},\, \text{ctrl\_lin\_sgc/rw}\}$ 各自均满足 $\mu A(C) \ge \tfrac{30}{1000}$、$\mu U(C) \ge \tfrac{30}{1000}$、$\min_b A_b(C) > 0$ 且 $\min_b U_b(C) > 0$；
  3. **`g_beat_sym_laplacian`**：$\mu A(\text{sym}) \ge 0$ 且 $\mu U(\text{sym}) > 0$（严格正平均 AUC **增益**）；
  4. **`g_clear_v3_gnn_bar`**：$A_0 \ge \tfrac{6783}{10000}$ 且 $U_0 \ge \tfrac{7196}{10000}$。
  - **裁决**：仅当 `valid` 且 4 项全真时输出 **`RELEASE_TO_PHASE2`**；`valid` 但任一为假时输出 **`HOLD_DEV_STOP`**（严禁用 `V31_DevBest` 或事后子集覆盖）；`not valid` 输出 **`INVALID_RUN_BLOCKED`**。

### 5.3 Phase 2 独立确认解封授权链与结构化成败判据
- **放行资格与执行权限分离**：用户已预先授权 Phase 1 达标后自动续跑，但 `RELEASE_TO_PHASE2` 本身不直接赋予读取确认集数据的权限。主控须在确认集零读取前提下独立核验 Phase 1 真实运行、版本与代码摘要、360 拟合与 40,680 行完整覆盖、4/4 真谓词、冻结/评分/复算一致摘要、字面 `rescored=True` 与 `V31_DevBest` 合法成员资格，在受信边界内读取并锁定 `FRANKENSTEIN` 官方升序类别码，随后在运行者不可写/不可替换的 root 专属目录（`root:root 0755` 内 `0444` 文件）签发独立的 Phase 2 执行批准凭证（Phase 2 完成后仍须另行联合 `BLIND FREEZE` 并签发独立 Phase 2 评分批准凭证）。
- **Phase 2 结构化确认成败判据（均归属 `V31 默认`，精确分数严格 `>`，组均值 over benchmarks）**：
  令 $T = \{\text{FRANKENSTEIN\_node},\, \text{FRANKENSTEIN\_edge},\, \text{DD\_node}\}$、$O = \{\text{ogbg-molhiv\_node},\, \text{ogbg-molhiv\_edge}\}$。当 `valid == True`（含全部注册指标非空且 `rescored=True`）时，要求联合满足：
  1. 对全部 $C \in \{\text{ctrl\_frozen\_specrff},\, \text{ctrl\_rff\_narrow/rw},\, \text{ctrl\_lin\_sgc/rw}\}$：$\operatorname{mean}_{b \in T}\!\big(\text{Acc}_b(\text{V31\_default}) - \text{Acc}_b(C)\big) > 0$；
  2. 对全部 $C \in \{\text{ctrl\_frozen\_specrff},\, \text{ctrl\_lin\_sgc/rw}\}$：$\operatorname{mean}_{b \in O}\!\big(\text{AUC}_b(\text{V31\_default}) - \text{AUC}_b(C)\big) > 0$。
  - **裁决**：`not valid` → **`HOLD_CONFIRM`**；`valid` 且 5 项严格不等式全真 → **`CONFIRMED`**；`valid` 但任一为假（含精确相等）→ **`NOT_CONFIRMED`**。

---

## 6. R2 对 R1 审阅阻断项（B1–B6）的逐条闭合对照表

| R1 阻断项 | R2 闭合修改与精确落点 |
|---|---|
| **B1**（线性对照目标几何缺失 + 封闭 Schema + 隐私措辞） | 为 `ctrl_lin_sgc` 显式授权最小 `target_encoder_spec`（`seed` + 4 个 `scales`，无 `med_ds`/无 `rff_spec`，`raw` 禁用）；发布 `sfgda_v31_pkg_v1` 递归封闭白名单；补充 `input_spec` 参数计数与无差分隐私声明，明确 $F = F_{\text{raw}}+2$ |
| **B2**（`L_sym` 算子/孤立点/常值捷径冲突） | 锁定 $L_{\text{sym}} = J - C W_T C$ 保持孤立点不变及 2-范数收缩界；将 $\rho=0$ 保护严格限定于 `ray_*` 规则，固定 $\gamma > 0$（含 `sym/1.0`）在非空 $W_T$ 下原样执行 |
| **B3**（Woodbury 抵消 + 修正牛顿口径 + 容差灰区） | 改用无抵消 $t$-公式 Woodbury 与统一地板修正牛顿；加入稳定对数损失差 Armijo 线搜索与块残差/下降检验；锁定唯一闭环阈值（逻辑回归 $\le 10^{-10}$，PPR $\le 10^{-12}$），彻底消除灰区 |
| **B4**（定理 1 方差与集中性 + 定理 2 强制性 + 定理 4 非连通反例） | 定理 1 锁定精确紧方差 $\le 1/M$ 与 Hoeffding 集中界；定理 2 补齐子水平强制性证明；定理 3 补平移等变性、分量守恒与能量平滑；定理 4(3) 严格限定连通活跃图（$c=1$），显式给出 $K_2 \sqcup P_3$ 非连通反例与只读诊断，定性为可证伪启发式 |
| **B5**（历史精度 + 类型化控制键 + 精确分数门控与确认规则） | 按 `analysis.json` 修正全部 6 位历史均值并锁定摘要与键映射；改用类型化五元组控制键与规范 109 键摘要；锁定 `Fraction` 聚合、`valid` 标志、显式 $\Delta > 0$、Phase 2 组均值结构化判据与 `SOP §5` 引用 |
| **B6**（预处理精度、RNG 顺序、分块内存、权限与探索日志） | 锁定源训练全集、原生 `float64`、全局流式 RMS、`PCG64` 抽取顺序、中点中位数、`512` 目标宽度、`8/10` 权重说明、双上限分块与预检资源绑定、五角色与 root 专属两阶段确认批准链，修正 `EXPLORATION_LOG_CN.md` 精度与归属 |
