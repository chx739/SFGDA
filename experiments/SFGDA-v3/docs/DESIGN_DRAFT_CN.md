# 无源图域适应中的双重偏移解耦：跨尺度多跳频谱共识与协变量鲁棒先验校准

*Decoupling Structural Covariate and Label Shifts in Source-Free Graph Domain Adaptation via Multi-Scale Spectral Consensus and Soft-BBSE Calibration (**SpecShift-GDA** / `SFGDA-v3`)*

**研究设计稿（R3 定稿） · 图级闭集分类 · 单源白盒单骨干 · 严格 `K=0` 批量无标签适应**

---

## 1. Research Question

**当图数据的节点规模与连边密度在源域与目标域间发生 3–5 倍剧烈偏移，且源图与源标签在部署后完全不可访问（`K=0`）时，为什么主流无源域适应范式（TT-BN、熵最小化、信息最大化 IM、纯尺度不变读出）会跨数据集大面积失效？能否仅凭单个冻结源骨干与少量源端严格样本外聚合标量，在目标端无标签、零反向传播地同时识别并解耦“结构协变量偏移”与“结构耦合标签先验偏移”？**

在图级域适应基准中，按节点数或边数切分四域后（`0` 为最大图，`3` 为最小图），跨域迁移同时触发两类性质截然不同的统计偏移：

1. **结构协变量偏移（感受野与读出尺度失配）**：图规模放大时，深跳（3 跳）消息传递容易过平滑或激活偏移，而浅跳（1/2 跳）局部子图保持稳健；同时，不同任务对“子结构比例（`mean`）”与“子结构多重性（`sum`）”的依赖方向相反——纯 `mean` 在 `Mutagenicity` 上表现强劲，却在 `NCI1`/`PROTEINS` 上相对 `sum` 骤降 5–10 个百分点。
2. **结构耦合标签偏移（隐蔽的类先验反转）**：图规模 $N$ 往往与类别 $Y$ 强相关。在开发集（`Mutagenicity`/`NCI1`/`PROTEINS`）上，四域正类先验 $P(Y=1)$ 分别呈 `[0.52, 0.33, 0.40, 0.53]`、**`[0.73, 0.51, 0.43, 0.34]`**（跨度 41 个百分点）与 **`[0.17, 0.26, 0.42, 0.76]`**（跨度 59 个百分点）。

本文围绕以下三个可证伪科学问题展开：

1. **多视角共识可识别性**：在目标域无标签且未知目标先验 $\pi_T \in (0, 1)$ 时，跨尺度（`sum`/`mean`）与多跳（`1/2/3` 跳）专家组之间的无标签软投票协方差，能否在无需目标标签的条件下反映各专家的目标判别分离度并抑制坍缩头？
2. **协变量扰动下的无源先验可恢复性**：当目标域同时存在残余结构协变量偏移与高达 40–59% 的标签先验偏移时，基于源端严格嵌套样本外（OOF-CV）校准矩的一阶软矩黑盒偏移估计（Soft-BBSE），能否在固定点态源缩放下稳定恢复未知目标类先验 $\pi_T$，并优于全似然比方法（MLLS EM）与均匀边际假设（IM）？
3. **单骨干闭式适配的端到端净收益与排序保序性**：在单一共享 3 层 GIN 骨干、目标端零反向传播与零合成图的源端可控 `K=0` 聚合元数据边界下，将“跨尺度多跳频谱共识”与“Soft-BBSE 先验校准”结合，能否在**严格保持 ROC-AUC 排序性能恒等**的前提下，跨数据集与偏移方向一致提升分类准确率，并在零触碰的独立确认池上复现？

本文协议归类为**源端可控、带聚合类统计元数据的图级闭集无源域适应（Source-Controlled SF-GDA with Aggregate Class Statistics）**：源端可按本方法训练并交付冻结源骨干参数与至多 **15 个源端 OOF 聚合标量**（主架构 15 个、仅测默认配置的分离干对照 11 个），不交付任何源图、源样本嵌入、源标签或合成源图；目标端严格 `K=0` 批量无标签闭式适配（零反向传播）。默认外部主对比基线为 **USBD（KDD '26）**（其向目标端交付 $K=20$ 张带标签合成谱图基并重训代理模型，属不同权限轨迹，见 [baseline.md](../../../docs/baseline.md)）。

---

## 2. Motivation

### 2.1 为什么常规 SFDA / TTA 目标在图尺寸偏移下系统性失效

| 常见范式 | 隐含假设 | 在图尺寸偏移下的失效机理 |
|---|---|---|
| 信息最大化 IM（$H(\bar p)-\overline{H(p)}$） | 目标类边际接近均衡（$\pi_T \approx 0.5$） | 面对 `0.17` vs `0.76` 的类先验反转，最大化 $H(\bar p)$ 强制把预测拉向 50/50，破坏真实决策边界 |
| 测试时批归一化（TT-BN） | 源与目标的批统计量差异仅为纯协变量仿射漂移，类别占比与判别方向不变 | 重估目标层均值/方差会把强先验偏移和图尺寸分布混入中心化偏移中，在极端偏移下损害分类边界 |
| 源端单头 `mean` / 正齐次尺度不变读出 | 类条件决策边界完全独立于图规模 $N$ | 虽在 `4×` 复制下零翻转并提升 `Mutagenicity` 排序，但抹掉了规模耦合的先验截距，导致 `NCI1`/`PROTEINS` 准确率骤降 |
| 仅凭无监督熵最小化 / 置信度自训练 | 边际幅值越大的头越准确 | 膨胀偏移下部分头的边际幅值与饱和度失配，熵最小化反而把权重压向过自信错误头 |
| 合成图蒸馏（USBD，KDD '26） | 允许源端交付 $K=20$ 张带标签合成源图并在目标端重训代理 GNN | 属合成样本交付权限轨迹（非零源图/纯参数+统计量边界），且未显式建模结构耦合标签先验偏移 |

### 2.2 双重偏移解耦的核心直觉

对任意目标域评分函数 $s(G)\in\mathbb{R}$，整图二分类误差由**排序质量（ROC-AUC）**与**决策阈值（类先验截距）**共同决定。`SpecShift-GDA` 将二者显式解耦为两阶段闭式无源适配：

- **阶段一（排序引擎 `Spec-Weight`）**：共享 3 层 GIN 输出 $L=3$ 跳 $\times$ $\{\text{sum}, \text{mean}\}$ 共 $M=6$ 个互补读出头；目标端先用无标签目标 RMS 均衡单头幅值防止尺度劫持，再利用 6 个头软投票的非对角协方差识别目标判别分离度、抑制坍缩头。
- **阶段二（阈值引擎 `SpecShift-Cal`）**：**严格使用源端固定的 OOF 缩放尺度 $\max(s_m, \varepsilon)$** 构造点态独立同分布（i.i.d.）摘要分数（避免目标随机分母 $r_{T,m}$ 在纯标签偏移下扭曲条件矩并破坏 Hoeffding 独立性！），结合源端严格嵌套 OOF-CV 交付的一阶类条件软均值 $(\widehat\mu_{S,0}, \widehat\mu_{S,1})$ 无标签估计 $\widehat\pi_T^{(\lambda)}$，再对阶段一的共识分数施加严格单调的阈值校准，精确保证 ROC-AUC 零损伤。

### 2.3 相关工作定位

| 方向与代表工作 | 已有进展 | 本文的本质区别 |
|---|---|---|
| 图级/节点迁移 SF-GDA：GALA (TPAMI'24)、RNA (IJCAI'24)；以及在图级基准中被适配对比的 SOGA (WSDM'24，原面向节点级无源适应) 与 GraphCTA (WWW'24，原面向节点/双向适应) | 通过图扩散重构、子图排序或伪标签一致性微调目标网络 | 放弃高风险目标端伪标签反传与隐含均衡边际假设，将图级适配转化为两阶段闭式频谱共识 + 一阶先验校准 |
| 合成图基蒸馏：USBD (KDD'26) | 源端双层蒸馏 $K=20$ 张带标签谱图基，目标端重训代理模型 | 严格不交付合成图与源标签、目标端零反传重训，并直接解耦结构协变量与结构耦合标签偏移 |
| 无监督频谱元学习：Dawid–Skene (1979)、Jaffe–Nadler–Kluger (AISTATS'15/ICML'16) | 利用条件独立分类器的非对角协方差秩-1 结构无监督估计准确率 | 推广至单骨干 GNN 的跨尺度×多跳读出库，提出无凹偏 `cross_scale` 分块算子与有限多起点坐标下降，并给出残余相关保序充要条件 |
| 标签偏移校准：Saerens EM (2002)、BBSE (Lipton et al., ICML'18)、BCTS+MLLS (Alexandari et al., ICML'20) | 在纯标签偏移下利用样本外源校准模型恢复 $\pi_T$ | 证明在固定源缩放下，一阶 Soft-BBSE 同时保持纯标签偏移一致性、Hoeffding 有限样本集中性与联合协变量漂移线性误差界 |

---

## 3. Method (`SpecShift-GDA` / `SFGDA-v3`)

### 3.1 统一输入接口与单骨干跨尺度多跳源模型（`ScaleHop-GIN`）

**统一输入预处理（严禁按数据集名、路径、规模或类别编号含义分支切换）**：
所有图均规范化为无向简单图（去自环、去重边、对称存储无向边对）。输入节点特征张量由以下统一接口仅按已登记模态字段自动拼接（全部统计量仅在当前训练子集内拟合）：
1. **离散整数节点列**（TU `node_labels` 单列，或 OGB `node_attributes` 多列整数原子编码）：每列独立在当前训练子集内拟合有序词表 `vocab_tokens` 并做 one-hot 编码，目标未见编码统一映射至该列末尾唯一 OOV 槽位；
2. **连续实值节点属性**（如 `FRANKENSTEIN` 的浮点 `node_attributes`）：仅按当前训练子集均值与总体标准差（下限 $10^{-6}$）做逐维 z-score 标准化；
3. **固定局部度特征**：末尾统一拼接两维 $[\log(1+d_v),\, d_v/(1+d_v)]$。无边特征时不使用边编码，全模型仅依据输入矩阵维度 $F$ 初始化首层线性映射，骨干深度与宽度跨全部数据集严格同一。

**共享 3 层 GIN 编码器**（沿用 `SFGDA-v2.1` 已核验的带偏置编码器结构）：层宽 $d=128$，`dropout=0.0`，每层含两层带偏置线性映射、ReLU 与仿射 `BatchNorm1d(128, eps=1e-5)`：
$$
H^{(l)} = \operatorname{BN}_l\!\Big(\operatorname{ReLU}\big(W_l^{(2)}\operatorname{ReLU}(W_l^{(1)}((I+A)H^{(l-1)}) + b_l^{(1)}) + b_l^{(2)}\big)\Big), \qquad H^{(0)} = X.
\tag{1}
$$
**跨尺度多跳读出库（$M=6$ 个独立读出头）**：对每跳 $l\in\{1,2,3\}$ 同时计算
$$
g_{l,\text{sum}}(G) = \sum_{v\in V} H^{(l)}_v, \qquad g_{l,\text{mean}}(G) = \frac{1}{|V|}\sum_{v\in V} H^{(l)}_v.
\tag{2}
$$
记 $m\in\{1,2,3\}$ 对应 $(\text{sum}, l=1,2,3)$，$m\in\{4,5,6\}$ 对应 $(\text{mean}, l=1,2,3)$。每个头配备独立带偏置投影与 `GraphBN(128, eps=1e-5)`：
$$
z^{(m)}(G) = W_m^{\text{cls}}\,\operatorname{L2Norm}_\varepsilon\!\Big(W_m^{(2)}\operatorname{ReLU}\big(\operatorname{GraphBN}_m(W_m^{(1)} g_m(G) + b_m^{(1)})\big) + b_m^{(2)}\Big) + b_m^{\text{cls}} \in \mathbb{R}^2,
\tag{3}
$$
其中 $\varepsilon = 10^{-12}$，规范 `float64` 边际为 $M_m(G) = z^{(m)}_1(G) - z^{(m)}_0(G) \in \mathbb{R}$。
*(注：因 $\operatorname{L2Norm}_\varepsilon$ 将倒数第二层约束在单位球面，单头原始边际由 $\|W_{m,1}^{\text{cls}} - W_{m,0}^{\text{cls}}\|_2 + |b_{m,1}^{\text{cls}} - b_{m,0}^{\text{cls}}|$ 有界，但不同头之间仍可能存在显著的尺度与饱和度差异，仍需显式归一化与校准。)*

**精确参数量披露**：共享带偏置 3 层 GIN 编码器参数量为 $128F + 83{,}456$（首层 `Linear(F,128)` 含偏置 $128F+128$，其余 5 层 `Linear(128,128)` 含偏置共 $82{,}560$，3 层仿射 BN 共 $768$）；每个 `StdHead` 为 $33{,}538$（$16{,}512+256+16{,}512+258$），6 头共 $201{,}228$；`specshift_shared` 总参数量为 **`128F + 284,684`**。

**源端单次联合训练损失**：
$$
\mathcal{L}_S(\theta) = \operatorname{CE}\!\left(\frac{1}{6}\sum_{m=1}^{6} z^{(m)}(G),\, y\right) + \frac{\gamma_{\text{aux}}}{6}\sum_{m=1}^{6}\operatorname{CE}\!\left(z^{(m)}(G),\, y\right), \qquad \gamma_{\text{aux}} = 1.0.
\tag{4}
$$

---

### 3.2 源端严格嵌套样本外（Nested OOF-CV）校准与 15 标量交付

为彻底杜绝“同一留出折标签既选轮数又算校准边际”的乐观泄露，全部 4 个训练家族统一锁定优化器 **Adam（`lr=1e-3`, `weight_decay=1e-12`, `betas=(0.9, 0.999)`, `eps=1e-8`）**、批大小 `32`（末尾长度为 `1` 的单样本批一律跳过）与确定性独立随机数流：每个种子 `seed` 派生 4 条基流 `(trunk_s, head_s, split_s, shuf_s) = seed * 10007 + (101, 202, 303, 404)`；样本按 `gid` 升序排列后切分；外折切分使用 `split_s`，第 $k$ 个外折（$k\in\{0,\dots,K_{\text{cv}}-1\}$）的内层切分使用独立派生种子 `split_s + 1000*(k+1)`，第 $k$ 折第 $e$ 轮的批内洗牌使用 `shuf_s + 1000*k + e`（全源重训取 $k=5$，单头基线的 90/10 验证与重训分别取 $k=0$ 与 $k=5$）。若任一类别样本数 $< 2$ 则立即报错中止。

1. **外层分层划分**：按类标签将 $\mathcal{D}_S$ 分层轮询切分为 $K_{\text{cv}} = \min(5, n_0, n_1)$ 个互斥外折（全部已登记真实源域均满足 $n_0, n_1 \ge 45$，恒有 $K_{\text{cv}}=5$）。
2. **内层无泄露选轮与折外预测（零额外内层重训，共 5 次拟合）**：对外折 $k \in \{0,\dots,K_{\text{cv}}-1\}$，记其余 $K_{\text{cv}}-1$ 折构成外训练集 $\mathcal{D}_S^{(-k)}$。若 $\mathcal{D}_S^{(-k)}$ 各类样本数均 $\ge 3$，则按类分层做 90%/10% 切分——每类 $c\in\{0,1\}$（样本数 $n_c$）精确留出 $v_c = \max(1, \lfloor 0.10\,n_c\rfloor)$ 例组成内验证集 $\mathcal{D}_{S,\text{val}}^{(-k)}$，其余归入内训练集 $\mathcal{D}_{S,\text{in}}^{(-k)}$（极小合成夹具不满足各类 $\ge 3$ 时固定训练轮数 `100`）。仅在 $\mathcal{D}_{S,\text{in}}^{(-k)}$ 上拟合词表/连续标准化并训练 1 个模型（$E_{\max}=100$），**仅依据 $\mathcal{D}_{S,\text{val}}^{(-k)}$ 的公共选轮规则（依次：精确整数 `val_correct` 最大 $\to$ `val_ce` 最小 $\to$ 轮数 `epoch` 最小）选取 $e_k^\star$**（全程零触碰外折 $k$！），用 $\mathcal{D}_{S,\text{in}}^{(-k)}$ 按精确 `float64` 总体矩重算全部 6 个 `GraphBN`，随后对外折 $k$ 样本推理记录严格样本外边际 $M_{\text{oof}, i, \cdot} \in \mathbb{R}^6$。
3. **最终全源重训（第 6 次拟合）**：令 $E^\star = \operatorname{median\_int}(e_1^\star, \dots, e_{K_{\text{cv}}}^\star)$（奇数折取精确中位整数，偶数折取下中位整除 `(a+b)//2`）。在 100% 源域 $\mathcal{D}_S$ 上拟合词表与唯一交付模型 $\theta_S$（共 $E^\star$ 轮），按全源精确 `float64` 总体矩重算全部 6 个 `GraphBN`。
4. **OOF-BCTS 标定与 15 标量交付描述符 $\mathcal{C}_S$**：基于全部 $n_S$ 条严格样本外边际 $M_{\text{oof}}$ 与 $y_S$：
   - 计算源先验 $\pi_S = \frac{1}{n_S}\sum_{i=1}^{n_S} y_{S,i}$ 及每头样本外 RMS 尺度 $s_m = \sqrt{\frac{1}{n_S}\sum_{i=1}^{n_S} M_{\text{oof}, i, m}^2}$（$m=1,\dots,6$）；
   - 定义两组**固定源缩放**摘要分数（$\tilde m_{\text{oof}, i, m}^{\text{src}} = M_{\text{oof}, i, m}/\max(s_m, \varepsilon)$）：
     $$
     u_{\text{ens6}}(G_i) = \frac{1}{6}\sum_{m=1}^{6}\tilde m_{\text{oof}, i, m}^{\text{src}}, \qquad
     u_{\text{sum3}}(G_i) = \frac{1}{3}\sum_{m=1}^{3}\tilde m_{\text{oof}, i, m}^{\text{src}}.
     \tag{5}
     $$
   - 对 $u \in \{\text{ens6}, \text{sum3}\}$ 求解严格凸正则 BCTS（使用数值稳定 `softplus` 与嵌套一维剖面二分/牛顿法，一阶截距残差容差 $|\frac{1}{n_S}\sum p_i - \pi_S| \le 10^{-12}$）：
     $$
     (\hat\beta_u, \hat b_u) = \arg\min_{\beta \in [\beta_{\min}, \beta_{\max}],\, b \in \mathbb{R}} \frac{1}{n_S}\sum_{i=1}^{n_S}\Big[\operatorname{softplus}(\beta u_i + b) - y_{S,i}(\beta u_i + b)\Big] + \frac{\eta_{\text{cal}}}{2}(\beta - 1)^2,
     \tag{6}
     $$
     固定 $\beta_{\min}=0.05, \beta_{\max}=20.0, \eta_{\text{cal}}=10^{-4}$，记录 $\widehat\mu_{S,y}^{(u)} = \frac{1}{n_{S,y}}\sum_{i: y_{S,i}=y}\sigma(\hat\beta_u u_i + \hat b_u)$（$y\in\{0,1\}$）。

**命题 1（BCTS 唯一解与拟合样本精确均值校准）**。对任意有限 OOF 分数向量 $u \in \mathbb{R}^{n_S}$、非退化二类源域（$0 < \pi_S < 1$）与 $\eta_{\text{cal}} > 0$，目标函数式 (6) 在 $[\beta_{\min}, \beta_{\max}]\times\mathbb{R}$ 上严格凸且在 $b$ 上一致强制，存在**唯一有限全局极小点 $(\hat\beta_u, \hat b_u)$**（当 $u$ 为常数时唯一解为 $\hat\beta_u = 1, \hat b_u = \operatorname{logit}(\pi_S) - u$，给出 $\widehat\Delta_S = 0$ 并触发安全回退）。因 $b$ 无边界约束，即使 $\hat\beta_u$ 贴边界也精确满足一阶条件：
$$
\pi_S \widehat\mu_{S,1}^{(u)} + (1-\pi_S)\widehat\mu_{S,0}^{(u)} = \frac{1}{n_S}\sum_{i=1}^{n_S}\sigma(\hat\beta_u u_i + \hat b_u) = \pi_S.
\tag{7}
$$
*(注：式 (7) 严格成立于拟合它的 OOF 样本均值；OOF 折模型与最终全源重训部署模型 $\theta_S$ 之间的分布转移差被显式计入定理 2 的源端估计误差项 $|\widehat\mu_{S,y} - \mu_{S,y}^{(u)}|$ 中，不假定二者自动无差。)*

**按名册精简的交付包白名单（零闲置标量）**：`{model_state_dict, input_spec, calibration_descriptor, config, sha256_manifest}`：
- `specshift_shared`（Phase 1 全量 147 网格）：`calibration_descriptor` 含 **15 个聚合标量**（$\pi_S$ 1 个、$s_1,\dots,s_6$ 6 个、`ens6` 与 `sum3` 各自 $(\hat\beta_u, \hat b_u, \widehat\mu_{S,0}^{(u)}, \widehat\mu_{S,1}^{(u)})$ 共 8 个），全部 15 个在 147 组网格中均有消费；
- `dualenc_scalehop`（仅测 `V3 默认` 与原始冻结锚点）：`calibration_descriptor` 仅交付 **11 个有效标量**（$\pi_S$、$s_1,\dots,s_6$ 与 `ens6` 4 标量，不含未使用的 `sum3` 4 标量）；
- Phase 2 确认池 `specshift_shared`：按锁定的 `V3_DevBest` 实际依赖交付 11 标量（若仅用 `ens6`）或 15 标量（若涉及 `sum3`/`rawprob_sum`）；
- `plain_last_sum` 与 `plain_jk_mean_sum`：不含 `calibration_descriptor`。严禁交付源图、源标签、合成源图、嵌入或样本级缓存。

---

### 3.3 目标端阶段一：目标 RMS 排序均衡与无监督跨尺度频谱共识（`Spec-Weight`）

给定冻结交付包与目标无标签图集 $\mathcal{D}_T = \{G_1,\dots,G_{n_T}\}$，单次无梯度前向获得 `float64` 原始边际矩阵 $M_T \in \mathbb{R}^{n_T \times 6}$。

1. **排序分支目标 RMS 均衡**：仅用于阶段一排序分数构造，
   $$
   r_{T,m} = \sqrt{\frac{1}{n_T}\sum_{i=1}^{n_T} M_{T,i,m}^2}, \qquad
   \tilde m_{i,m}^{\text{rank}} = \begin{cases} M_{T,i,m}/r_{T,m}, & r_{T,m} > \varepsilon, \\ 0, & r_{T,m} \le \varepsilon. \end{cases}
   \tag{8}
   $$
   对所有非退化头（$r_{T,m} > \varepsilon$），式 (8) 严格保持单头符号与排序；退化零头（$r_{T,m} \le \varepsilon$）置零投票。
2. **中心化软投票协方差与三种无监督共识算子**：令 $p_{i,m} = \sigma(M_{T,i,m})$，$\widetilde P_{i,m} = p_{i,m} - \bar p_{T,m}$，$\widehat\Sigma_T = \frac{1}{n_T}\widetilde P_T^\top \widetilde P_T \in \mathbb{R}^{6\times 6}$。（同时在敏感性诊断中记录点态源缩放软投票 $\sigma(M_{T,i,m}/\max(s_m, \varepsilon))$ 的表现以检验 logit 饱和度影响。）按 `cov_mode` 计算未归一化共识权重 $c_m \ge 0$：
   - **`offdiag_rowsum`（预注册默认）**：
     $$
     c_m = \max\!\left(\sum_{m'\neq m} \widehat\Sigma_{T,m,m'},\, 0\right).
     \tag{9a}
     $$
   - **`rank1_offdiag`（盒约束基底无关 3 起点有限循环坐标下降近似求解器）**：面向非对角最小二乘目标 $F(v) = \sum_{m\neq m'}(\widehat\Sigma_{T,m,m'} - v_m v_{m'})^2$，在紧凑盒约束 $v \in [0, 0.5]^6$（因理想目标 $v_m^\star = \sqrt{\pi_T(1-\pi_T)}\Delta_m \le 0.5$ 恒落入该盒，防发散缩放）上执行确定性 **3 起点循环坐标下降**：
     - 起点①：$\operatorname{clip}_{[0, 0.5]}(\sqrt{\max(\text{rowsum}_m, 0)})$；
     - 起点②（**基底无关最大特征子空间投影，彻底消除重特征值旋转歧义**）：取对称非负矩阵 $A_+ = \max(\widehat\Sigma_{\text{off}}, 0)$ 的最大特征值 $\lambda_1$；若 $\lambda_1 > \varepsilon$，收集全部满足 $\lambda_j \ge \lambda_1 - 10^{-12}\max(1, \lambda_1)$ 的正交特征向量构成矩阵 $V_1$，将全 1 向量 $\mathbf{1}_6$ 正交投影到最大特征子空间 $u = V_1(V_1^\top \mathbf{1}_6)$，取 $u_+ = \max(u, 0)$，若 $\|u_+\|_2 > \varepsilon$ 则置起点②为 $\operatorname{clip}_{[0, 0.5]}(\sqrt{\lambda_1}\,u_+/\|u_+\|_2)$，否则退回 $0.25\cdot\mathbf{1}_6$；
     - 起点③：常数 $0.25\cdot\mathbf{1}_6$。
     每起点按固定坐标序 $m=1,\dots,6$ 执行 $T_{\text{cd}}=200$ 轮精确 1D 投影更新（分母 $\le \varepsilon$ 时保留旧坐标 $v_m$ 不置零，确保 $F(v)$ 严格单调不增）：
     $$
     v_m \leftarrow \operatorname{clip}_{[0, 0.5]}\!\left(\frac{\sum_{m'\neq m}\widehat\Sigma_{T,m,m'} v_{m'}}{\sum_{m'\neq m} v_{m'}^2}\right) \quad \text{if}\ \sum_{m'\neq m} v_{m'}^2 > \varepsilon,
     \tag{9b}
     $$
     取三起点中目标 $F(v)$ 最小者（并列按起点序号 ①<②<③）作为候选 $c = v$；**显式回退链**：若 $\sum_m c_m > \varepsilon$ 则直接归一化；否则先尝试 `offdiag_rowsum`（若其总和 $> \varepsilon$），仍不满足则回退均匀权重 $1/6$。
   - **`cross_scale`（跨尺度分块共识）**：记 $S_{\text{sum}}=\{1,2,3\}, S_{\text{mean}}=\{4,5,6\}$，仅累加异尺度非对角块：
     $$
     c_m = \begin{cases} \max(\sum_{m'\in S_{\text{mean}}}\widehat\Sigma_{T,m,m'},\, 0), & m\in S_{\text{sum}}, \\ \max(\sum_{m'\in S_{\text{sum}}}\widehat\Sigma_{T,m,m'},\, 0), & m\in S_{\text{mean}}. \end{cases}
     \tag{9c}
     $$
3. **安全归一化与均匀收缩**：若 $\sum_{j=1}^6 c_j > \varepsilon$，置 $w_m^{\text{spec}} = c_m / \sum_j c_j$，否则回退 $1/6$。经收缩 $\alpha_{\text{spec}} \in [0, 1]$ 得最终阶段一 `float64` 排序分数：
   $$
   w_m = (1 - \alpha_{\text{spec}})\frac{1}{6} + \alpha_{\text{spec}} w_m^{\text{spec}}, \qquad
   s_i^{\text{spec}} = \sum_{m=1}^{6} w_m \tilde m_{i,m}^{\text{rank}}.
   \tag{10}
   $$

---

**定理 1（总体非对角协方差结构、理想可识别性与残余相关保序界）**。设目标标签 $Y\in\{0,1\}$ 先验 $\pi_T\in(0,1)$，6 专家软投票 $p_m\in[0,1]$ 的目标类条件分离度为 $\Delta_m = \mathbb{E}_T[p_m\mid Y=1] - \mathbb{E}_T[p_m\mid Y=0]$，条件残余协方差 $\rho_{m,m'} := \mathbb{E}_T[\operatorname{Cov}_T(p_m, p_{m'}\mid Y)]$。则：

1. **全协方差恒等式**：$\Sigma_{T,m,m'} = \pi_T(1-\pi_T)\Delta_m \Delta_{m'} + \rho_{m,m'}$ 对一切 $m,m'$ 精确成立（式 11）。
2. **总体理想情形（$\rho_{m,m'}=0,\ \forall m\neq m'$ 且 $\Delta \in [0, 1]^6$）**：
   - **(a) `offdiag_rowsum`**：记 $S=\sum_{j=1}^6\Delta_j$。当总质量满足未触发回退条件 $\sum_{j=1}^6 c_j > \varepsilon = 10^{-12}$ 时，任何坍缩专家（$\Delta_m=0$）均有 $c_m=0$（且在 $\alpha_{\text{spec}}=1$ 时最终权重 $w_m=0$）；对任意 $\Delta_a > \Delta_b \ge 0$，精确有
     $$
     c_a - c_b = \pi_T(1-\pi_T)\,(\Delta_a - \Delta_b)\sum_{j\notin\{a,b\}}\Delta_j,
     \tag{12}
     $$
     当其余 4 专家中存在正分离度（$\sum_{j\notin\{a,b\}}\Delta_j > 0$）时严格保序 $c_a > c_b$；且在固定 $\Delta$ 且未触发回退时，归一化权重 $w^{\text{spec}}$ 与未知 $\pi_T\in(0,1)$ 无关。（若至多一个专家 $\Delta_m > 0$，则全部非对角项为零并回退至均匀权重。）
   - **(b) 非对角秩-1 总体唯一识别**：若至少有 3 个专家满足 $\Delta_m > 0$，则 $v^\star = \sqrt{\pi_T(1-\pi_T)}\,\Delta \in [0, 0.5]^6$ 是总体目标 $\min_{v\in[0,0.5]^6}\sum_{m\neq m'}(\Sigma_{T,m,m'} - v_m v_{m'})^2$ 的**唯一全局极小点**（目标值为 0），其归一化向量精确等于 $\Delta/\sum_j\Delta_j$。*(需显式区分：本条刻画总体理想可识别性；在带噪声或非零残余相关的有限样本矩阵 $\widehat\Sigma_T$ 上，式 (9b) 属于确定性多起点有限循环坐标下降近似求解器，不宣称对任意非凸噪声矩阵保证全局最优。)*
   - **(c) `cross_scale`**：在理想非负情形且 $S_{\text{sum}}, S_{\text{mean}} > 0$ 时，块内满足 $c_m \propto \Delta_m$ 且两尺度总权重在归一化前各为 $\pi_T(1-\pi_T)S_{\text{sum}}S_{\text{mean}}$（50/50 均衡）；若任一整尺度坍缩则回退均匀权重，且有限样本含负交叉协方差截断时 50/50 比例可偏移。
3. **非零残余相关（$\rho_{m,m'}\neq 0$）下的精确条件**：记 $\bar\rho_m := \sum_{m'\neq m}\rho_{m,m'}$。对两个正行和 $c_a, c_b > 0$ 且 $\Delta_a > \Delta_b \ge 0$，$c_a > c_b$ 的充要条件为
   $$
   \bar\rho_b - \bar\rho_a < \pi_T(1-\pi_T)\,(\Delta_a - \Delta_b)\sum_{j\notin\{a,b\}}\Delta_j.
   \tag{13}
   $$
   *(注：分离度 $\Delta_m$ 保序刻画一阶软分离度排序，并不自动推出 ROC-AUC 排序最优；实际排序效果由消融直接实证检验。)*

---

### 3.4 目标端阶段二：固定源缩放 Soft-BBSE 先验校准（`SpecShift-Cal`）

**关键解耦设计（修复目标 RMS 耦合偏差）**：阶段二的先验估计分支**绝不使用目标域随机 RMS $r_{T,m}$**，而是严格采用源端交付的**固定常数尺度 $\max(s_m, \varepsilon)$** 构造点态目标摘要分数：
$$
u_{\text{ens6}, T}^{\text{src}}(G_i) = \frac{1}{6}\sum_{m=1}^{6}\frac{M_{T,i,m}}{\max(s_m, \varepsilon)}, \qquad
u_{\text{sum3}, T}^{\text{src}}(G_i) = \frac{1}{3}\sum_{m=1}^{3}\frac{M_{T,i,m}}{\max(s_m, \varepsilon)},
\tag{14a}
$$
并用源端 OOF-BCTS 参数 $(\hat\beta_u, \hat b_u)$ 得到逐图点态概率 $p_u(G_i) = \sigma(\hat\beta_u u_T^{\text{src}}(G_i) + \hat b_u)$ 及其目标均值
$$
\bar p_T^{(u)} = \frac{1}{n_T}\sum_{i=1}^{n_T} p_u(G_i).
\tag{14b}
$$
固定安全截断 $[\pi_{\min}, \pi_{\max}]=[0.05, 0.95]$ 与分离度下限 $\delta_{\min}=0.10$：
- **Soft-BBSE**（`prior_source` $\in \{\text{ens6}, \text{sum3}\}$）：
  $$
  \widehat\pi_T^{\text{raw}} = \begin{cases}
  \operatorname{clip}_{[\pi_{\min}, \pi_{\max}]}\!\left(\dfrac{\bar p_T^{(u)} - \widehat\mu_{S,0}^{(u)}}{\widehat\Delta_S^{(u)}}\right), & \widehat\Delta_S^{(u)} := \widehat\mu_{S,1}^{(u)} - \widehat\mu_{S,0}^{(u)} \ge \delta_{\min}, \\
  \pi_S, & \widehat\Delta_S^{(u)} < \delta_{\min}.
  \end{cases}
  \tag{15a}
  $$
- **免混淆矩软正率消融**（`prior_source` $= \text{rawprob\_sum}$）：
  $$
  \widehat\pi_T^{\text{raw}} = \operatorname{clip}_{[\pi_{\min}, \pi_{\max}]}\!\big(\bar p_T^{(\text{sum3})}\big).
  \tag{15b}
  $$
经保守收缩 $\lambda_{\text{prior}} \in [0, 1]$ 得最终先验估计：
$$
\widehat\pi_T^{(\lambda)} = (1 - \lambda_{\text{prior}})\pi_S + \lambda_{\text{prior}}\widehat\pi_T^{\text{raw}}.
\tag{16}
$$
**严格决策与阈值规则**：对阶段一冻结 `float64` 分数 $s^{\text{spec}} \in \mathbb{R}^{n_T}$，按 `cal_mode` $\in \{\text{identity}, \text{quantile}, \text{bayes\_logit}\}$ 输出最终 `float64` 分数 $s^{\text{final}}$，**二分类预测规则统一锁定为 $s_i^{\text{final}} \ge 0 \implies \hat y_i = 1$**：
- **`identity`**：$s_i^{\text{final}} = s_i^{\text{spec}}$（零阈值平移）；
- **`quantile`（预注册默认）**：将 $s^{\text{spec}}$ 升序排列为 $s_{(0)} \le \dots \le s_{(n_T-1)}$，在零基位置 $q_{\text{idx}} = (n_T - 1)(1 - \widehat\pi_T^{(\lambda)})$ 上做线性插值得到经验分位数 $Q$，置 $s_i^{\text{final}} = s_i^{\text{spec}} - Q$（全等分数时全部预测正类，报告中披露平局率与实得正类预测率）；
- **`bayes_logit`（仿射对数几率启发式校准）**：$s_i^{\text{final}} = \hat\beta_{\text{ens6}} s_i^{\text{spec}} + \hat b_{\text{ens6}} + \log\frac{\widehat\pi_T^{(\lambda)}(1-\pi_S)}{\pi_S(1-\widehat\pi_T^{(\lambda)})}$。*(注：因 $(\hat\beta_{\text{ens6}}, \hat b_{\text{ens6}})$ 标定于源端固定缩放的 `ens6` 而非加权目标缩放的 $s^{\text{spec}}$，此式一般为单调仿射启发式；仅当两分数重合且源后验在纯标签偏移下精确校准时退化为精确贝叶斯最优对数几率偏移。)*

---

**定理 2（固定源缩放下 Soft-BBSE 的精确联合偏移误差界与有限样本集中）**。给定已冻结交付的最终部署模型 $\theta_S$ 与 15 标量描述符 $\mathcal{C}_S$，令 $\mu_{S,y}^{(u)} := \mathbb{E}_S[p_u(G)\mid Y=y]$ 为**部署分数**在源总体上的类条件均值，目标类条件协变量漂移为 $\epsilon_y := \mathbb{E}_T[p_u(G)\mid Y=y] - \mu_{S,y}^{(u)}$（$y\in\{0,1\}$），混合漂移 $\delta_{\text{cov}} := \pi_T\epsilon_1 + (1-\pi_T)\epsilon_0$。记源端总误差项 $e_{S,y} := \widehat\mu_{S,y}^{(u)} - \mu_{S,y}^{(u)}$（包含 OOF 有限样本抽样误差与 OOF-to-refit 模型转移差）。

1. **Soft-BBSE 有效分支（式 15a 且 $\widehat\Delta_S^{(u)} \ge \delta_{\min}$）**：记 $d_{\text{clip}}(\pi_T) := \operatorname{dist}(\pi_T, [\pi_{\min}, \pi_{\max}])$（当 $\pi_T\in[\pi_{\min}, \pi_{\max}]$ 时为 $0$），恒成立确定性界：
   $$
   \big|\widehat\pi_T^{\text{raw}} - \pi_T\big|
   \le
   d_{\text{clip}}(\pi_T) +
   \frac{|\delta_{\text{cov}}| + |\bar p_T^{(u)} - \mathbb{E}_T[p_u]| + (1-\pi_T)|e_{S,0}| + \pi_T|e_{S,1}|}{\widehat\Delta_S^{(u)}}.
   \tag{17}
   $$
2. **精确 Hoeffding 集中**：由于式 (14a) 仅用源端冻结常量 $\max(s_m, \varepsilon)$，给定交付包后 $p_u(G_1),\dots,p_u(G_{n_T})\in[0,1]$ 对独立同分布目标抽样严格独立，故至少以概率 $1-\eta$ 成立 $|\bar p_T^{(u)} - \mathbb{E}_T[p_u]| \le \sqrt{\frac{\ln(2/\eta)}{2 n_T}}$。
3. **纯标签偏移一致性、回退分支与免混淆矩分支**：
   - 在纯标签偏移（$\epsilon_0=\epsilon_1=0$）、无源估差（$e_{S,0}=e_{S,1}=0$）、$\pi_T\in[\pi_{\min}, \pi_{\max}]$ 且 $\widehat\Delta_S^{(u)}\ge\delta_{\min}$ 时，$\mathbb{E}_T[p_u]$ 精确恢复 $\pi_T$（无目标 RMS 扭曲）；同理当 $\bar p_T^{(u)} = \pi_S \in [\pi_{\min}, \pi_{\max}]$ 时精确输出 $\pi_S$。
   - 若 $\widehat\Delta_S^{(u)} < \delta_{\min}$ 触发回退，误差精确为 $|\pi_S - \pi_T|$。
   - 对免混淆矩消融式 (15b)（`rawprob_sum`），其总体目标为 $\operatorname{clip}_{[\pi_{\min}, \pi_{\max}]}(\mathbb{E}_T[p_{\text{sum3}}])$，不执行分母反演，满足 $|\operatorname{clip}(\mathbb{E}_T[p_{\text{sum3}}]) - \pi_T| \le d_{\text{clip}}(\pi_T) + |\mathbb{E}_T[p_{\text{sum3}}] - \pi_T|$（当 $\pi_T$ 落在截断区间外时存在额外截断偏置 $d_{\text{clip}}(\pi_T)$）。
   *(注：式 (17) 不宣称在无约束任意条件漂移下可识别 $\pi_T$，亦不宣称理论绝对支配 MLLS；其理论价值在于显式揭示一阶矩误差对有界漂移 $|\delta_{\text{cov}}|\le 1$ 的线性依赖。)*

*证明*。因 $\operatorname{clip}_{[\pi_{\min}, \pi_{\max}]}$ 1-Lipschitz 且对任意 $z$ 满足 $|\operatorname{clip}(z)-\pi_T| \le |\operatorname{clip}(z)-\operatorname{clip}(\pi_T)| + |\operatorname{clip}(\pi_T)-\pi_T| \le |z-\pi_T| + d_{\text{clip}}(\pi_T)$，展开 $z - \pi_T = \frac{\bar p_T^{(u)} - (1-\pi_T)\widehat\mu_{S,0} - \pi_T\widehat\mu_{S,1}}{\widehat\Delta_S}$ 并加减精确恒等式 $\mathbb{E}_T[p_u] = (1-\pi_T)\mu_{S,0}^{(u)} + \pi_T\mu_{S,1}^{(u)} + \delta_{\text{cov}}$，取三角不等式即得式 (17)。由点态有界独立性直接应用 Hoeffding 不等式得第 (2) 条。$\square$

**命题 2（收缩先验的均方误差严格改善条件）**。给定固定 $\pi_S, \pi_T$，令 $\Delta\pi := \pi_T - \pi_S$，$x := \widehat\pi_T^{\text{raw}} - \pi_S = \Delta\pi + e$。对任意 $\lambda \in [0, 1]$，
$$
\mathbb{E}\!\left[(\widehat\pi_T^{(\lambda)} - \pi_T)^2\right] - (\pi_S - \pi_T)^2
= \lambda\!\left(\lambda\,\mathbb{E}[x^2] - 2\Delta\pi\,\mathbb{E}[x]\right).
\tag{18}
$$
当 $\Delta\pi\,\mathbb{E}[x] > 0$（从而 $\Delta\pi \neq 0$ 且 $\mathbb{E}[x^2] > 0$）时，对所有满足 $0 < \lambda < \frac{2\Delta\pi\,\mathbb{E}[x]}{\mathbb{E}[x^2]}$ 的 $\lambda\in(0, 1]$，均方误差严格小于源常数先验 $\pi_S$（含 $\lambda=1$ 当该上界 $> 1$ 时）。

**定理 3（阶段二 `float64` 严格保序性 / ROC-AUC 零损伤）**。对任一包含两类真实标签的目标任务，设所有阈值变体的 ROC-AUC 均直接在冻结 `float64` 分数上计算（避免经饱和 `sigmoid` 舍入破坏极大/极小分数序）。因 `identity`、`quantile`（$a=1, c=-Q$）与 `bayes_logit`（$a=\hat\beta_{\text{ens6}}>0$）均为严格单调递增仿射变换 $s_i^{\text{final}} = a s_i^{\text{spec}} + c$，故全部正负样本对的大小序与平局关系在精确算术下完全不变；实现上为避免浮点加减在极端数值上的舍入并列（如 $0$ 与 $10^{-17}$ 减 $1$ 合并），**独立评分器对同一阶段一排序键下的全部阈值变体均直接读取冻结 `float64` $s^{\text{spec}}$ 计算 ROC-AUC**（缺类任务返回 `None`），从而严格保证
$$
\operatorname{ROC\text{-}AUC}\!\left(y_T, s^{\text{final}}\right) \equiv \operatorname{ROC\text{-}AUC}\!\left(y_T, s^{\text{spec}}\right).
\tag{19}
$$

---

## 4. Full Hyperparameter Search, Controls & Release Protocol

### 4.1 全量超参搜索设计（精确序列化 147 组目标端闭式网格，零额外神经训练）

全部目标端超参仅作用于冻结的 $n_T\times 6$ `float64` 边际矩阵与 15 个源端 OOF 标量，零额外神经训练，全部 147 组配置均在盲适配阶段一次性生成并封入 `BLIND FREEZE`：

| 搜索轴 | 取值与规范哨兵 | 预注册默认（`V3 默认`） | 去重规则 |
|---|---|---|---|
| `cov_mode` | `{offdiag_rowsum, rank1_offdiag, cross_scale}`（`alpha_spec=0.0` 时规范哨兵 `"none"`） | `offdiag_rowsum` | 阶段一 `(cov_mode, alpha_spec)` 精确去重为 **`1 + 2×3 = 7` 个排序键** |
| `alpha_spec` | `{0.0, 0.5, 1.0}` | `1.0` | `0.0` 即均匀目标 RMS 权重 `1/6` |
| `prior_source` | `{ens6, sum3, rawprob_sum}`（`lambda_prior=0.0` 或 `identity` 时规范哨兵 `"none"`） | `ens6` | — |
| `lambda_prior` | `{0.0, 0.5, 0.75, 1.0}` | `1.0` | `0.0` 下对应 1 组 `identity` + 2 组对齐 $\pi_S$（`quantile`/`bayes_logit`） |
| `cal_mode` | `{identity, quantile, bayes_logit}` | `quantile` | `identity` 仅取 `(none, 0.0, identity)` 1 组；活跃先验 `3×3×2 = 18` 组；阶段二共 **`1 + 2 + 18 = 21` 个阈值键** |

- **总去重结构配置数**：**`7 × 21 = 147` 组唯一规范五元组 `(cov_mode, alpha_spec, prior_source, lambda_prior, cal_mode)`**（在 Phase 1 共 6 基准 × 12 方向 × 5 种子 = 360 个迁移单元上产出 **`52,920`** 份网格评测；即使因回退产生等价输出，所有别名键均保留记录）。
- **主结果与全量搜索最优严格分列**：
  - **`V3 默认`**（唯一预注册无选参主结果）：`(offdiag_rowsum, 1.0, ens6, 1.0, quantile)`；
  - **`V3 统一最优`**（Phase 1 开发集全量搜索事后统一最优）：按精确未舍入的“方向内 5 种子均值 $\to$ 基准内 12 方向均值 $\to$ 6 基准等权均值”选出 Accuracy 最大者（并列先比 6 基准平均 ROC-AUC，再比规范五元组字典序），记为 `V3_DevBest`，并在 12 方向表与总摘要中显式标注为开发集探索统一最优。

### 4.2 精简训练家族与 8 项明确定义的对照实验

**训练家族（共 4 族，Phase 1 共 6 基准 × 4 源域 × 5 种子 = 120 源-种子单元，去重神经拟合精确合计 `2,640` 次）**：
1. **`specshift_shared`（主架构，6 次/单元 = 720 次）**：单共享 3 层 GIN（`128F+284,684`）+ 6 头，5 折嵌套内验证 OOF + 1 全源重训，交付 15 标量；执行全部 147 组网格。
2. **`plain_last_sum`（标准单头 GIN，2 次/单元 = 240 次）**：3 层 GIN + 第 3 跳 `sum` 单头（`128F+116,994`），按同一 Adam 超参与分层 90/10 切分（每类留出 $\max(1, \lfloor 0.10\,n_c\rfloor)$ 例，统一 `val_correct`/`val_ce`/`epoch` 并列规则）选轮 + 1 全源重训 + `float64` `GraphBN` 重算，交付权重与词表（无 OOF 标量）。
3. **`plain_jk_mean_sum`（最强零增参双尺度单头，2 次/单元 = 240 次）**：3 层 `jk_fixed=True` GIN + `MeanSumHead`（`128F+116,994`，同 `v2.1`），采用与 `plain_last_sum` 完全相同的优化器、分层 90/10 切分与并列规则。
4. **`dualenc_scalehop`（双编码器分离干诊断，12 次/单元 = 1,440 次）**：完全独立的 `hop3_sum` 与 `hop3_mean` 双编码器（总参 `256F+368,140`），各自以 3 头损失 $\operatorname{CE}(\bar z_3, y) + \frac{1}{3}\sum_{l=1}^3\operatorname{CE}(z^{(l)}, y)$ 在**完全配对的同一 5 组外/内折**上训练、各自取中位轮数重训，合并对齐为 6 列 OOF 边际计算 **11 标量描述符**（仅含 $\pi_S$、6 个 $s_m$ 与 `ens6` 4 标量）；目标端仅运行 `V3 默认` 配方与 `ctrl_frozen_raw_6unif` 对照。

**8 项目标端消融与竞争方法对照（均有精确无歧义公式，零额外神经训练）**：
1. **`ctrl_frozen_raw_6unif`（真正零适配冻结锚点）**：`specshift_shared` 原始未归一化 6 头均值 $\frac{1}{6}\sum_{m=1}^6 M_{T,i,m}$（绝对不用任何目标统计量）。
2. **`ctrl_frozen_6unif`（目标 RMS 均衡锚点）**：网格键 `(none, 0.0, none, 0.0, identity)`。
3. **`ctrl_spec_only`（纯频谱共识）**：网格键 `(offdiag_rowsum, 1.0, none, 0.0, identity)`。
4. **`ctrl_bbse_only`（纯 Soft-BBSE）**：网格键 `(none, 0.0, ens6, 1.0, quantile)`。
5. **`ctrl_prior_src_match`（对齐源先验对照）**：网格键 `(offdiag_rowsum, 1.0, none, 0.0, quantile)`。
6. **`ctrl_mlls_em`（Saerens MLLS EM 对照）**：固定使用完全相同的阶段一分数 $s^{\text{spec}}$、`quantile` 变换与式 (14a) 固定源缩放 `ens6` 概率 $p_i = \sigma(\hat\beta_{\text{ens6}} u_{\text{ens6}, T}^{\text{src}}(G_i) + \hat b_{\text{ens6}})$（截断至 $[10^{-6}, 1-10^{-6}]$），仅将式 (15a) 替换为精确 Saerens EM：从 $q^{(0)}=\pi_S$ 起迭代 $q^{(t+1)} = \operatorname{clip}_{[0.05, 0.95]}\!\big(\frac{1}{n_T}\sum_{i=1}^{n_T}\sigma(\operatorname{logit}(p_i) + \operatorname{logit}(q^{(t)}) - \operatorname{logit}(\pi_S))\big)$ 至 $|q^{(t+1)}-q^{(t)}|<10^{-7}$ 或 200 轮。
7. **`ctrl_im_simplex`（6 头信息最大化对照）**：在 `specshift_shared` 目标 RMS 均衡边际 $\tilde M_T \in \mathbb{R}^{n_T \times 6}$ 上，从均匀 $w^{(0)}=\mathbf{1}_6/6$ 出发执行 200 步确定性指数梯度上升（步长 `0.5`，每步归一化至单纯形 $\Delta_5$）最大化 $H(\bar p(w)) - \frac{1}{n_T}\sum_i H(p_i(w))$（$p_i(w)=\sigma(\sum_m w_m \tilde m_{i,m})$），输出 $s_i = \sum_m w_m \tilde m_{i,m}$（单独记录迭代开销）。
8. **`ctrl_ttbn_plain`（经典测试时批归一化对照）**：加载冻结 `plain_last_sum` 检查点，在整份无标签目标域分片上单次确定性前向按精确 `float64` 总体矩重算全部编码器 `BN1d` 与 `GraphBN` 的 `(running_mean, running_var)` 后再执行单次推理（零权重更新，任务间严格重置，单独计时）。

### 4.3 唯一可执行 Phase 1 → Phase 2 放行门控、确认池协议与 USBD 对比规范

**唯一机器可执行放行规则（须在全部 6 基准联合 `BLIND FREEZE` 与 `rescored=True`、零缺失指标后自动判定，禁止提前出表或在同锁下切换至 `dualenc_scalehop`）**：
令 `acc(m, b)` 与 `auc(m, b)` 为基准 $b$ 的 12 方向 5 种子精确均值，`V3 默认` 通过门控（`RELEASE_TO_PHASE2`）**当且仅当以下 4 条布尔谓词全为 `True`**（否则 `HOLD_DEV_STOP`，确认池保持封锁）：
1. `g_beat_plain`：`V3 默认` 在 $\ge 5/6$ 基准上严格胜过 `plain_last_sum`（Acc），且 6 基准均值 $\Delta\text{Acc} \ge +0.015$、$\Delta\text{AUC} \ge +0.010$；
2. `g_beat_frozen`：`V3 默认` 对 `ctrl_frozen_raw_6unif` 与 `ctrl_frozen_6unif` **各自**均满足：在 $\ge 5/6$ 基准上严格胜出、6 基准均值 $\Delta\text{Acc} \ge +0.008$、且任一基准最小差值 $\ge -0.005$；
3. `g_beat_competitors`：`V3 默认` 6 基准平均 Acc 严格高于 `ctrl_mlls_em` **且**严格高于 `ctrl_im_simplex`；
4. `g_prior_recovery`：在存在强标签偏移的 4 基准（`NCI1` N/E + `PROTEINS` N/E）上，Soft-BBSE（`ens6` 式 15a）的平均先验 MAE $|\widehat\pi_T^{\text{raw}} - \pi_T|$（先方向内 5 种子均值、再 12 方向均值、再 4 基准均值）比源常数先验 $|\pi_S - \pi_T|$ 至少降低 `0.030`。

*(说明：`dualenc_scalehop` 差值、`plain_jk_mean_sum` 对比、H1–H4 科学假设拆解、残余相关诊断、回退计数、饱和度敏感性均作为后审诊断在 `ANALYSIS.md` 中完整报告，不与放行布尔规则混淆，亦不将点阈值称为统计显著性。)*

**Phase 2 独立确认池（与仓库 [README.md](../../../README.md) 划分完全一致，共 5 组基准，门控通过前 100% 封锁）**：
- `FRANKENSTEIN`（`node` & `edge`，`node_attributes` 连续属性，固定数据无关极性规则：在解封 Phase 2 前按官方 TUDataset `FRANKENSTEIN` 文档中两类原始整数编码的数值升序映射为 `(min_code -> 0, max_code -> 1)`，主指标 Accuracy %）
- `ogbg-molhiv`（`node` & `edge`，`node_attributes` 多列整数原子编码，类别 `(0, 1)`，主指标 **ROC-AUC %**——仅检验阶段一排序增益并验证定理 3 零损伤）
- `DD`（**仅 `node`**，`node_labels`，类别 `(1, 2)`，主指标 Accuracy %；`DD edge` 仓库未提供划分索引，显式标为 `unavailable`）
- 确认池**零超参搜索**：仅用 5 种子 `[0..4]` 盲跑 `specshift_shared`（只输出锁定 `V3 默认`、锁定 `V3_DevBest` 与 `ctrl_frozen_raw_6unif` / `ctrl_frozen_6unif` / `ctrl_spec_only` / `ctrl_mlls_em` / `ctrl_im_simplex`）、`plain_last_sum`、`plain_jk_mean_sum`（共 `10` 次拟合/单元 × 20 单元/基准 × 5 基准 = `1,000` 次拟合）；以 `V3 默认` 在 TU 3 基准（`FRANKENSTEIN` N/E + `DD` N）均分胜过 `plain_last_sum` 与 `ctrl_frozen_raw_6unif`、且在 `ogbg-molhiv` N/E 均分 ROC-AUC 胜过 `plain_last_sum` 且不低于 `ctrl_frozen_raw_6unif` 为确认池成功判据。

**默认外部基线 USBD（KDD '26）公平对照规范**：
- 按固化十二方向表呈现结果，表尾 `相对 USBD` 与 `胜出方向` 明确归属 **`V3 默认`**（并单独列出 `V3 统一最优` 的点差与胜出数）；
- 在同划分修复版 USBD（独立基线复现轨，锁定修复补丁、相同 100% 目标评测掩码、同 3 层 GIN `hidden_dim=128` 骨干、同 5 种子与 `rescored=True`）完成前，12 方向表中 USBD 对应未复现单元严格标 `—`，并在附行仅对已公开的 `Mutagenicity`/`NCI1` `0→{1,2,3}` 口径（`x/3`）透明展示 USBD 原文背景参考值，绝不跨 `PROTEINS` 外推或混算权限。
