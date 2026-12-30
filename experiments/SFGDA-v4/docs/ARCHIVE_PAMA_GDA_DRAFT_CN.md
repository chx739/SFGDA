# 先验锚定矩对齐与双引擎无源图域适应

*Prior-Anchored Moment Alignment and Self-Training for Source-Free Graph Domain Adaptation (**PAMA-GDA** / `SFGDA-v4`)*

**研究设计稿（R1 初稿 · 面向 KDD Research Track） · 图级闭集分类 · 零源图/零合成图交付 · 严格 `K=0` 批量无标签适应**

*(注：本设计稿承接 `SFGDA-v3` 的实证结论与机理解剖，正式构建打破“完全冻结编码器天花板”的双引擎无源图域适应框架；为免歧义，全部数据范围、权限隔离、基线对比与盲封存复算规范严格遵循 [实验 SOP](../../../docs/experiment_sop.md) 与 [基线登记](../../../docs/baseline.md)，Phase 2 确认池继续保持 100% 封锁。)*

---

## 1. Research Question

**当图级域适应同时遭遇 3–4 倍图规模/密度剧烈偏移与 40–59 个百分点的结构耦合类先验偏移，且源图与源标签在部署后完全不可访问（严格 `K=0`、零源图、零合成源图）时，为什么（1）完全冻结编码器的输出层后处理（`SFGDA-v1`–`v3`）在极端大$\to$小偏移（`0→3`）上陷入排序坍塌（`NCI1 0→3` ROC-AUC 锁死在 `~55%`），而（2）常规目标端表征适配方法（TT-BN、无条件矩对齐 CORAL、均匀边际信息最大化 SHOT/IM）又在强标签偏移下发生严重负迁移？能否仅凭冻结源模型参数与源端聚合类条件一二阶矩统计量（零样本级数据），在目标端构建“先验加权特征矩对齐（Engine 1）+ 先验锚定信息最大化与原型自训练（Engine 2）”双引擎无源适配框架，在保护近距离高源基线（`0→1`）零退化的同时，实质性修复极端规模偏移（`0→3`）的特征排序空间并跨数据集稳定超越强冻结底座与 USBD（KDD '26）？**

回顾 `SFGDA-v1`–`v3` 在开发集（`Mutagenicity`、`NCI1`、`PROTEINS` × `Node`/`Edge`）上的系统实证与最新检查点隐层诊断，我们精准定位了图规模偏移下此前被文献忽视的**三重耦合失效机理**：

1. **相反符号的读出二阶矩畸变与冻结编码器天花板**：
   - 当大源图（如 `NCI1` 域 `0` 均值 48.0 节点）迁移到小目标图（域 `3` 均值 17.1 节点，缩小约 $2.8\times$；`Mutagenicity` 52.7 $\to$ 14.4，缩小 $3.7\times$）时，`sum` 读出因节点求和幅度骤缩导致 `GraphBN` 后激活均值大幅负偏、**ReLU 死神经元率由 `54%` 飙升至 `66%–73%`**，倒数第二层类间中心距 $\|\mu_{T,1}-\mu_{T,0}\|_2$ 坍塌 $5\times$（`0.94 → 0.16–0.20`）；
   - 与此同时，常被视为“尺度不变”的 `mean` 读出虽均值相对稳定，却因中心极限定理方差反比于图规模（$\operatorname{Var}(\frac{1}{N}\sum_{v=1}^N h_v) \propto 1/N$）而在小目标图上遭遇 **标准差暴涨 `1.6×–2.4×`**（`NCI1 0→3`: `0.99 → 1.60–1.96`；`Mutagenicity 0→3`: `0.98 → 1.89–2.38`）。
   - 结果是：**凡 100% 冻结源编码器并仅在输出 logit 层做重加权或阈值校准的方法，物理上无法修复已被扭曲的隐藏特征流形**——即使使用无跨尺度梯度冲突的独立双主干 `dualenc_scalehop` 与最优后处理（`SFGDA-v3` 读盘探针），`NCI1 0→3` ROC-AUC 仍被锁死在 `55.6%–55.9%`，`0→3` 准确率在 4/4 重叠基准上全部落后于 USBD。
2. **结构耦合类先验偏移对常规目标端适配的双重反噬**：
   - 图规模 $N$ 与标签 $Y$ 强耦合（开发集四域 $P(Y=1)$：`NCI1` `[0.73, 0.51, 0.43, 0.34]`、`PROTEINS` `[0.17, 0.26, 0.42, 0.76]`、`Mutagenicity` `[0.52, 0.33, 0.40, 0.53]`）。
   - **常规特征对齐（TT-BN / 无条件 CORAL）的反向偏差**：强行把目标特征均值/协方差对齐至无条件源矩 $(\mu_S, \Sigma_S)$，等价于错误假定 $\pi_T = \pi_S$，会在判别主轴 $\Delta\mu_S = \mu_{S,1}-\mu_{S,0}$ 上注入精确等于 $(\pi_S - \pi_T)\Delta\mu_S$ 的系统性平移偏差——方向与真实贝叶斯先验偏移**完全相反**（解释了 `v3` 中 `ctrl_ttbn_plain` 在 6/6 基准全面暴跌 `-3.89` 点的根因）。
   - **常规无源微调（SHOT / 均匀 IM）的 50/50 挤压**：最大化边缘熵 $-H(\bar p_T) = D_{\text{KL}}(\bar p_T \,\|\, [0.5, 0.5]) - \log 2$ 强行将目标预测拉向均衡 50/50，在 $\pi_T \in \{0.17, 0.34, 0.76\}$ 的强偏域上直接破坏贝叶斯最优决策边界（解释了 `v3` 中 `ctrl_im_simplex` 掉分至 `63.95%`）。
3. **无求逆先验锚定的抗协变量漂移优势**：
   - 在联合偏移下，混淆矩阵求逆型 Soft-BBSE（$\hat\pi = (\bar p_T - \hat\mu_0)/\hat\Delta_S$）因除以小分母 $\hat\Delta_S$ 放大协变量漂移误差（`v3` 在 `PROTEINS` 触发 `75/120` 次回退）；而固定源缩放的无求逆软正率估计 `rawprob_sum` 在 6/6 基准上将先验 MAE 压降 `-0.1082`（`NCI1` 由 `0.21` 骤降至 `0.08`），为先验感知目标端表示适配提供了低方差、永不发散的外部锚点。

本文围绕以下四个**可证伪核心科学假设**展开：

- **H1（极端偏移特征排序修复）**：相比同检查点 100% 冻结基线与 `v3` 后处理天花板，`PAMA-GDA` 通过解冻编码器并执行“先验加权矩对齐 + 先验锚定自训练”（同时冻结线性分类头），能否在极端大$\to$小偏移 `0→3`（尤其是 `NCI1` 与 `Mutagenicity`）上显著拉升特征 ROC-AUC 与准确率？
- **H2（先验加权对齐 vs 无条件对齐的因果净收益）**：在完全相同的源检查点、优化器与步数下，将 Engine 1 的对齐目标从无条件源矩 $(\mu_S, \Sigma_S)$ 替换为先验加权源混合矩 $(\mu_{\text{ref}}(\hat\pi_T), \Sigma_{\text{ref}}(\hat\pi_T))$（含闭式 `PW-BN` 与梯度 `PWMA`），能否严格消除无条件 TT-BN / CORAL 在强标签偏移基准上的负迁移并提升 12 方向总分？
- **H3（先验锚定自训练 vs 均匀 SHOT/IM 的因果净收益）**：在完全相同的源检查点与优化预算下，将 Engine 2 的边际散度从均匀 $-H(\bar p_T)$ 替换为先验锚定散度 $D_{\text{KL}}(\bar p_T \,\|\, [1-\hat\pi_T, \hat\pi_T])$，能否在强标签偏移下阻止类塌缩并严格优于经典 SHOT/IM？
- **H4（双引擎协同与非退化泛化）**：Engine 1 与 Engine 2 联合（搭配参数锚定正则与偏移自适应校准）能否同时优于单一引擎消融、在不损害近距离强源方向（`0→1`）的前提下全面超越同参数量基线与 USBD（KDD '26），并在通过开发集放行门控后零选参泛化至 100% 封存的独立 Phase 2 确认池（`FRANKENSTEIN`、`ogbg-molhiv`、`DD`）？

**协议归类与信息边界**：本方法归类为 **源端可控、带聚合类条件特征矩统计量的图级闭集无源域适应（Source-Controlled SF-GDA with Aggregate Class-Conditional Moments）**。源端交付冻结模型参数 $\theta_S$、源端输入规范 `input_spec` 与**纯聚合统计描述符**（15 个 OOF 校准标量 + 源类条件特征一/二阶聚合矩），**绝对不交付任何源图、源样本嵌入、源标签或合成源图**（隐私边界严格严于 USBD 交付 $K=20$ 张带标签合成谱图基）；目标端严格 `K=0` 批量无标签适应（任务间状态完全独立清零）。

---

## 2. Motivation & Related Work Positioning

### 2.1 现有 SF-GDA / SFDA 范式在图规模-标签联合偏移下的盲区

| 范式类别 | 代表方法 | 核心机制 | 在图规模 + 标签联合偏移下的本质缺陷 |
|---|---|---|---|
| 冻结后处理 / 谱共识校准 | `SFGDA-v1`–`v3` (`SpecShift-GDA`) | 冻结源骨干，仅重加权多头或平移决策阈值 | 物理上无法修复编码器与读出层中的 Dead-ReLU 与方差爆炸，`0→3` ROC-AUC 锁死在低位 |
| 测试时归一化 / 无条件特征对齐 | Tent / TT-BN / Deep CORAL / BNM | 用目标全批统计重估 BN 或匹配无条件源均值/协方差 | 隐含 $\pi_T=\pi_S$；在判别轴注入反向偏差 $(\pi_S-\pi_T)\Delta\mu_S$，强标签偏移下严重负迁移 |
| 源自由信息最大化与自训练 | SHOT (ICML'20)、NRC、AaD、SOGA (WSDM'24) | 冻结分类头 + 最小化条件熵 + 最大化均匀边缘熵 $-H(\bar p)$ | 隐含 $\pi_T \approx 0.5$；在 `0.17` / `0.34` / `0.76` 强偏目标域把决策边界强行挤向 50/50 |
| 图结构微调 / 重构 SF-GDA | GALA (TPAMI'24)、RNA (IJCAI'24)、GraphCTA (WWW'24) | 依赖目标端伪标签一致性或结构扩散重构微调 GNN | 未解耦 `sum`/`mean` 相反符号的尺寸二阶矩畸变，且在 `55%` AUC 起点直接自训练易触发伪标签确认偏差 |
| 合成图基蒸馏 SF-GDA | USBD (KDD '26) | 源端双层蒸馏 $K=20$ 张带标签合成图，目标端重训代理 GNN | 交付带标签合成源图（非纯参数+统计量边界），且未显式建模结构耦合类先验偏移 |

### 2.2 为什么必须采用“双引擎”而非单引擎？

从表示几何视角看，仅靠单一机制存在互补性盲区：
- **仅靠 Engine 1（先验加权矩对齐）的盲区**：一二阶混合矩 $(\mu_{\text{ref}}(\hat\pi_T), \Sigma_{\text{ref}}(\hat\pi_T))$ 在正交变换与类置换下并非绝对唯一——若目标特征在对齐混合矩的同时发生极性翻转或类簇混叠，仅凭全局二阶矩无法强迫单个样本形成高置信度的分离类簇；必须依赖**冻结源分类头 + 参数锚定 + Engine 2 条件熵锐化**来锁定类极性与局部聚类结构。
- **仅靠 Engine 2（先验锚定信息最大化/自训练）的盲区**：当 `0→3` 初始特征空间已因 Dead-ReLU 或 $1/\sqrt{N}$ 方差爆炸而严重坍塌（初始 AUC 仅 `~55%`）时，直接对充满噪声的初始预测最小化条件熵只会强化错误置信度（confirmation bias）；必须先由 **Engine 1（闭式 `PW-BN` 零梯度急救 + 梯度 `PWMA` 跨通道协方差对齐）**将目标特征流形拉回源分类头工作的先验加权流形区域，再由 Engine 2 锐化判别边界！

---

## 3. Method (`PAMA-GDA` / `SFGDA-v4`)

### 3.1 统一预处理、解耦多尺度骨干与严格参数公平设计

**统一输入接口（严格遵循 SOP §3.5，零数据集/规模分流）**：沿用 `SFGDA-v3` 已核验的统一节点特征编码器：所有图规范为无向简单图（去自环、去重边、对称存储）；按登记模态字段自动拼接（全部词表与均值/标准差仅在当前训练子集内拟合）：(1) 离散整数节点列 one-hot + 末尾唯一 OOV 槽；(2) 连续实值节点属性逐维 z-score（标准差下限 $10^{-6}$）；(3) 固定两维局部度特征 $[\log(1+d_v),\, d_v/(1+d_v)]$。

**主骨干（`dualenc_scalehop`，解耦跨尺度多跳 3 层 GIN）**：鉴于 `SFGDA-v3` 实证表明单共享主干上强绑 `sum` 与 `mean` 会引发 `-2.0` 至 `-2.2` Acc 的跨尺度梯度冲突，主模型采用**两个完全独立训练的 3 层带偏置 GIN 分支**（层宽 $d=128$，`dropout=0.0`，每层两层线性 + ReLU + `PopulationBN(128, eps=1e-5)`）：
- **尺度依赖分支 $\mathcal{B}_{\text{sum}}$（`hop3_sum`）**：输出 $l=1,2,3$ 跳 `sum` 池化 $g_{l,\text{sum}}(G)=\sum_{v\in V} H_{\text{sum},v}^{(l)}$ 接 3 个独立 `StdHead`（记头索引 $m\in\{1,2,3\}$）；
- **尺度归一分支 $\mathcal{B}_{\text{mean}}$（`hop3_mean`）**：输出 $l=1,2,3$ 跳 `mean` 池化 $g_{l,\text{mean}}(G)=\frac{1}{|V|}\sum_{v\in V} H_{\text{mean},v}^{(l)}$ 接 3 个独立 `StdHead`（记头索引 $m\in\{4,5,6\}$）。

每个 `StdHead` 的精确前向路径划分为四个可观测中间表示：
$$
h^{(m)}(G) = W_m^{(1)} g_m(G) + b_m^{(1)}, \quad
x^{(m)}(G) = \operatorname{GraphBN}_m\!\big(h^{(m)}(G)\big),
$$
$$
u^{(m)}(G) = \operatorname{L2Norm}_\varepsilon\!\Big(W_m^{(2)}\operatorname{ReLU}\big(x^{(m)}(G)\big) + b_m^{(2)}\Big) \in \mathbb{S}^{d-1}, \quad
z^{(m)}(G) = W_m^{\text{cls}} u^{(m)}(G) + b_m^{\text{cls}} \in \mathbb{R}^2,
\tag{1}
$$
其中 $\varepsilon = 10^{-12}$，单头 `float64` 边际为 $M_m(G) = z_1^{(m)}(G) - z_0^{(m)}(G)$，集成 logits 为 $\bar z(G) = \frac{1}{6}\sum_{m=1}^6 z^{(m)}(G)$。

**精确参数量披露与强公平对照锁定**：
- `dualenc_scalehop` 主骨干参数量为 **`256F + 368,140`**（每分支 `128F + 184,070` = 编码器 `128F+83,456` + 3 个 `StdHead` `100,614`）。
- 为彻底排除“增益来自双倍参数或双模型集成”的质疑，实验固定纳入两项强结构对照：(a) **`ctrl_dual_sum_ens`**（同为 **`256F + 368,140`** 参数，两个独立不同随机种子初始化的 `hop3_sum` 分支，精确隔离“跨尺度互补 vs 纯双模型集成”）；(b) **`specshift_shared` + `PAMA-GDA`**（单编码器 `128F + 284,684` 参数，验证双引擎框架在单主干上同样成立）与零增参单头基线 `plain_jk_mean_sum` / `plain_last_sum`（`128F + 116,994`）。

---

### 3.2 源端嵌套 OOF 校准与聚合类条件矩交付包（零源图）

源端训练严格沿用 `SFGDA-v3` 已过审的确定性无泄露协议（Adam `lr=1e-3, wd=1e-12`，批大小 32 跳过单样本末批，分层 5 折外折 + 内层 90/10 选轮，统一按 `val_correct`/`val_ce`/`epoch` 选轮，两分支共享完全配对的 5 组外/内折，分别取中位轮数 $E_{\text{sum}}^\star, E_{\text{mean}}^\star$ 在全源域 $\mathcal{D}_S$ 上重训并按精确 `float64` 总体矩重算全部 `GraphBN`）。

在最终全源重训并冻结的模型 $\theta_S$ 上，源端严格使用 $\mathcal{D}_S$ 一次性提取以下**封闭白名单聚合描述符 $\mathcal{M}_S$**（随后彻底销毁源图与源标签）：

1. **15 个嵌套 OOF 校准标量（来自严格折外预测 $M_{\text{oof}} \in \mathbb{R}^{n_S \times 6}$）**：
   - 源先验 $\pi_S = \frac{1}{n_S}\sum_{i=1}^{n_S} y_{S,i}$、6 头 OOF-RMS 尺度 $s_1,\dots,s_6$；
   - `ens6` 与 `sum3` 各自严格凸正则 BCTS 标定参数 $(\hat\beta_u, \hat b_u, \widehat\mu_{S,0}^{(u)}, \widehat\mu_{S,1}^{(u)})$（同 `v3` 式 6，补齐 `dualenc_scalehop` 的 `sum3_4scalars` 共 15 标量）。
2. **源端聚合类条件特征矩（在全源部署模型 $\theta_S$ 上按类别 $c \in \{0, 1\}$ 聚合，样本数 $n_{S,c} = \sum_i \mathbb{I}[y_{S,i}=c] \ge 2$）**：
   - **标准化 `GraphBN` 坐标类条件矩**（对每个头 $m=1,\dots,6$）：令 $z_{S,i}^{(m)} = (h_i^{(m)} - \mu_{\text{bn},S}^{(m)}) / \sqrt{\sigma_{\text{bn},S}^{2,(m)} + \varepsilon_{\text{bn}}}$，存储
     $$
     \tilde\mu_{S,c}^{(m)} = \frac{1}{n_{S,c}}\sum_{i: y_{S,i}=c} z_{S,i}^{(m)} \in \mathbb{R}^d, \qquad
     \tilde\sigma_{S,c}^{2,(m)} = \frac{1}{n_{S,c}}\sum_{i: y_{S,i}=c}\big(z_{S,i}^{(m)} - \tilde\mu_{S,c}^{(m)}\big)^{\odot 2} \in \mathbb{R}_{\ge 0}^d.
     \tag{2}
     $$
   - **Post-`GraphBN` 预激活类条件对角矩**（对每个头 $m$）：$(\mu_{S,c}^{x,(m)}, \sigma_{S,c}^{2,x,(m)}) \in \mathbb{R}^d \times \mathbb{R}_{\ge 0}^d$（由仿射参数 $\gamma_m, \beta_m$ 与式 (2) 严格满足线性一致校验）。
   - **倒数第二层单位球面类条件一二阶矩**（对每个头 $m$，针对 $u_i^{(m)} \in \mathbb{S}^{d-1}$）：
     $$
     \mu_{S,c}^{u,(m)} = \frac{1}{n_{S,c}}\sum_{i: y_{S,i}=c} u_i^{(m)} \in \mathbb{R}^d, \qquad
     \Sigma_{S,c}^{u,(m)} = \frac{1}{n_{S,c}}\sum_{i: y_{S,i}=c}\big(u_i^{(m)} - \mu_{S,c}^{u,(m)}\big)\big(u_i^{(m)} - \mu_{S,c}^{u,(m)}\big)^\top \in \mathbb{S}_+^d.
     \tag{3}
     $$
   - *(可选消融字段)* **节点级 `PopulationBN` 类条件矩**（按图类标签归属节点统计，用于检验“图级 vs 图+节点级 `PW-BN`”消融；仅在含该消融的实验包中启用并登记)。

**加载端数学一致性校验（交付完整性护栏）**：目标端加载交付包时除校验 `sha256_manifest` 外，强制验证所有聚合矩满足：(i) 无 NaN/Inf 且方差非负；(ii) $\|(1-\pi_S)\tilde\mu_{S,0}^{(m)} + \pi_S\tilde\mu_{S,1}^{(m)}\|_\infty \le 10^{-5}$；(iii) $\Sigma_{S,c}^{u,(m)}$ 对称半正定且精确满足单位球面迹恒等式 $|\operatorname{tr}(\Sigma_{S,c}^{u,(m)}) + \|\mu_{S,c}^{u,(m)}\|_2^2 - 1| \le 10^{-5}$。绝不交付任何逐图特征、邻接矩阵或样本计数以外的样本级信息。

---

### 3.3 阶段零：冻结无求逆先验锚点与经验贝叶斯偏移阻尼（`Prior-Anchor`）

给定冻结交付模型 $\theta_S$ 与目标无标签批量 $\mathcal{D}_T = \{G_1,\dots,G_{n_T}\}$，首先在 **完全冻结权重 $\theta_S$** 上做一次无梯度前向，获得原始边际 $M_T^{(0)} \in \mathbb{R}^{n_T \times 6}$。使用源端固定 OOF 缩放 $s_1,s_2,s_3$ 与 `sum3` BCTS 参数 $(\hat\beta_{\text{sum3}}, \hat b_{\text{sum3}})$ 计算点态独立同分布软概率：
$$
p_{\text{sum3}}^{(0)}(G_i) = \sigma\!\left(\hat\beta_{\text{sum3}}\,\frac{1}{3}\sum_{m=1}^{3}\frac{M_{T,i,m}^{(0)}}{\max(s_m, \varepsilon)} + \hat b_{\text{sum3}}\right), \qquad
\bar p_T^{(0)} = \frac{1}{n_T}\sum_{i=1}^{n_T} p_{\text{sum3}}^{(0)}(G_i),
\tag{4}
$$
$$
\hat\pi_T^{\text{raw}} = \operatorname{clip}_{[\pi_{\min}, \pi_{\max}]}\!\big(\bar p_T^{(0)}\big), \qquad [\pi_{\min}, \pi_{\max}] = [0.05, 0.95].
\tag{5}
$$

**偏移幅度自适应经验贝叶斯阻尼（`EB-Shrink`，保护轻度偏移域零回撤）**：令目标样本方差 $\widehat v_T = \frac{1}{n_T^2}\sum_{i=1}^{n_T}(p_{\text{sum3}}^{(0)}(G_i) - \bar p_T^{(0)})^2$（即 $\bar p_T^{(0)}$ 的抽样方差无偏量级估计），定义零调参自适应收缩权重：
$$
\hat\lambda_{\text{EB}} = \frac{\max\!\big((\hat\pi_T^{\text{raw}} - \pi_S)^2 - \kappa_{\text{eb}}\,\widehat v_T,\; 0\big)}{(\hat\pi_T^{\text{raw}} - \pi_S)^2 + \varepsilon}, \qquad
\hat\pi_T = (1 - \hat\lambda_{\text{EB}})\pi_S + \hat\lambda_{\text{EB}}\hat\pi_T^{\text{raw}},
\tag{6}
$$
其中默认 $\kappa_{\text{eb}} = 4.0$（对应约 $2\sigma$ 抽样噪声门槛；同时在超参网格中与固定 $\lambda \in \{0.5, 0.75, 1.0\}$ 做配对比较）。**关键设计约束**：$\hat\pi_T$ 一旦在阶段零由冻结源模型锚定后，在后续整个目标端梯度适配过程中**保持严格常量（不随自训练迭代更新）**，从结构上彻底阻断“错误伪标签$\to$先验漂移$\to$全类塌缩”的正反馈环。

---

### 3.4 引擎一：先验加权特征矩对齐（闭式 `PW-BN` + 梯度 `PWMA`）

给定冻结先验锚点 $\hat\pi_T \in [\pi_{\min}, \pi_{\max}]$，对任意由源类条件矩 $\{(\mu_{S,c}, \sigma_{S,c}^2)\}$ 或 $\{(\mu_{S,c}, \Sigma_{S,c})\}$ 描述的特征层，定义其**目标先验诱导源混合矩**（由全期望与全方差公式精确导出）：
$$
\mu_{\text{ref}}(\hat\pi_T) := (1-\hat\pi_T)\mu_{S,0} + \hat\pi_T\mu_{S,1},
\tag{7a}
$$
$$
\sigma_{\text{ref}}^2(\hat\pi_T) := (1-\hat\pi_T)\sigma_{S,0}^2 + \hat\pi_T\sigma_{S,1}^2 + \hat\pi_T(1-\hat\pi_T)(\mu_{S,1}-\mu_{S,0})^{\odot 2},
\tag{7b}
$$
$$
\Sigma_{\text{ref}}(\hat\pi_T) := (1-\hat\pi_T)\Sigma_{S,0} + \hat\pi_T\Sigma_{S,1} + \hat\pi_T(1-\hat\pi_T)(\mu_{S,1}-\mu_{S,0})(\mu_{S,1}-\mu_{S,0})^\top.
\tag{7c}
$$

#### 3.4.1 子模块 1A：闭式先验加权批归一化（`PW-BN` 热启动 / 零梯度急救）

针对每个 `GraphBN` 层 $m=1,\dots,6$，在目标全批输入 $h_T^{(m)} \in \mathbb{R}^{n_T \times d}$ 上计算目标总体均值与方差 $(\mu_T^{(m)}, \sigma_T^{2,(m)})$，按式 (7a–7b) 计算源标准化坐标下的混合矩 $(\tilde\mu_{\text{ref}}^{(m)}(\hat\pi_T), \tilde\sigma_{\text{ref}}^{2,(m)}(\hat\pi_T))$（方差下限钳制于 $10^{-6}$），执行闭式重标定：
$$
\hat z_{T,i}^{(m)} = \sqrt{\frac{\tilde\sigma_{\text{ref}}^{2,(m)}(\hat\pi_T) + \varepsilon_{\text{bn}}}{\sigma_T^{2,(m)} + \varepsilon_{\text{bn}}}} \odot \big(h_{T,i}^{(m)} - \mu_T^{(m)}\big) + \tilde\mu_{\text{ref}}^{(m)}(\hat\pi_T).
\tag{8}
$$
**等价无改架构参数烘焙**：在进入梯度适配前，式 (8) 可严格等价地写入该 `GraphBN` 的冻结缓冲区（$\sigma_T^2$ 与 $\tilde\sigma_{\text{ref}}^2$ 均用 `float64` 计算）：
$$
s_{\text{eq}}^{(m)} = \sqrt{\frac{\sigma_T^{2,(m)} + \varepsilon_{\text{bn}}}{\tilde\sigma_{\text{ref}}^{2,(m)}(\hat\pi_T) + \varepsilon_{\text{bn}}}}, \qquad
\mu_{\text{bn,new}}^{(m)} = \mu_T^{(m)} - \tilde\mu_{\text{ref}}^{(m)}(\hat\pi_T) \odot s_{\text{eq}}^{(m)}, \qquad
\sigma_{\text{bn,new}}^{2,(m)} = \max\!\big((s_{\text{eq}}^{(m)})^{\odot 2} - \varepsilon_{\text{bn}},\; 10^{-12}\big).
\tag{9}
$$
当目标仅发生轻度偏移或需要保守平滑时，亦可按插值系数 $\alpha_{\text{bn}} \in [0, 1]$ 将式 (8) 与原源标准化 $z_S^{(m)}$ 凸组合（默认热启动取 $\alpha_{\text{bn}}=1.0$，并在零梯度对照中比较 $\alpha_{\text{bn}} \in \{0.5, 1.0\}$）。

#### 3.4.2 子模块 1B：冻结分类头下的跨层梯度先验加权矩对齐（`PWMA`）

由于 3 层 GIN 在 $0\to 3$ 剧烈尺寸/拓扑偏移下不仅产生逐通道缩放，还会引起非线性多跳混合与跨通道协方差旋转，我们在完成式 (9) `PW-BN` 热启动后，**严格冻结全部 6 个线性分类头参数 $\psi = \{(W_m^{\text{cls}}, b_m^{\text{cls}})\}_{m=1}^6$**，仅对特征提取与投影参数 $\phi = \theta \setminus \psi$（编码器权重 + `GraphBN` 仿射参数 + `first`/`second` 线性层）施加跨层先验加权矩对齐损失：
$$
\mathcal{L}_{\text{PWMA}}(\phi; \hat\pi_T) = \frac{1}{6}\sum_{m=1}^{6}\!\left[
\underbrace{\frac{1}{d}\Big(\|\mu_T(x^{(m)}) - \mu_{\text{ref}}^{x,(m)}(\hat\pi_T)\|_2^2 + \|\sigma_T(x^{(m)}) - \sigma_{\text{ref}}^{x,(m)}(\hat\pi_T)\|_2^2\Big)}_{\text{Pre-ReLU 激活一二阶对角矩对齐（防 Dead-ReLU 与方差爆炸）}}
+ \underbrace{\|\mu_T(u^{(m)}) - \mu_{\text{ref}}^{u,(m)}(\hat\pi_T)\|_2^2 + \gamma_{\text{cov}}\|\Sigma_T(u^{(m)}) - \Sigma_{\text{ref}}^{u,(m)}(\hat\pi_T)\|_F^2}_{\text{单位球面倒数第二层全协方差对齐（恢复跨通道判别几何）}}
\right],
\tag{10}
$$
其中 $\sigma_T(x^{(m)}) = \sqrt{\operatorname{Var}_T(x^{(m)}) + \varepsilon_{\text{std}}}$（$\varepsilon_{\text{std}}=10^{-5}$），$\Sigma_T(u^{(m)}) = \frac{1}{n_T}\sum_i (u_i^{(m)} - \mu_T(u^{(m)}))(u_i^{(m)} - \mu_T(u^{(m)}))^\top$，默认 $\gamma_{\text{cov}} = 5.0$（因单位球面上 $\operatorname{tr}(\Sigma)\le 1$ 致使 $\|\Sigma_T - \Sigma_{\text{ref}}\|_F^2$ 数值量级小于均值项，乘以 $\gamma_{\text{cov}}$ 平衡一二阶梯度尺度；同时设 $\gamma_{\text{cov}}=0$ 与对角方差版本作消融）。

---

### 3.5 引擎二：先验锚定信息最大化与原型自训练（`PA-IM` + `PA-PL`）

为在冻结源分类头几何下锁定正确类极性并拉开类簇间隔、同时彻底避免经典 SHOT/IM 的 50/50 边际挤压，定义：

1. **先验锚定信息最大化（`PA-IM`）**：记集成后验 $p_i(\phi) = \operatorname{softmax}(\bar z_\phi(G_i)) \in \Delta_1$，目标边际均值 $\bar p_T(\phi) = \frac{1}{n_T}\sum_{i=1}^{n_T} p_i(\phi)$，单头后验 $p_i^{(m)}(\phi) = \operatorname{softmax}(z_\phi^{(m)}(G_i))$ 及其均值 $\bar p_T^{(m)}(\phi)$，目标先验分布 $\hat q_T = [1-\hat\pi_T, \hat\pi_T]$（所有概率截断于 $[10^{-6}, 1-10^{-6}]$）：
   $$
   \mathcal{L}_{\text{PA-IM}}(\phi; \hat\pi_T)
   = \frac{1}{2}\left[\frac{1}{n_T}\sum_{i=1}^{n_T} H(p_i) + \frac{1}{6 n_T}\sum_{m=1}^{6}\sum_{i=1}^{n_T} H(p_i^{(m)})\right]
   + \frac{\lambda_{\text{kl}}}{2}\left[D_{\text{KL}}(\bar p_T \,\|\, \hat q_T) + \frac{1}{6}\sum_{m=1}^{6} D_{\text{KL}}(\bar p_T^{(m)} \,\|\, \hat q_T)\right].
   \tag{11}
   $$
2. **（可选消融项）先验锚定源原型伪标签自训练（`PA-PL`）**：直接复用源端已交付的单位球面类原型 $(\mu_{S,0}^{u,(m)}, \mu_{S,1}^{u,(m)})$，计算每图跨头余弦原型边际 $r_i = \frac{1}{6}\sum_{m=1}^6\big(\cos(u_i^{(m)}, \mu_{S,1}^{u,(m)}) - \cos(u_i^{(m)}, \mu_{S,0}^{u,(m)})\big)$（全程 `stop_grad`），取与先验 $\hat\pi_T$ 对齐的经验分位阈值 $\tau_r = Q_{1-\hat\pi_T}(r)$，仅对距阈值最远（最高置信度）的 Top-$\rho_{\text{conf}}$（默认 `60%`）目标图赋予硬伪标签 $\tilde y_i = \mathbb{I}[r_i \ge \tau_r]$ 并施加交叉熵 $\mathcal{L}_{\text{PA-PL}}$。
3. **双引擎联合优化目标与参数锚定**：
   $$
   \mathcal{L}_{\text{PAMA}}(\phi; \hat\pi_T)
   = w_{\text{pwma}}\,\mathcal{L}_{\text{PWMA}}(\phi; \hat\pi_T)
   + w_{\text{paim}}\,\mathcal{L}_{\text{PA-IM}}(\phi; \hat\pi_T)
   + w_{\text{pl}}\,\mathcal{L}_{\text{PA-PL}}(\phi; \hat\pi_T)
   + w_{\text{anc}}\,\|\phi - \phi_S\|_2^2.
   \tag{12}
   $$
   使用确定性全批 Adam（固定步数 $T_{\text{adapt}}$，梯度范数裁剪 `5.0`，**严格零目标标签早停**）优化 $\phi$，适配结束后在 `eval()` 模式下输出最终 6 头边际 $M_T^{(\text{adapt})} \in \mathbb{R}^{n_T \times 6}$。

4. **推理输出与可选先验对数几率校准**：
   - 默认直接采用适配后 6 头均值边际 $s_i^{\text{PAMA}} = \frac{1}{6}\sum_{m=1}^6 M_{T,i,m}^{(\text{adapt})}$（因 Engine 1 + Engine 2 已在特征与边际层直接锚定 $\hat\pi_T$，预测占比天然对齐 $\hat\pi_T$）；
   - 同时在超参网格中对比：(a) 叠加 `v3` 谱共识重加权 `rank1_offdiag` / `offdiag_rowsum`；(b) 叠加单调 `bayes_logit` 阈值平移（保证 ROC-AUC 零损伤）。

---

## 4. Theoretical Analysis（严格命题与证明）

> 本节全部定理均写明精确假设、精确公式与适用边界，绝不超前提宣称。

### 定理 1（图规模偏移下 `sum` 与 `mean` 读出的相反符号二阶矩畸变律）
设条件于图节点数 $N$ 与类别 $Y=y$，节点嵌入 $h_1,\dots,h_N \in \mathbb{R}^d$ 满足同分布均值 $\mathbb{E}[h_v\mid N, y] = \mu_y$、单节点协方差 $\operatorname{Cov}(h_v\mid N, y) = \Sigma_y$ 与不同节点间平均协方差 $\frac{1}{N(N-1)}\sum_{u\neq v}\operatorname{Cov}(h_u, h_v \mid N, y) = \Gamma_y$（当 $N \ge 2$；其中 $\Gamma_y \succeq -\frac{1}{N-1}\Sigma_y$，在局部弱相关图上通常 $\operatorname{tr}(\Gamma_y) \ll \operatorname{tr}(\Sigma_y)$）。则：
1. **`sum` 读出**：$\mathbb{E}[g_{\text{sum}} \mid N, y] = N\mu_y$，$\operatorname{Cov}(g_{\text{sum}} \mid N, y) = N\Sigma_y + N(N-1)\Gamma_y$。当目标图规模由 $N_S$ 骤缩至 $N_T \ll N_S$ 时，其相对源批归一化中心 $\mu_S \approx \bar N_S \bar\mu$ 产生量级为 $(\bar N_T - \bar N_S)\bar\mu$ 的线性负/正偏移（经线性层 $W^{(1)}$ 后直接推动大量通道落入 $\operatorname{ReLU}$ 负半轴引发 Dead-ReLU 坍塌），且协方差按 $O(N_T/N_S)$ 至 $O((N_T/N_S)^2)$ 萎缩。
2. **`mean` 读出**：$\mathbb{E}[g_{\text{mean}} \mid N, y] = \mu_y$（尺度不变），但条件协方差精确满足
   $$
   \operatorname{Cov}(g_{\text{mean}} \mid N, y) = \frac{1}{N}\Sigma_y + \left(1 - \frac{1}{N}\right)\Gamma_y.
   \tag{13}
   $$
   特别地，当 $\Sigma_y \succ \Gamma_y$（对非恒等节点图恒有 $\operatorname{tr}(\Sigma_y) > \operatorname{tr}(\Gamma_y)$）时，$\operatorname{tr}\big(\operatorname{Cov}(g_{\text{mean}}\mid N, y)\big)$ **随 $N$ 严格单调递减**；当 $N_S / N_T = r > 1$ 且节点嵌入弱相关（$\Gamma_y \approx 0$）时，`mean` 读出标准差放大 $\sqrt{r}$ 倍（如 $r=3.7 \implies \sqrt{r} \approx 1.92\times$，与实测 `1.60×–2.38×` 高度吻合！）。

*证明*。直接展开 $\operatorname{Cov}(\sum_{v=1}^N h_v \mid N, y) = \sum_{v=1}^N \operatorname{Cov}(h_v \mid N, y) + \sum_{u\neq v}\operatorname{Cov}(h_u, h_v \mid N, y) = N\Sigma_y + N(N-1)\Gamma_y$；两侧除以 $N^2$ 即得式 (13)。其迹为 $\operatorname{tr}(\Gamma_y) + \frac{1}{N}\operatorname{tr}(\Sigma_y - \Gamma_y)$，当 $\operatorname{tr}(\Sigma_y) > \operatorname{tr}(\Gamma_y)$ 时关于 $N$ 严格递减。$\square$

---

### 定理 2（无条件特征对齐在标签偏移下的精确反向偏差与 `PW-BN` 精确恢复性）
设源域类条件标准化特征 $z_S \mid (Y=y)$ 具均值 $\tilde\mu_{S,y}$ 与方差 $\tilde\sigma_{S,y}^2$（满足全源均值 $(1-\pi_S)\tilde\mu_{S,0} + \pi_S\tilde\mu_{S,1} = 0$，全源方差 $\mathbf{1}_d$），记判别主轴 $\Delta\tilde\mu_S := \tilde\mu_{S,1} - \tilde\mu_{S,0}$。设目标特征服从**联合逐坐标正仿射协变量偏移 + 任意标签先验偏移 $\pi_T \in (0, 1)$**：存在常数向量 $a \in \mathbb{R}_{>0}^d$、$c \in \mathbb{R}^d$，使 $h_T \mid (Y=y) \stackrel{d}{=} a \odot h_S^{(y)} + c$（且源与目标各坐标非退化 $\sigma_{S,j} > 0, \tilde\sigma_{\text{ref},j}(\pi_T) > 0$）。在 $\varepsilon_{\text{bn}} = 0$ 的总体极限下：

1. **常规无条件 TT-BN 的精确反向偏差**：常规 TT-BN 将目标映射为 $\hat z_T^{\text{TTBN}} = (h_T - \mu_T) / \sigma_T$，其相对真实源坐标系 $z_S$ 的期望偏差精确为
   $$
   \mathbb{E}_T\!\big[\hat z_T^{\text{TTBN}} - z_S\big]
   = -\tilde\mu_{\text{ref}}(\pi_T)
   = (\pi_S - \pi_T)\,\Delta\tilde\mu_S.
   \tag{14}
   $$
   对任一与源判别轴正对齐的线性分类方向 $w$（满足 $w^\top \Delta\tilde\mu_S > 0$），当 $\pi_T < \pi_S$ 时 TT-BN 把全部目标表征**正向推往正类**（偏移 $+(\pi_S-\pi_T)w^\top\Delta\tilde\mu_S > 0$），与真实标签偏移（目标正类更少）**方向完全相反**！
2. **`PW-BN`（式 8）的精确恢复性与误差单调支配性**：
   - 当 $\hat\pi_T = \pi_T$ 时，对任意正缩放 $a > 0$、任意平移 $c \in \mathbb{R}^d$ 与任意先验 $\pi_T \in (0, 1)$，式 (8) 对每个样本逐点精确恢复源坐标系标准化激活：
     $$
     \hat z_T^{\text{PW-BN}} \equiv z_S \qquad \text{（精确恒等，同时消除 } a\text{、}c\text{ 与标签偏移偏差）}。
     \tag{15}
     $$
   - 当存在先验估计误差 $\delta_\pi := \hat\pi_T - \pi_T \neq 0$ 时，`PW-BN` 的期望偏差精确等于 $\delta_\pi \Delta\tilde\mu_S$（方差缩放比精确等于 $\tilde\sigma_{\text{ref}}(\hat\pi_T)/\tilde\sigma_{\text{ref}}(\pi_T)$）；因此**当且仅当 $|\hat\pi_T - \pi_T| < |\pi_S - \pi_T|$ 时，`PW-BN` 在每一个判别坐标上均严格减小 TT-BN 的一阶对齐偏差**！

*证明*。由 $(1-\pi_S)\tilde\mu_{S,0} + \pi_S\tilde\mu_{S,1} = 0$ 得 $\tilde\mu_{\text{ref}}(\pi_T) = (1-\pi_T)\tilde\mu_{S,0} + \pi_T\tilde\mu_{S,1} = (\pi_T - \pi_S)\Delta\tilde\mu_S$。在 $h_T = a\odot h_S + c$ 与先验 $\pi_T$ 下，有 $\mu_T = a\odot(\mu_S + \sigma_S\odot\tilde\mu_{\text{ref}}(\pi_T)) + c$ 及 $\sigma_T = a\odot\sigma_S\odot\tilde\sigma_{\text{ref}}(\pi_T)$。因 $\mathbb{E}_T[\hat z_T^{\text{TTBN}}]=0$ 而 $\mathbb{E}_T[z_S]=\tilde\mu_{\text{ref}}(\pi_T)$，相减即得式 (14)。将 $\mu_T, \sigma_T$ 代入式 (8)（$\varepsilon_{\text{bn}}=0$）：
$$
\hat z_T^{\text{PW-BN}} = \frac{\tilde\sigma_{\text{ref}}(\hat\pi_T)}{a\odot\sigma_S\odot\tilde\sigma_{\text{ref}}(\pi_T)} \odot a \odot \big(h_S - \mu_S - \sigma_S\odot\tilde\mu_{\text{ref}}(\pi_T)\big) + \tilde\mu_{\text{ref}}(\hat\pi_T)
= \frac{\tilde\sigma_{\text{ref}}(\hat\pi_T)}{\tilde\sigma_{\text{ref}}(\pi_T)}\odot\big(z_S - \tilde\mu_{\text{ref}}(\pi_T)\big) + \tilde\mu_{\text{ref}}(\hat\pi_T).
$$
取 $\hat\pi_T = \pi_T$ 得 $\hat z_T^{\text{PW-BN}} \equiv z_S$；对一般 $\hat\pi_T$ 取目标期望得 $\mathbb{E}_T[\hat z_T^{\text{PW-BN}} - z_S] = \tilde\mu_{\text{ref}}(\hat\pi_T) - \tilde\mu_{\text{ref}}(\pi_T) = (\hat\pi_T - \pi_S - \pi_T + \pi_S)\Delta\tilde\mu_S = \delta_\pi \Delta\tilde\mu_S$，与式 (14) 比较幅值即证。$\square$

*(边界注记：当 $\varepsilon_{\text{bn}}>0$ 时，式 (15) 带有 $O(\varepsilon_{\text{bn}})$ 数值扰动；且定理 2 的精确点态恢复针对逐通道仿射协变量偏移，对跨通道非线性混合偏移须由式 (10) 梯度 `PWMA` 与 Engine 2 进一步补偿。)*

---

### 定理 3（联合偏移下无求逆先验估计 $\bar p_T$ vs 求逆型 Soft-BBSE 的精确 MSE 临界条件）
设冻结源校准概率 $p(G) \in [0, 1]$ 满足源端精确均值校准 $(1-\pi_S)\mu_0 + \pi_S\mu_1 = \pi_S$，类条件均值差 $\Delta := \mu_1 - \mu_0 \in (0, 1)$（非完美源分类器）。设目标域存在标签先验 $\pi_T \in (0, 1)$ 与混合协变量概率漂移 $\delta_{\text{cov}} := (1-\pi_T)(\mathbb{E}_T[p\mid Y=0] - \mu_0) + \pi_T(\mathbb{E}_T[p\mid Y=1] - \mu_1)$，且目标 i.i.d. 样本均值为 $\bar p_T = \frac{1}{n_T}\sum_{i=1}^{n_T} p(G_i)$（方差 $\sigma_T^2/n_T$）。考察未截断无求逆估计 $\tilde\pi_{\text{raw}} = \bar p_T$ 与已知精确 $(\mu_0, \Delta)$ 的理想未截断 Soft-BBSE 估计 $\tilde\pi_{\text{BBSE}} = (\bar p_T - \mu_0)/\Delta$：

1. **精确隐式收缩恒等式**：$\mu_0 = \pi_S(1-\Delta)$，且 $\mathbb{E}_T[\bar p_T] = (1-\Delta)\pi_S + \Delta\pi_T + \delta_{\text{cov}} = \pi_T + (1-\Delta)(\pi_S - \pi_T) + \delta_{\text{cov}}$。
2. **精确均方误差（MSE）支配临界条件**：$\operatorname{MSE}(\tilde\pi_{\text{raw}}) < \operatorname{MSE}(\tilde\pi_{\text{BBSE}})$ **当且仅当**
   $$
   \frac{1+\Delta}{\Delta^2}\!\left(\delta_{\text{cov}}^2 + \frac{\sigma_T^2}{n_T}\right)
   \;>\;
   (1-\Delta)(\pi_S - \pi_T)^2 + 2(\pi_S - \pi_T)\delta_{\text{cov}}.
   \tag{16}
   $$
   当源区分度 $\Delta$ 偏小或存在显著协变量漂移 $\delta_{\text{cov}}$ 时，左端因 $1/\Delta^2$ 急剧放大，使得无求逆估计 $\tilde\pi_{\text{raw}}$ 严格支配甚至已知真实源矩的理想 Soft-BBSE（实际中源矩估计误差 $e_{S,y}$ 只会进一步劣势化 BBSE）。
3. **1-Lipschitz 截断保界**：施加 $\operatorname{clip}_{[\pi_{\min}, \pi_{\max}]}$ 后，对任意真实先验 $\pi_T \in [\pi_{\min}, \pi_{\max}]$，截断不增大任何样本实现下的绝对误差与 MSE（因凸集投影 1-Lipschitz），且按 Hoeffding 不等式以至少 $1-\eta$ 概率满足 $|\hat\pi_T^{\text{raw}} - \pi_T| \le |(1-\Delta)(\pi_S-\pi_T) + \delta_{\text{cov}}| + \sqrt{\frac{\ln(2/\eta)}{2 n_T}}$。

*证明*。由 $(1-\pi_S)\mu_0 + \pi_S(\mu_0+\Delta) = \pi_S$ 立即解得 $\mu_0 = \pi_S(1-\Delta)$。展开 $\mathbb{E}_T[\bar p_T] = (1-\pi_T)\mu_0 + \pi_T(\mu_0+\Delta) + \delta_{\text{cov}} = \pi_S(1-\Delta) + \pi_T\Delta + \delta_{\text{cov}}$。从而 $\operatorname{MSE}(\tilde\pi_{\text{raw}}) = \big((1-\Delta)(\pi_S-\pi_T)+\delta_{\text{cov}}\big)^2 + \sigma_T^2/n_T$，而 $\operatorname{MSE}(\tilde\pi_{\text{BBSE}}) = (\delta_{\text{cov}}^2 + \sigma_T^2/n_T)/\Delta^2$。作差并消去公因子 $(1-\Delta) > 0$ 即得式 (16)。$\square$

---

### 定理 4（先验加权协方差几何合法性与冻结分类头边际矩控制界）
设单位球面特征 $u \in \mathbb{S}^{d-1}$ 上源类条件矩 $(\mu_{S,c}^u, \Sigma_{S,c}^u)$ 由式 (3) 给出，冻结线性分类头的边际向量为 $w = W_{1}^{\text{cls}} - W_{0}^{\text{cls}} \in \mathbb{R}^d$、截距 $b = b_1^{\text{cls}} - b_0^{\text{cls}}$（边际 $M(u) = w^\top u + b$）。对任意 $\pi \in [0, 1]$：

1. **半正定性与单位球面迹守恒**：混合协方差 $\Sigma_{\text{ref}}^u(\pi)$（式 7c）恒为对称半正定矩阵（$\Sigma_{\text{ref}}^u(\pi) \succeq 0$），且严格保持单位球面二阶能量守恒：
   $$
   \operatorname{tr}\!\big(\Sigma_{\text{ref}}^u(\pi)\big) + \|\mu_{\text{ref}}^u(\pi)\|_2^2 \equiv 1.
   \tag{17}
   $$
2. **冻结分类头输出边际一二阶矩扰动界**：记 $P_S^{(\pi)} := (1-\pi)P_S(\cdot\mid Y=0) + \pi P_S(\cdot\mid Y=1)$ 为目标先验为 $\pi$ 的理想源混合分布。则适配后目标特征的冻结分类边际 $M_T = w^\top u_T + b$ 与理想先验源混合边际 $M_{\text{ref}}^{(\pi)}$ 精确满足：
   $$
   \big|\mathbb{E}_T[M_T] - \mathbb{E}_{P_S^{(\pi)}}[M]\big| \le \|w\|_2\,\|\mu_T(u) - \mu_{\text{ref}}^u(\pi)\|_2,
   \tag{18a}
   $$
   $$
   \big|\operatorname{Var}_T(M_T) - \operatorname{Var}_{P_S^{(\pi)}}(M)\big| \le \|w\|_2^2\,\|\Sigma_T(u) - \Sigma_{\text{ref}}^u(\pi)\|_2 \le \|w\|_2^2\,\|\Sigma_T(u) - \Sigma_{\text{ref}}^u(\pi)\|_F.
   \tag{18b}
   $$

*证明*。因 $\Sigma_{S,c}^u \succeq 0$ 且 $\pi(1-\pi)(\mu_{S,1}^u - \mu_{S,0}^u)(\mu_{S,1}^u - \mu_{S,0}^u)^\top \succeq 0$，凸组合仍半正定。对每个类别 $c$，由 $\|u_i\|_2^2=1$ 有 $\operatorname{tr}(\Sigma_{S,c}^u) + \|\mu_{S,c}^u\|_2^2 = \frac{1}{n_{S,c}}\sum_{i:y_i=c}\|u_i\|_2^2 = 1$；再由全方差公式，对任意混合权重 $\pi$ 有 $\operatorname{tr}(\Sigma_{\text{ref}}^u(\pi)) + \|\mu_{\text{ref}}^u(\pi)\|_2^2 = (1-\pi)\cdot 1 + \pi\cdot 1 = 1$。式 (18a–18b) 由 Cauchy–Schwarz 不等式与谱范数 $\le$ Frobenius 范数立得。$\square$

*(诚实边界披露：式 18a–18b 仅控制一二阶边际矩，不自动保证任意非高斯或标签翻转分布下的零一误分类风险为零——这正说明为何需要冻结源分类头、参数锚定 $w_{\text{anc}}\|\phi - \phi_S\|_2^2$ 与 Engine 2 共同锁定类极性。)*

---

### 定理 5（`PA-IM` 在任意类先验下的零偏差驻点性与防全类塌缩势垒）
考察单个二元预测概率向量 $p_1,\dots,p_{n_T} \in (0, 1)$ 的先验锚定信息最大化目标 $\mathcal{J}_{\text{PA-IM}}(p; \hat\pi_T) := \frac{1}{n_T}\sum_{i=1}^{n_T} H(p_i) + \lambda_{\text{kl}}\,D_{\text{KL}}(\bar p_T \,\|\, \hat\pi_T)$（$\lambda_{\text{kl}} > 0, \hat\pi_T \in (0, 1)$），对比经典均匀信息最大化 $\mathcal{J}_{\text{IM}}(p) := \frac{1}{n_T}\sum_{i=1}^{n_T} H(p_i) - H(\bar p_T)$：

1. **非负性与任意先验全局极小解**：$\mathcal{J}_{\text{PA-IM}}(p; \hat\pi_T) \ge 0$ 恒成立，且达到全局下界 $0$ **当且仅当**全部预测完全确定（$p_i \in \{0, 1\}$）且其正类占比严格等于 $\hat\pi_T$（对整数样本即 $\frac{1}{n_T}\sum p_i = \hat\pi_T$）。
2. **边际平衡项在真先验处的精确零梯度 vs 均匀 IM 的非零毁损梯度**：设 $\hat\pi_T = \pi_T$。在任意满足真实边际校准 $\bar p_T = \pi_T$ 的预测器（包括贝叶斯最优后验 $p_i^\star = P_T(Y=1\mid G_i)$）处：
   $$
   \left.\frac{\partial}{\partial \bar p_T} D_{\text{KL}}(\bar p_T \,\|\, \pi_T)\right|_{\bar p_T = \pi_T} = 0,
   \qquad\text{而}\qquad
   \left.\frac{\partial}{\partial \bar p_T}\big(-H(\bar p_T)\big)\right|_{\bar p_T = \pi_T} = \log\frac{\pi_T}{1-\pi_T} \neq 0 \;\;(\forall\,\pi_T \neq 0.5).
   \tag{19}
   $$
   故均匀 IM 在 $\pi_T \neq 0.5$ 时对贝叶斯最优分类器持续施加幅值为 $|\log\frac{\pi_T}{1-\pi_T}|$ 的毁损梯度（如 $\pi_T=0.17$ 时高达 `1.59`），而 `PA-IM` 边际项施加**精确零干扰**。
3. **防全类塌缩势垒**：任何单类塌缩解（$p_i \equiv 0$ 或 $p_i \equiv 1$）在 $\mathcal{J}_{\text{PA-IM}}$ 下均遭遇严格正惩罚：
   $$
   \mathcal{J}_{\text{PA-IM}}(\mathbf{0}; \hat\pi_T) = \lambda_{\text{kl}}\log\frac{1}{1-\hat\pi_T} > 0, \qquad
   \mathcal{J}_{\text{PA-IM}}(\mathbf{1}; \hat\pi_T) = \lambda_{\text{kl}}\log\frac{1}{\hat\pi_T} > 0,
   \tag{20}
   $$
   相比非塌缩双类聚类解形成明确能量势垒。

*证明*。因 $H(p_i) \ge 0$ 且 $D_{\text{KL}}(\bar p_T \,\|\, \hat\pi_T) \ge 0$，第 (1) 条由等号成立条件立得。对 $\bar p \in (0, 1)$ 直接求导：$\frac{d}{d\bar p}[\bar p\log\frac{\bar p}{\pi_T} + (1-\bar p)\log\frac{1-\bar p}{1-\pi_T}] = \log\frac{\bar p(1-\pi_T)}{(1-\bar p)\pi_T}$，代入 $\bar p = \pi_T$ 得 $0$；而 $\frac{d}{d\bar p}[\bar p\log\bar p + (1-\bar p)\log(1-\bar p)] = \log\frac{\bar p}{1-\bar p}$。代入 $\bar p \to 0^+$ 与 $\bar p \to 1^-$ 即得式 (20)。$\square$

---

## 5. Experimental Design, Ablation Matrix, Hyperparameter Search & Release Protocol

### 5.1 数据集划分（与 `SFGDA-v3` 严格一致，确认池 100% 封锁）

- **Phase 1 开发与消融集（6 基准，全部 12 有向迁移对 `0→1..3→2`，5 配对种子 `0..4`，360 迁移单元）**：
  - `Mutagenicity`（`Node` & `Edge`，Accuracy % 为主，同步报告 ROC-AUC %）
  - `NCI1`（`Node` & `Edge`，Accuracy % 为主，同步报告 ROC-AUC %）
  - `PROTEINS`（`Node` & `Edge`，Accuracy % 为主，同步报告 ROC-AUC %）
- **Phase 2 独立确认池（5 基准，100% 封锁，仅在 Phase 1 全部放行谓词 `True` 后零选参盲测）**：
  - `FRANKENSTEIN`（`Node` & `Edge`，连续节点属性，Accuracy %）
  - `ogbg-molhiv`（`Node` & `Edge`，多列离散原子编码，主指标 **ROC-AUC %**——专门盲检双引擎特征排序本身在无标签偏移增益场景下的真实提升！）
  - `DD`（**仅 `Node`**，Accuracy %；`DD Edge` 显式标 `unavailable`）

### 5.2 系统消融矩阵（精确检验 H1–H4，全同源检查点零混杂）

除 5 个源训练家族（`dualenc_scalehop` 主架构、`ctrl_dual_sum_ens` 同参双 `sum` 对照、`specshift_shared` 单干验证、`plain_jk_mean_sum`、`plain_last_sum`）外，在完全相同的 `dualenc_scalehop` 冻结源检查点上设置 **12 项精确配对消融与竞争对照**：

| 组别 | 对照键 | 改动因素（相对主方法 `PAMA-GDA`） | 检验的核心问题 |
|---|---|---|---|
| **冻结锚点** | `ctrl_frozen_raw` | 零目标统计，原始 6 头均值 | 绝对冻结基线 |
| **冻结上限** | `ctrl_v3_posthoc` | 100% 冻结编码器 + `rank1_offdiag + rawprob_sum + bayes_logit` | 检验是否实质性突破 `v3` 冻结天花板（H1） |
| **无条件对齐基线** | `ctrl_ttbn_graph` / `ctrl_ttbn_all` | 经典 TT-BN（仅 GraphBN / 全网 BN），无先验加权 | 实证定理 2 反向偏差（H2） |
| **无条件对齐基线** | `ctrl_uncond_coral` | 同 Engine 1 梯度对齐与步数，但设 $\hat\pi_T \equiv \pi_S$ | **精确隔离 Engine 1 先验加权的净因果增益（H2）** |
| **经典 SFDA 基线** | `ctrl_naive_shot` | 同 Engine 2 优化与步数，但用均匀 $-H(\bar p)$ 取代 $D_{\text{KL}}(\bar p\|\hat q_T)$ | **精确隔离 Engine 2 先验锚定的净因果增益（H3）** |
| **Engine 1 零梯度** | `abl_pwbn_graph` / `abl_pwbn_all` | 仅闭式 `PW-BN`（图级 / 图+节点级），零反向传播 | 检验纯闭式 `PW-BN` 修复 Dead-ReLU 与 $1/\sqrt{N}$ 爆炸的即时贡献（H1/H2） |
| **仅 Engine 1** | `abl_e1_pwma_only` | `PW-BN` + 梯度 `PWMA`（$w_{\text{paim}}=w_{\text{pl}}=0$） | 隔离 Engine 1 单独贡献，检验是否缺类极性锐化（H2/H4） |
| **Engine 1 协方差消融** | `abl_e1_diag_only` | 将单位球面全协方差对齐改为仅对角方差（$O(Md)$ 交付量） | 检验跨通道全协方差 vs 轻量对角方差的性价比 |
| **仅 Engine 2** | `abl_e2_paim_only` | 仅梯度 `PA-IM`（无 `PW-BN`、$w_{\text{pwma}}=0$） | 隔离 Engine 2 单独贡献，检验 `0→3` 起点坍塌下无 Engine 1 是否受阻（H3/H4） |
| **主方法核心** | **`PAMA_default`** | `PW-BN` 热启动 + 梯度 `PWMA` + `PA-IM` + 参数锚定 + `EB-Shrink` | **唯一预注册无选参主结果（H1–H4）** |
| **原型自训练增项** | `abl_pama_with_pl` | 在 `PAMA_default` 上额外加入原型伪标签项 $\mathcal{L}_{\text{PA-PL}}$ | 检验原型伪标签是正向增益还是在 `0→3` 引入确认偏差 |
| **推理后处理增项** | `abl_pama_plus_bayes` | 在 `PAMA_default` 适配后输出上叠加 `bayes_logit` 校准 | 检验适配后是否还需推理端先验平移 |

### 5.3 目标端全量超参搜索设计（零源端重训、全盲封存）

因全部目标端适配仅复用已冻结源模型包（零额外源端训练），我们在 Phase 1 针对 `PAMA-GDA` 预注册一组紧凑且覆盖核心敏感轴的结构化目标端超参搜索（全部配置在盲适配阶段一次性运行并联合写入 `BLIND FREEZE`）：

| 超参轴 | 候选取值 | 预注册默认（`PAMA_default`） | 物理含义 |
|---|---|---|---|
| `lr_adapt` | `{5e-4, 1e-3, 2e-3}` | `1e-3` | 目标端编码器更新步长 |
| `steps` | `{15, 30}` | `30` | 固定全批迭代步数（零目标早停） |
| `w_pwma` | `{0.5, 1.0, 2.0}` | `1.0` | Engine 1 先验加权矩对齐权重 |
| `w_paim` | `{0.25, 0.5, 1.0}` | `0.5` | Engine 2 先验锚定信息最大化权重 |
| `w_anc` | `{1e-3, 1e-2, 5e-2}` | `1e-2` | 参数锚定正则（保护 `0→1` 不漂移） |
| `prior_damp` | `{'eb_shrink', 'fixed_1.0'}` | `'eb_shrink'` | 经验贝叶斯自适应阻尼 vs 全量先验 |

*(说明：完整笛卡尔积为 $3\times 2\times 3\times 3\times 3\times 2 = 324$ 组；为兼顾算力预算与统计严谨性，将在快速探索探针结果与 Codex 复核意见合并后的 R2 定稿中锁定最终紧凑主网格，如 24–48 组核心格点，使双卡 24 进程总时长控制在 1.5–2.5 小时内，并在 `configs/plan.json` 中精确登记候选数、去重拟合数、主结果 `PAMA_default` 与事后开发最优 `PAMA_DevBest` 的严格分列规则。)*

### 5.4 Phase 1 → Phase 2 唯一机器可执行放行门控（待 R2 结合探索基线最终定锚）

须在全部 6 项 Phase 1 开发基准联合 `BLIND FREEZE` 与逐字节独立复算 **`rescored=True`** 后自动判定；**`PAMA_default` 须同时满足以下 5 条布尔谓词全部为 `True`** 方可解锁 Phase 2 确认池（否则自动 `HOLD_DEV_STOP`）：

1. **`g_break_03_auc`（核心攻关：真正打破 `0→3` 排序天花板）**：在 `NCI1`（Node & Edge 均值）与 `Mutagenicity`（Node & Edge 均值）的极端 `0→3` 方向上，`PAMA_default` 的 ROC-AUC 均严格高于冻结锚点 `ctrl_frozen_raw` 与 `ctrl_v3_posthoc`，且 `NCI1` N/E `0→3` 平均 ROC-AUC 提升 $\ge +2.0$ 个百分点（真正把 `NCI1 0→3` 拉离 `~55%` 泥潭！）；
2. **`g_beat_frozen_overall`（全局突破冻结天花板）**：在 Phase 1 全部 6 基准 12 方向总均分上，`PAMA_default` 在 $\ge 5/6$ 基准上严格优于 `ctrl_frozen_raw`，6 基准均分相对 `ctrl_frozen_raw` 满足 $\Delta\text{Acc} \ge +1.5$、$\Delta\text{AUC} \ge +1.0$，且相对 `ctrl_v3_posthoc` 满足 $\Delta\text{Acc} \ge +0.5$、$\Delta\text{AUC} \ge +0.8$；
3. **`g_no_mild_regression`（近距离强源方向零明显回撤）**：在全部 6 基准的近距离 `0→1` 方向均分上，`PAMA_default` 相对 `ctrl_frozen_raw` 满足 $\Delta\text{Acc} \ge -0.5$ 点，且在 `Mutagenicity`（Node/Edge 12 方向均分）上相对 `ctrl_frozen_raw` 均不低于 `-0.5` 点；
4. **`g_beat_uncond_and_shot`（因果机制净胜）**：6 基准均分（Acc 与 AUC）同时严格高于无条件对齐对照 `ctrl_uncond_coral` 与经典无源对照 `ctrl_naive_shot`；
5. **`g_beat_fair_ensemble`（排除纯参数集成红利）**：6 基准均分（Acc 与 AUC）严格高于同参数量 `ctrl_dual_sum_ens` 冻结与适配基线及单头 `plain_jk_mean_sum`。

### 5.5 结果呈现与 USBD（KDD '26）对比规范

严格按 [SOP §5](../../../docs/experiment_sop.md) 与 [基线登记 §3](../../../docs/baseline.md) 呈现：
- **标准十二方向 × 多数据集（Node / Edge 并列）总表**（行 `0→1` 至 `3→2`，表尾依次列 **`V4 统一最优`**、**`V4 默认`**、**`USBD`**、**`相对 USBD`** 点差与 **`胜出方向`** `x/12`；未公开单元严格标 `—` 绝不编造）；
- **附表：`0→{1,2,3}` USBD 原文背景对照子表**（列出 `Mutagenicity` N/E、`NCI1` N/E 的 `0→1 / 0→2 / 0→3` 逐方向与 `x/3` 胜出数，单独标明权限差异：USBD 交付 $K=20$ 张带标签合成源图重训，本方法零源图/零合成图）；
- **`ogbg-molhiv`（Phase 2 确认池）单列 ROC-AUC % 报告，绝不与 TU Accuracy % 混算总分**。

---

## 6. Open Design Questions for Independent Codex Review（请复核者重点攻防与补充）

1. **数学与定理严格性审计**：逐条核验定理 1–5 的假设与证明是否存在隐藏漏洞、退化边界（如单类样本数小、$\Sigma_T$ 秩亏、$\varepsilon_{\text{bn}}>0$ 时的 `PW-BN` 残差、`EB-Shrink` 在 $n_T$ 较小或强偏时的收缩性质、以及单位球面上 `PWMA` 梯度是否可能引发特征范数/数值退化）。
2. **`GraphBN` 烘焙公式 (9) 的数值安全性**：当源类方差极小或 $\tilde\sigma_{\text{ref},j}^2 > \sigma_{T,j}^2$ 时，式 (9) 中 $\sigma_{\text{bn,new}}^{2,(m)} = (s_{\text{eq}}^{(m)})^2 - \varepsilon_{\text{bn}}$ 是否可能撞到下界 $10^{-12}$ 导致与式 (8) 偏离？是否应直接在 `GraphBN` 前向内实现精确先验加权仿射层而非反解 `running_var`？
3. **Node-level vs Graph-level 对齐的选择**：在 3 层 GIN 内部，节点度数偏移在 Layer 1–3 的 `PopulationBN` 已产生前置扭曲；若仅对 `GraphBN` 做 `PW-BN` 而保留节点 `PopulationBN` 冻结，是否足以修复 `0→3` 的深层表示？节点级类条件矩的图大小加权（按节点平均 vs 按图等权平均）哪种在理论上更一致？
4. **目标端自训练与 `PWMA` 的协同稳定性**：`PA-IM` 中条件熵项在初期高噪预测下是否会与 `PWMA` 冲突？是否需要线性/余弦 warmup（前几步仅运行 `PWMA` 恢复流形、后半程逐步开启 `PA-IM`）或改用温和温度缩放/特征级对比一致性正则？
5. **隐私/信息边界与 KDD 审稿人攻击预判**：源端交付 $6\times 2$ 个 $128\times 128$ 类条件协方差矩阵是否可能被 KDD 审稿人质疑“统计量字节数偏大或存在特征反演风险”？是否应将低秩/对角矩（$O(Md)$ 标量）或单共享特征空间作为主方法或显式主消融？
6. **评估与放行协议完备性**：检查 5 条 Phase 1 门控谓词、超参预算、对照公平性与合成测试清单（Landlock、标签扰动、零源图白名单、确定性双卡复现、逐字节 `rescored=True`）是否还存在任何可钻空子或未闭合的契约缺口。
