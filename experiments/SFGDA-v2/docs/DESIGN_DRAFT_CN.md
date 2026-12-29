# 无源图域适应中，尺度解耦读出与先验感知成对选择能否安全改善跨规模迁移？

*Scale-Decoupled Graph Readout and Prior-Profiled Paired Selection for Source-Free Graph Classification (SFGDA-v2)*

**研究设计稿（v2 定稿 R3，已全部闭环独立 Codex R1 `ctx_99a7dab5e80d` 与 R2 `ctx_bc5a746101f7` 全部数学与协议意见） · 图级闭集分类 · 单源白盒模型 · 批量无标签目标图 · 严格 K=0**

---

## 0. 承接 v1 / v1.1 的实证复盘与证据台账

前两代严格 `K=0`（目标适应阶段零目标标签、联合 `BLIND FREEZE`、逐字节复算 `rescored=True`）开发实验在 `Mutagenicity`（Node / Edge 各 12 方向 × 5 配对种子）上均已依预注册止损条款暂停扩展；独立确认集 `NCI1` 与 `PROTEINS` 至今保持 100% 未触碰。以下严格区分**已登记并经 `rescored=True` 核验的正式摘要数据**与**用于立题的探索性只读探针数据**（凡参与 v2 放行门控的基线均须在 v2 同一封存与复算管线下重新配对跑出）：

1. **已登记正式结果（`phase1-03/Mutagenicity_{node,edge}/summary.json`，`rescored=True`）**：
   - `plain_source_gin`（3 层 `sum`-pool GIN + L2 投影头 + 源内早停，冻结直测）：12 方向 Acc **`70.24% / 68.83%`**，ROC-AUC **`74.97% / 74.09%`**；在近/中距离方向 `0→1` 上达 `78.36% / 75.81%`（AUC `79.99% / 80.34%`），但在两端极端规模迁移 `0→3`（`59.54% / 59.04%`，AUC `65.92% / 65.97%`）与 `3→0`（`60.52% / 60.96%`，AUC `64.01% / 61.98%`）显著偏低。
   - `ttbn_source_gin`（全层池化 TT-BN）：12 方向 Acc 跌至 `65.94% / 66.75%`（平均损失 **`-4.30 / -2.07`** 点，AUC 跌至 `72.83% / 73.25%`）。
   - `ig_v11_full`（主方法）：12 方向 Acc `67.35% / 67.95%`（AUC `73.34% / 73.68%`），未通过 Phase 1 门槛；其中 `4_joint` 源端净纠错率在 `8/20`（Node）与 `13/20`（Edge）个交付模型上选出 $\widehat\rho=0$（平均源端 $J_S(\widehat\rho)$ 仅 `+0.18 / +0.07` 点）。在 Node `0→1` 上，`ig_v11_full` 相对 `plain_source_gin` 虽然 AUC 上升 `+2.26` 点（`79.99% → 82.25%`），但预测正例率升至 `48.86%`、Acc 下降 `-5.89` 点（该差异混杂了源训练、几何、全层 BN 与 IM 自训练，本身不能归因于单一因素）。
   - 由已核验 `Acc = (1-\pi)\mathrm{Recall}_0 + \pi\mathrm{Recall}_1` 反推的四个域类先验 $\pi$ 近似为：`52.49% / 48.62%`（域 0）、**`32.66% / 33.30%`**（域 1）、`40.13% / 42.99%`（域 2）、`53.27% / 53.64%`（域 3）——证实规模分段伴随剧烈类先验漂移。
2. **仅作立题动机的探索性只读探针（来自对 `phase1-03` 已有检查点的 CPU 前向诊断，未经正式盲评登记，不直接充当 v2 放行分数）**：
   - 未经任何目标更新的 `v1.1` 联合检查点回放可达 `70.51% / 70.00%` Acc（AUC `76.03% / 76.11%`），提示必须将**同协议复现并登记的 `ref_frozen_joint`** 纳入 v2 硬对照；
   - 冻结 `plain_source_gin` 在事后最优阈值下的单调校准上界（Oracle Ceiling）在 `0→3` 上仅约 `62.45% / 62.34%`、在 `3→0` 上仅约 `62.16% / 63.67%`，说明仅靠阈值/先验平移不足以解决极端规模迁移，必须改变样本排序；
   - 在同一冻结 `plain_source_gin` 上拆开节点级 BN 与图级 BN 做只读前向干预：仅重置图级 BN 双矩（节点 BN 冻结）可把 `0→3` 推升至约 `66.10% / 66.36%`（5/5 种子），却令 `3→0` 跌至 `53.69% / 52.44%`、`0→1` 跌至 `66.16% / 67.49%`；仅重置图级 BN 方差则把 `3→0` 推至 `62.27% / 62.32%`、`0→1` 推至 `79.30% / 75.89%`。

**立题定位**：两代探索削弱了“目标 2-edge 交换共享分类度量”在本规模划分上的实用性（并非否定一切图几何方法在其他偏移下的可能性）。`SFGDA-v2` 转向检验一个聚焦且可证伪的新机制：将读出层解耦为**尺度不变子结构路径 + 可校准广延路径**，并在无目标梯度更新前提下，检验**先验感知的成对决策与成对胜率（pair-win）下界选择规则**能否安全利用非对称读出干预。

---

## 1. Research Question

**在单源白盒模型、批量无标签目标图且严格 $K=0$（零目标标签、零合成源图交付）的设定下，能否通过（1）显式分离尺度不变子结构读出与可校准广延计数读出，并（2）在未知目标类先验 $\pi_T$ 存在时，基于源内校准的响应似然比与精确有限样本成对恒等式，构造关于条件期望准确率差与成对胜率（pair-win）差的保守下界选择规则，从而在不损伤近距离及强类先验偏移方向的前提下，实质性改善极端跨规模迁移（`0→3` 与 `3→0`）？**

四个职责分明的可证伪子问题：

1. **H1（解耦读出的冻结表征价值）**：在严格匹配有效参数量与训练预算的前提下，冻结 `Scale-Decoupled GIN`（`v2_frozen_full`）相对原 `ref_plain_gin`、`ref_frozen_joint` 与等参数双 `sum` 头对照，是否具有稳定的跨规模表征与排序净增益？
2. **H2（非对称读出臂的可用改善空间）**：在固定编码器的单次前向中，四条候选读出臂 $\{a_0, a_{\text{inv}}, a_{\text{var}}, a_{\text{both}}\}$ 在目标批次上实际存在多大比例的“同批双指标（Acc 与 AUC）可改善空间”及事后单臂上限？
3. **H3（先验感知成对选择器的实际净价值）**：`P3-Gate` 选择器在完全相同的源检查点与四条候选臂上，能否实现相对 `v2_frozen_full` 及任意单一固定臂的净增益，并在严格匹配对照（有符号响应、置乱 $h$、固定 $\pi=0.5$、单点 $\widehat\pi_{\text{MLE}}$、去成对胜率护栏、直接头预测）下验证其有效性与边界？
4. **H4（跨数据集独立盲测复制）**：仅当 `Mutagenicity`（Dev）全部锁定数值门槛通过且未触发简洁性否决时，在未触碰的 `NCI1` 与 `PROTEINS`（Node / Edge 共 4 任务）上一次性联合盲封存并按预锁定确认判据检验可复现性。

---

## 2. Motivation

### 2.1 标准 `sum`-pool + `Graph-BN` + `L2` 读出的三重耦合机制

设 `v1.1` 的 3 层 GIN 编码器（`experiments/SFGDA-v1.1/src/model.py:28-49`）按如下递推生成节点嵌入 $H=\{h_v\}_{v\in V}\subset\mathbb R^d$（$d=128$）：
$$
h_v^{(\ell+1)} = \mathrm{BN}_\ell\!\Big(\mathrm{ReLU}\!\big(W_{\ell,2}\,\mathrm{ReLU}\big(W_{\ell,1}(h_v^{(\ell)}+\textstyle\sum_{u\sim v} h_u^{(\ell)})+b_{\ell,1}\big)+b_{\ell,2}\big)\Big),\qquad \ell=0,1,2.
\tag{0}
$$
注意节点级 $\mathrm{BN}_\ell$ 位于第二个 $\mathrm{ReLU}$ 之后，因此输出 $h_v=h_v^{(3)}$ 可取正负值。随后标准广延头计算 $S(G)=\sum_{v\in V} h_v = n\bar h(G)$ 与
$$
\tilde a(G)=\gamma\odot\frac{W_1 S(G)+b_1-\mu_S^{\text{BN}}}{\sqrt{v_S^{\text{BN}}+\epsilon_{\text{BN}}}}+\beta,\qquad
u(G)=\frac{z_{\text{raw}}(G)}{\max(\|z_{\text{raw}}(G)\|_2,\epsilon_N)},\quad z_{\text{raw}}(G)=W_2\,\mathrm{ReLU}(\tilde a(G))+b_2.
$$

1. **正齐次性破坏的条件**：当沿射线令 $S\mapsto\kappa S$（$\kappa>0$，局部平均组成 $\bar h$ 不变）时，第 $j$ 维 `ReLU` 前激活可写为 $A_j\kappa + C_j$，其中
   $$
   A_j = \frac{\gamma_j(W_1 S)_j}{\sqrt{v_{S,j}^{\text{BN}}+\epsilon_{\text{BN}}}},\qquad
   C_j = \frac{\gamma_j(b_{1,j}-\mu_{S,j}^{\text{BN}})}{\sqrt{v_{S,j}^{\text{BN}}+\epsilon_{\text{BN}}}} + \beta_j.
   $$
   仿射前激活沿该射线保持正齐次性的**充要条件**是 $C_j=0$（而非仅仅 $b_{1,j}-\mu_{S,j}^{\text{BN}}=0$）。当 $A_j+C_j>0$ 且 $\kappa A_j+C_j\le 0$ 时（典型出现于 $\kappa\ll 1$ 且 $C_j<0$），该通道在缩放下关闭；射线缩放保持归一化输出不变的一个**充分条件**是 $C=0,\ b_2=0$ 且输出范数高于 $\epsilon_N$（并非必要条件，例如单通道 $z=(1+\mathrm{ReLU}(\kappa-\tfrac12))e_1$ 在有非零偏置与通道翻转时归一化方向仍恒定）。具体翻转幅度与排序退化属于实证假设，需由实验检验。
2. **背景稀释（线性 vs 指数抑制）**：对任意非零向量且在精确归一化（忽略不同 $\epsilon_N$ 截断）下，$\frac{S(G)}{\|S(G)\|_2}=\frac{\bar h(G)}{\|\bar h(G)\|_2}$。若图 $G=M\cup B$ 由固定子图 $M$（$n_M$ 节点）与中性背景 $B$（$n_B$ 节点）组成且节点嵌入不变，则原始均值 $\bar h(G)=\frac{n_M}{n_M+n_B}\bar h(M)+\frac{n_B}{n_M+n_B}\bar h(B)$ 中子图权重按 $\frac{n_M}{n_M+n_B}$ 衰减（归一化方向误差还依赖于向量范数下界；例如零和背景不会改变方向，而同号非零背景则导致线性稀释）。
3. **图级均值替换与类先验偏移混淆**：如 §3.2 定理 2 所示，全目标均值差 $\mu_T-\mu_S$ 精确包含先验漂移项 $(\pi_T-\pi_S)(\mu_{T,1}-\mu_{T,0})$；同样，若在目标端引入常规信息最大化中的负边缘熵项 $-H(\bar p)$，其单独**极小值**位于均匀分布 $\bar p=0.5$（最大化边缘熵 $H(\bar p)$），在类先验偏移下与真实目标先验相冲突。

### 2.2 无标签干预选择的不可辨识极小极大遗憾界（命题 0）

在没有跨域迁移前提时，任何仅看无标签目标批的全局臂选择规则都无法保证在所有兼容世界中零遗憾。

**命题 0（双世界极小极大遗憾下界）**。*固定已交付源包、目标无标签批 $\mathcal D_T=\{G_1,\dots,G_n\}$ 及两条候选臂 $a_0, a_j$，设二者的硬决策差异集 $D_{\text{diff}}=\{i\in\{1,\dots,n\}: d_{ij}\neq 0\}$ 占比 $p_j = |D_{\text{diff}}|/n \in [0,1]$。则存在两个具有**完全相同**无标签观测的目标标注世界 $s\in\{1,2\}$，使得对任意仅依赖无标签观测的选择器 $\hat a\in\{a_0,a_j\}$，定义单世界相对最优臂的遗憾 $\mathrm{Reg}_s(a)=R^{(s)}(a)-\min_{b\in\{a_0,a_j\}} R^{(s)}(b)$（$R^{(s)}$ 为该世界上的 0-1 错误率），均有：*
1. *（确定性选择器）$\min_{a\in\{a_0,a_j\}}\max_{s\in\{1,2\}} \mathrm{Reg}_s(a) = p_j$，且对任意确定性臂 $a\in\{a_0,a_j\}$ 有 $\mathrm{Reg}_1(a)+\mathrm{Reg}_2(a)=p_j$；*
2. *（允许随机化选择器，以概率 $u\in[0,1]$ 选 $a_j$）$\inf_{u\in[0,1]}\max_{s\in\{1,2\}} \mathbb E_{\text{coin}}[\mathrm{Reg}_s(\hat a)] = \frac{p_j}{2}$。*

**证明**。在一致集 $D_{\text{diff}}^c$ 上，令两个世界取相同标签，设两臂在该集合上的共同错误占比为 $q\in[0,1-p_j]$。在差异集 $D_{\text{diff}}$ 上，令世界 1 的标签处处与 $a_0$ 一致、世界 2 的标签处处与 $a_j$ 一致。于是：
- 世界 1：$R^{(1)}(a_0)=q,\ R^{(1)}(a_j)=q+p_j$，故 $\mathrm{Reg}_1(a_0)=0,\ \mathrm{Reg}_1(a_j)=p_j$；
- 世界 2：$R^{(2)}(a_0)=q+p_j,\ R^{(2)}(a_j)=q$，故 $\mathrm{Reg}_2(a_0)=p_j,\ \mathrm{Reg}_2(a_j)=0$。

因此无论确定性选择器选 $a_0$ 还是 $a_j$，均有 $\mathrm{Reg}_1(a)+\mathrm{Reg}_2(a)=p_j$ 且 $\max_s\mathrm{Reg}_s(a)=p_j$（注意符号化差值 $[R^{(1)}(a_j)-R^{(1)}(a_0)]+[R^{(2)}(a_j)-R^{(2)}(a_0)]=p_j-p_j=0$，故必须以**遗憾**或**绝对错误和**表述，而不能以带符号风险差表述）。若允许以概率 $u$ 随机选 $a_j$，两世界期望遗憾分别为 $u p_j$ 与 $(1-u)p_j$，其最大值 $\max(u,1-u)p_j$ 当 $p_j>0$ 时在 $u=1/2$ 处取唯一极小值 $p_j/2$（当 $p_j=0$ 时所有 $u\in[0,1]$ 均取 $0$）。$\square$

**设计启示**：不可辨识界表明，**绝不能声称存在“无前提、无条件安全”的无源选择规则**。本方法明确将不可观测的迁移假设收束为定理 4 中的**两条投影后验误差条件（式 18）**：即存在敏感性集合 $\Pi_{\mathcal G}$ 中的某个先验 $\pi^\star$，使校准后验 $p_i(\pi^\star)$ 与真实条件期望 $\eta_i=\Pr(Y_i=1\mid\mathcal F)$ 沿决策差 $d_{ij}$ 与中秩差 $r_{ij}$ 两个方向的投影偏差受 $\varepsilon$ 控制。该条件本身无法仅凭无标签数据自证，因此实验必须在事后解封时报告可观测的实测残差与失败边界。

### 2.3 相关工作定位与边界

- **图尺寸外推与读出**：`SizeShiftReg`（NeurIPS 2022）在源端引入图粗化正则缓解规模泛化，不涉及目标端无标签读出干预；`Local Structures`（ICML 2021）指出局部有根子树支持集变化会导致外推退化（据此我们在 §5.1 增设零额外参数的固定多跳 `JK` 对照 `ctrl_jk_fixed` 以检验高跳支持失效的竞争假设）。
- **图级 SFGDA / TTA**：`GALA`（TPAMI 2024，`luo-junyu/GALA/models/model.py`）与 `ASSESS`（ICML 2025，`YushengZhao/ASSESS/models/model.py`）均在投影头输出采用 L2 归一化，构成我们沿用单位球投影的架构先例；核查本地克隆仓库 `ASSESS/main.py:251-258` 可见其目标适应循环以 `target_test_loader` 准确率保存最优检查点，本仓库严格禁止此类目标早停。`USBD`（KDD 2026，见 [docs/baseline.md](../../../docs/baseline.md)）交付 $K=20$ 张带标签合成源图且官方代码缺划分与 `losses` 模块，其公开表格（`0→{1,2,3}` 与双向 6 方向）因协议与评测切分不同**仅作背景参考，绝不作同口径胜负宣称**。`Matcha`（ICLR 2025）与 `TSA`（AISTATS 2026）侧重节点级结构/跳数调整，与整图读出解耦互补。
- **选择性归一化、先验偏移与 TTA 风险控制**：选择性 BN 校准（如 `TTN`、通道选择性归一化）、似然先验偏移估计（如最大似然标签偏移估计）与 TTA 风险监控在通用视觉/统计领域均有先例。**本工作拟检验的清晰增量贡献**是：在图级 `K=0` 设定下，将**复制不变双路径图读出**与**面向离散敏感性先验集 $\Pi_{\mathcal G}$ 的成对决策–成对胜率（pair-win）保守下界选择**结合为单一无目标梯度框架，并用严格匹配对照与实测残差审计检验其真实有效域。

---

## 3. Method (`SFGDA-v2`: Scale-Decoupled GIN + P3-Gate)

### 3.1 统一尺度解耦骨干（Scale-Decoupled GIN）与训练协议

**输入与共享编码器**：严格沿用单源词表（含 1 个未见词 OOV 槽）+ 2 维规范度特征 $[\log(1+d_v),\, d_v/(1+d_v)]$（零数据集或规模分流），送入式 (0) 的 3 层共享 GIN 编码器（`hidden_dim=128`, `dropout=0.0`，无额外可学 $\epsilon$），得到 $H=\{h_v\}_{v\in V}\in\mathbb R^{n\times 128}$。所有空图（$n=0$）在数据校验阶段直接拒收；单节点或无边图（$2\times 0$ 边索引）合法支持。

在共享 $H$ 之上，构造两条读出参数与归一化缓冲完全隔离的二分类路径（多分类扩展见 §3.3 备注；下文均用显式二类输出权重 $W_{\text{cls}}\in\mathbb R^{2\times 128},\ b_{\text{cls}}\in\mathbb R^2$）：

1. **尺度不变子结构路径 $f_{\text{inv}}(G)\in\mathbb R^2$（仅逐图 `LayerNorm`，零 BatchNorm）**：
   $$
   r_{\text{mean}}(G)=\frac{1}{n}\sum_{v\in V} h_v,\qquad
   r_{\text{attn}}(G)=\sum_{v\in V}\alpha_v h_v,\quad
   \alpha_v=\frac{\exp(s_v-\max_u s_u)}{\sum_{u\in V}\exp(s_u-\max_{u'} s_{u'})},\quad s_v=\frac{a^\top h_v}{\sqrt{128}},
   $$
   $$
   r_{\max,j}(G)=\max_{v\in V} h_{v,j}\quad\text{（分段归约以 }-\infty\text{ 初始化，正确支持负值坐标）}.
   \tag{1}
   $$
   将 $r_{\text{cat}}(G)=[r_{\text{mean}},r_{\text{attn}},r_{\max}]\in\mathbb R^{384}$ 送入 2 层逐图投影头（`LayerNorm` 固定 $\epsilon_{\text{LN}}=10^{-5}$，L2 归一化固定截断下界 $\epsilon_N=10^{-12}$）：
   $$
   u_{\text{inv}}(G)=\frac{z_{\text{inv}}(G)}{\max(\|z_{\text{inv}}(G)\|_2,\epsilon_N)},\qquad
   z_{\text{inv}}(G)=W_{\text{inv},2}\,\mathrm{ReLU}\!\Big(\mathrm{LN}\big(W_{\text{inv},1}\, r_{\text{cat}}(G)+b_{\text{inv},1}\big)\Big)+b_{\text{inv},2},
   $$
   $$
   f_{\text{inv}}(G)=W_{\text{cls}}^{\text{inv}}\, u_{\text{inv}}(G)+b_{\text{cls}}^{\text{inv}}\in\mathbb R^2,\qquad
   m_{\text{inv}}(G)=f_{\text{inv},1}(G)-f_{\text{inv},0}(G).
   \tag{2}
   $$
   *注*：仅当 $\|z_{\text{inv}}\|_2\ge\epsilon_N$ 时 $u_{\text{inv}}\in\mathbb S^{127}$；零向量经截断后仍映射为零向量，不影响下方精确拷贝不变性。

2. **可校准广延计数路径 $f_{\text{ext}}(G;\mu,v)\in\mathbb R^2$（与 `v1.1` `plain_source_gin` 同构）**：
   $$
   S(G)=\sum_{v\in V} h_v,\qquad
   a(G)=W_{\text{ext},1} S(G)+b_{\text{ext},1},\qquad
   \tilde a(G;\mu,v)=\gamma\odot\frac{a(G)-\mu}{\sqrt{v+\epsilon_{\text{BN}}}}+\beta,
   $$
   $$
   u_{\text{ext}}(G;\mu,v)=\frac{W_{\text{ext},2}\,\mathrm{ReLU}(\tilde a(G;\mu,v))+b_{\text{ext},2}}{\max(\|W_{\text{ext},2}\,\mathrm{ReLU}(\tilde a(G;\mu,v))+b_{\text{ext},2}\|_2,\epsilon_N)},
   $$
   $$
   f_{\text{ext}}(G;\mu,v)=W_{\text{cls}}^{\text{ext}}\, u_{\text{ext}}(G;\mu,v)+b_{\text{cls}}^{\text{ext}}\in\mathbb R^2,\qquad
   m_{\text{ext}}(G;\mu,v)=f_{\text{ext},1}-f_{\text{ext},0}.
   \tag{3}
   $$

3. **源端双分支协同训练与确定性缓冲约定**：
   主输出为加性融合 $f_{\text{full}}(G)=f_{\text{inv}}(G)+f_{\text{ext}}(G)$（相应标量边际 $m_{\text{full}}=m_{\text{inv}}+m_{\text{ext}}$）。源端优化：
   $$
   \mathcal L_S = \frac{1}{|\mathcal S|}\sum_{(G,y)\in\mathcal S}\Big[
   \mathrm{CE}\big(f_{\text{inv}}(G)+f_{\text{ext}}(G),\,y\big)
   + \lambda_{\text{inv}}\,\mathrm{CE}\big(f_{\text{inv}}(G),\,y\big)
   + \lambda_{\text{ext}}\,\mathrm{CE}\big(f_{\text{ext}}(G),\,y\big)
   \Big],\quad \lambda_{\text{inv}}=\lambda_{\text{ext}}=0.5.
   \tag{4}
   $$
   （辅助监督激励两条路径各自保持判别力，但并不在数学上禁止两路径输出高度相关或冗余，因此 §5.2 强制报告双分支独立精度、相关性与互斥正确率。）
   - **锁定训练与 BN 缓冲协议**：Adam（`lr=1e-3, wd=1e-12, batch_size=32, max_epochs=100`）；若源训练最后余下 1 张图则丢弃该 singleton 批次（`drop_last=True` 仅当 `len % 32 == 1`，避免 `BatchNorm1d` 单样本方差为 0）；训练期全部 BN 用默认动量 `0.1` 更新，验证期全程 `eval()`；在源内固定种子 90%/10% 切分上按验证 `f_full` 准确率最大化选 epoch $E^\star$（平局取更小验证 CE，再平局取更小 epoch）；全源重训 $E^\star$ 轮后**执行一次确定性全源前向（冻结节点 BN 缓冲，仅以双精度重算广延头图级总体矩 $(\mu_S, v_S)$ 写入 `Graph-BN` 缓冲）**，使源参考矩 $(\mu_S,v_S)$ 与目标总体矩 $(\widehat\mu_T,\widehat v_T)$ 口径严格对齐（所有新训练模型与匹配对照共用同一缓冲约定；历史锚点 `ref_plain_gin` / `ref_frozen_joint` 严格复现其已审原定义）。
   - **精确有效参数量披露**（设输入宽度为 $F$，不含 BN 统计缓冲）：共享编码器 $128F+83,456$；广延路径 $33,538$（`ref_plain_gin` 有效决策参数合计 $128F+116,994$）；新增不变路径精确为 $128+(384+1)\times 128+256+129\times 128+258 = \mathbf{66,434}$；`v2` 有效总参数为 $128F+183,428$。为排除“额外 66,434 参数 / 双头集成”混淆，§5.1 强制配齐**完全等参的双 `sum` 头对照**：`ctrl_sum2_bn_matched` 保留共享编码器与原广延头，第二 `sum` 头精确定义为 `Linear(128,256,bias=False) → BatchNorm1d(256,affine=True) → ReLU → Linear(256,128,bias=True) → F.normalize(eps=1e-12) → Linear(128,2,bias=True)`（精确 $32,768+512+32,896+258=\mathbf{66,434}$ 有效参数，全源重训后按相同双精度总体矩规则同时校准两个 BN 头缓冲）；`ctrl_sum2_ln_matched` 将第二头的 `BatchNorm1d(256)` 替换为 `LayerNorm(256,elementwise_affine=True)`（同样精确 $66,434$ 有效参数，仅校准原广延头 BN 缓冲）。

**定理 1（局部拷贝不变性与背景稀释上界）**。*给定有限输入、非空图 $G=(V,E,X)$、正整数 $k\ge 1$，记 $G^{\oplus k}$ 为 $k$ 个互不连通的 $G$ 拷贝归属同一张图的并图；设节点输入特征为局部拷贝等变（固定词表 + 节点度特征，不含图全局统计量），编码器处于确定性 `eval()` 模式且全部节点级 BN 缓冲固定，采用 $-\infty$ 初始化的极大值归约、$\epsilon_{\text{LN}}>0$ 与归一化截断 $\epsilon_N>0$。*
1. *（精确拷贝不变性，实数域精确成立）对任意 $k\ge 1$，有 $f_{\text{inv}}(G^{\oplus k}) \equiv f_{\text{inv}}(G)$。*
2. *（不连通背景稀释上界）设非空子图 $M$（$n_M$ 节点）与非空背景 $B$（$n_B$ 节点）构成并图 $G=M\cup B$，二者无跨边界边（故 $M$ 与 $B$ 内每个节点的 $h_v$ 与各自孤立编码完全一致）。若注意力分数满足间隔 $\max_{b\in B} s_b \le \min_{m\in M} s_m - \delta$（$\delta>0$），记 $D_{MB}=\max_{b\in B, m\in M}\|h_b-h_m\|_2$，则：*
   - *原始均值池化偏差恒满足 $r_{\text{mean}}(G)-r_{\text{mean}}(M)=\frac{n_B}{n_M+n_B}\big(r_{\text{mean}}(B)-r_{\text{mean}}(M)\big)$；*
   - *注意力池化满足在**分数间隔 $\delta$ 上指数衰减**的上界：*
     $$
     \big\|r_{\text{attn}}(G)-r_{\text{attn}}(M)\big\|_2 \le \frac{n_B e^{-\delta}}{n_M + n_B e^{-\delta}}\,D_{MB};
     \tag{5}
     $$
     *（注意：对固定 $\delta$，当 $n_B\to\infty$ 时该上界仍趋于 $D_{MB}$；使背景权重不超过 $t\in(0,1)$ 的一个**充分条件**是间隔满足 $\delta\ge\log\!\big(\frac{n_B}{n_M}\frac{1-t}{t}\big)$。）*
   - *极大值池化在第 $j$ 坐标的偏差（相对孤立 $M$ 的极大值）精确等于 $\big(\max_{b\in B} h_{b,j} - \max_{m\in M} h_{m,j}\big)_+$，故在所有满足 $\max_{m\in M} h_{m,j}\ge \max_{b\in B} h_{b,j}$ 的坐标上（无论正负号）偏差严格为零。*
3. *（连通边界推广）若 $M$ 与 $B$ 存在跨边界边，记 $r_{\text{attn},M}^G$ 为 $M$ 节点在整图 $G$ 编码后的注意力池化、$r_{\text{attn}}^M$ 为孤立子图 $M$ 的注意力池化；当图内编码满足 $\delta$ 间隔时，*
   $$
   \big\|r_{\text{attn}}(G)-r_{\text{attn}}^M\big\|_2 \le \frac{n_B e^{-\delta}}{n_M+n_B e^{-\delta}}\,D_{MB}^G + \big\|r_{\text{attn},M}^G - r_{\text{attn}}^M\big\|_2,
   \tag{5b}
   $$
   *其中第二项刻画跨边界消息传递与端点度数变化引起的边界扰动（在一般图上不受本定理控制）。*

**证明**。（1）对层数 $\ell=0,1,2$ 归纳：$G^{\oplus k}$ 中每个拷贝内任一节点的输入属性、度数及邻居多重集均与 $G$ 中对应节点完全一致，无跨拷贝边，故确定性式 (0) 输出精确 $k$ 份相同的节点嵌入集合（含孤立点与无边图）。在式 (1) 中，$r_{\text{mean}}$ 分子分母同乘 $k$ 消去，$r_{\text{attn}}$ 每副本权重精确缩为 $\alpha_v/k$ 且同副本和不变，$r_{\max}$ 对重复元素不变（支持任意实数符号）；式 (2) 仅依赖单图向量，故 $f_{\text{inv}}(G^{\oplus k})\equiv f_{\text{inv}}(G)$。（2）记 $s_*=\min_{m\in M} s_m$，则 $Z_B=\sum_{b\in B}e^{s_b}\le n_B e^{s_*-\delta}$，$Z_M=\sum_{m\in M}e^{s_m}\ge n_M e^{s_*}$，故 $Z_B/Z_M\le (n_B/n_M)e^{-\delta}$。由 $t\mapsto t/(1+t)$ 单调增得背景总权 $\beta_B=\frac{Z_B}{Z_M+Z_B}\le\frac{n_B e^{-\delta}}{n_M+n_B e^{-\delta}}$。将组内归一化权重记为 $q_b,q_m$，则 $r_{\text{attn}}(G)-r_{\text{attn}}(M)=\beta_B\sum_{b,m}q_b q_m(h_b-h_m)$，取范数并由三角不等式得式 (5)。极大值表达式由 $\max(\max_M,\max_B)-\max_M=(\max_B-\max_M)_+$ 直接成立。（3）在式 (5) 上加减 $r_{\text{attn},M}^G$ 并用三角不等式即得式 (5b)。$\square$

---

### 3.2 图级矩分解定理与四臂单前向候选集

给定单批无标签目标图 $\mathcal D_T=\{G_1,\dots,G_n\}$（$n\ge 1$），冻结全部节点级 GIN 卷积与节点级 `BatchNorm1d`，仅执行一次共享编码器前向得到每张图的 $f_{\text{inv}}(G_i)$ 与广延预激活 $a_i=W_{\text{ext},1}S(G_i)+b_{\text{ext},1}$。以双精度按总体方差（除数 $n$）计算全批经验图级矩：
$$
\widehat\mu_T = \frac{1}{n}\sum_{i=1}^n a_i,\qquad
\widehat v_T = \frac{1}{n}\sum_{i=1}^n (a_i - \widehat\mu_T)^{\odot 2}.
\tag{6}
$$
*(若对源域或目标域在给定同一固定编码器下计算总体矩，记总体量为 $(\mu_D,\Sigma_D)$，并区分于经验批矩 $(\widehat\mu_T,\widehat v_T)$ 与 BN 缓冲 $(\mu_S^{\text{BN}},v_S^{\text{BN}})$；按 §3.1 缓冲约定，交付模型的源图级缓冲精确等于源全批经验矩 $(\widehat\mu_S,\widehat v_S)$。)*

**定理 2（图级二阶矩的协变量–先验精确分解）**。*在固定编码器下，设源、目标域均包含两类样本（$\pi_S,\pi_T\in(0,1)$）且具有有限二阶矩，记类条件均值与协方差为 $\mu_{D,c}=\mathbb E_D[a\mid Y=c]$、$\Sigma_{D,c}=\operatorname{Cov}_D(a\mid Y=c)$，协变量均值差 $\Delta\mu_c=\mu_{T,c}-\mu_{S,c}$。则对总体矩（或两类均非空、统一用总体除数的同批经验矩）精确成立：*
$$
\mu_T - \mu_S = \underbrace{(1-\pi_S)\Delta\mu_0 + \pi_S\Delta\mu_1}_{\text{固定源先验加权的条件均值漂移}} + \underbrace{(\pi_T - \pi_S)(\mu_{T,1} - \mu_{T,0})}_{\text{沿目标类间方向的先验偏移项}},
\tag{7}
$$
$$
\Sigma_T = (1-\pi_T)\Sigma_{T,0} + \pi_T\Sigma_{T,1} + \pi_T(1-\pi_T)(\mu_{T,1}-\mu_{T,0})(\mu_{T,1}-\mu_{T,0})^\top,
\tag{8}
$$
*且对角方差向量满足 $v_T=\operatorname{diag}(\Sigma_T)$。*

**证明**。将 $\mu_D=\mu_{D,0}+\pi_D(\mu_{D,1}-\mu_{D,0})$ 代入式 (7) 右端并加减源权目标混合均值 $(1-\pi_S)\mu_{T,0}+\pi_S\mu_{T,1}$ 即得恒等式 (7)。对式 (8)，两类条件均值相对 $\mu_T$ 的偏离分别为 $-\pi_T\Delta$ 与 $(1-\pi_T)\Delta$（$\Delta=\mu_{T,1}-\mu_{T,0}$），加权外积和为 $(1-\pi_T)\pi_T^2\Delta\Delta^\top+\pi_T(1-\pi_T)^2\Delta\Delta^\top=\pi_T(1-\pi_T)\Delta\Delta^\top$，与类内协方差之和即由全协方差公式证毕。$\square$

**机理假设 2.1（均值替换 vs 方差替换的非对称行为——严格标为可证伪假设而非定理）**：
- **均值替换的风险**：用 $\widehat\mu_T$ 覆盖 $\mu_S$ 会在 BN 分子中显式减去 $(\pi_T-\pi_S)(\mu_{T,1}-\mu_{T,0})$，在强类先验偏移（如 `0→1`）下易引入决策阈值漂移；
- **方差替换的精确性质与边界**：仅用 $\widehat v_T$ 覆盖 $v_S$（保留 $\mu_S$）去除了分子的显式重中心化，但**并非对类先验偏移完全免疫**——记 $v(\pi)=(1-\pi)v_0+\pi v_1+\pi(1-\pi)\Delta^2$，单通道前激活对 $\pi$ 的导数为
  $$
  \partial_\pi \tilde a_{\text{var}} = -\frac{\gamma(a-\mu_S)\,v'(\pi)}{2\big(v(\pi)+\epsilon_{\text{BN}}\big)^{3/2}},\qquad v'(\pi)=v_1-v_0+(1-2\pi)\Delta^2,
  $$
  且当 $\gamma\neq 0$ 且 $\beta\neq 0$ 时过零点 $a=\mu_S-\beta\sqrt{v_T+\epsilon_{\text{BN}}}/\gamma$ 仍会随 $v_T$ 移动（例如类 0 取 $\{-0.5,0.5\}$、类 1 取 $\{1.5,2.5\}$，$\pi$ 从 `0.50` 移至 `0.25` 时 $v_S=1.25\to v_T=1.0$，在 $a=1.5,\gamma=1,\beta=-0.47,\epsilon=10^{-5}$ 处前激活从 `-0.0228` 翻转为 `+0.0300`）。同样，在精确缩放 $a_T=\kappa(a_S-b_1)+b_1$ 下条件均值改变量为 $(\kappa-1)(\mu_S-b_1)$ 而方差缩放 $\kappa^2$。因此，我们**不宣称方差替换无条件优于均值替换**，而是把四条读出臂一并纳入候选集合，由无标签风险选择器裁决：
$$
\begin{aligned}
a_0\text{（冻结全量）}:\quad & m_{i,0} = m_{\text{inv}}(G_i) + m_{\text{ext}}(G_i;\widehat\mu_S,\widehat v_S),\\
a_{\text{inv}}\text{（纯不变路径）}:\quad & m_{i,\text{inv}} = m_{\text{inv}}(G_i),\\
a_{\text{var}}\text{（广延方差校准）}:\quad & m_{i,\text{var}} = m_{\text{inv}}(G_i) + m_{\text{ext}}(G_i;\widehat\mu_S,\widehat v_T),\\
a_{\text{both}}\text{（广延双矩校准）}:\quad & m_{i,\text{both}} = m_{\text{inv}}(G_i) + m_{\text{ext}}(G_i;\widehat\mu_T,\widehat v_T).
\end{aligned}
\tag{9}
$$
实现上仅需一次共享编码器前向 + 一次不变头前向 + 三次广延后缀前向（不覆写模型缓冲，单任务结束后状态彻底重置；若任一输出出现非有限值则直接报错中止，禁止静默降级）。

---

### 3.3 先验感知的成对决策–成对胜率安全选择（P3-Gate）

#### 第一步：源内留群分歧拟合响应分数 $h(z)$（100% 仅限源域提供方内部）

在单源域 $\mathcal S$ 内部，分别按节点数与规范无向边数做稳定排序（平局仅按无标签规范图 ID 破平，绝不接触标签）并按尽量等长切分为 3 个互斥群（共 2 组 × 3 折 = 6 次临时训练）。每折在其余两群上用各自折内词表与内部 90%/10% 切分训练临时模型（直接复用该临时验证最优检查点并按 §3.1 重算两群图级源矩，**每任务固定 8 次神经训练**：6 次临时折 + 1 次全源选 epoch + 1 次全源重训，完整披露预算）。在留出的第 3 群上隐藏标签按式 (6)、(9) 算出四臂边际，构造 8 维响应特征：
$$
z_i = \big(m_{i,0},\ m_{i,\text{inv}}-m_{i,0},\ m_{i,\text{var}}-m_{i,0},\ m_{i,\text{both}}-m_{i,\text{var}},\ |m_{i,0}|,\ |m_{i,\text{inv}}|,\ |m_{i,\text{var}}|,\ |m_{i,\text{both}}|\big)\in\mathbb R^8.
\tag{10}
$$
*(注：$|m|$ 项允许正负两侧不对等斜率，但也可能引入非对称置信偏置；故 §5.1 增设仅用前 4 维有符号特征的诊断对照 `ctrl_p3_signed_only`。)*

汇集全部 6 折折外样本（共 $2|\mathcal S|$ 条记录，每张源图在节点/边两组各出现一次，等权计入堆叠样本数 $N_1, N_0$），用类平衡加权逻辑损失 + L2 岭正则（$\lambda_h=0.01$，截距 $c$ 不惩罚）以确定性 L-BFGS（双精度稳定 `softplus`，容差 `1e-10`）拟合 $h(z)=\theta^\top z + c$：
$$
(\widehat\theta,\widehat c)=\arg\min_{\theta\in\mathbb R^8,\,c\in\mathbb R}\;\frac{1}{2}\left[
\frac{1}{N_1}\sum_{y_i=1}\log\!\big(1+e^{-h(z_i)}\big)
+\frac{1}{N_0}\sum_{y_i=0}\log\!\big(1+e^{h(z_i)}\big)
\right] + \frac{\lambda_h}{2}\|\theta\|_2^2.
\tag{11}
$$
- **精确优化与统计性质（修正边界）**：
  1. 在两类均非空且输入有限时，式 (11) 的 Hessian $\sum_i w_i\sigma_i(1-\sigma_i)x_i x_i^\top + \lambda_h\operatorname{diag}(I_8,0)$ 在有限参数处严格正定且目标函数强制增长（coercive），因而**严格凸且存在唯一有限全局极小点**（注意：截距方向曲率随 $|c|\to\infty$ 趋于 0，故并非全局强凸）。
  2. 在无正则、无参数限制的总体平衡分布下，类平衡逻辑损失的贝叶斯最优解精确等于对数似然比 $\log\frac{p_S(z\mid 1)}{p_S(z\mid 0)}$；但在有限样本、线性族限制与 $\lambda_h=0.01$ 收缩下（且 6 折临时模型与最终全源模型存在响应差异），$(\widehat\theta,\widehat c)$ 只是**正则化工作对数似然比估计**，并不自动保证等于目标域真实条件后验。
- **最小权限交付白名单与唯一失败策略（对齐 `docs/source_free_protocol.md`）**：主方法交付包仅白名单登记最终冻结模型张量、BN 缓冲、`input_spec`、配置哈希与上述 **9 个已声明辅助头参数 $(\widehat\theta,\widehat c)$**；每个限制对照（如 `ref_plain_p3`、`ctrl_p3_m0_only`、`ctrl_p3_signed_only`）均使用各自独立的最小权限交付包，绝不把多余头部塞入无关对照。**唯一失败策略**：若源端任一类缺失、L-BFGS 不收敛或输出非有限值，则直接抛出异常中止训练（严禁静默置零继续运行）；若优化正常收敛且恰得到全零斜率 $\widehat\theta=0$，则作为合法全零头交付，目标端由端点规则确定性回退至 $a_0$。

#### 第二步：目标先验敏感性集合 $\Pi_{\mathcal G}$（严格凹复合剖面分数）

在无标签目标批 $\mathcal D_T$ 上计算有限实数 $h_i=\widehat\theta^\top z_i+\widehat c$（若出现非有限值直接报错中止）。定义复合剖面目标（因共享 $(\widehat\mu_T,\widehat v_T)$ 使 $z_i$ 批内弱相关，本项明确称为**插件复合剖面分数**而非精确联合对数似然）：
$$
\ell(\pi)=
\begin{cases}
0, & \pi=0,\\
\sum_{i=1}^n h_i, & \pi=1,\\
\sum_{i=1}^n \mathrm{logaddexp}\big(\log(1-\pi),\ \log\pi + h_i\big), & \pi\in(0,1).
\end{cases}
\tag{12}
$$
*(该分段公式彻底消除浮点在 $h_i=\pm 1000$ 与端点 $\pi\in\{0,1\}$ 处的下溢/溢出，并规定按图 ID 升序固定累加次序。)*

**命题 3（复合剖面分数严格凹性与区间连通性）**。*设全部 $h_i\in\mathbb R$ 有限。只要至少存在一个 $h_i\neq 0$，则 $\ell(\pi)$ 在 $[0,1]$ 上连续、在 $(0,1)$ 内无穷次可微且严格凹（$\ell''(\pi)=-\sum_i\frac{(e^{h_i}-1)^2}{(1+\pi(e^{h_i}-1))^2}<0$），端点单侧导数有限，故存在唯一极大点 $\widehat\pi\in[0,1]$，且对任意 $\tau_\Pi>0$，连续超水平集 $\{\pi\in[0,1]:\ell(\widehat\pi)-\ell(\pi)\le\tau_\Pi\}$ 为单一闭区间。若全部 $h_i=0$，则 $\ell(\pi)\equiv 0$ 恒平。* $\square$

**统一采用单一可计算离散集合 $\Pi_{\mathcal G}$（消除连续/网格口径混用）**：锁定确定性先验网格 $\mathcal G=\{0,0.001,\dots,1.000\}$（1001 点）与阈值 $\tau_\Pi=2.0$，令 $\ell_{\max}=\max_{\pi\in\mathcal G}\ell(\pi)$，定义离散敏感性集合：
$$
\Pi_{\mathcal G} = \big\{\pi\in\mathcal G : \ell_{\max} - \ell(\pi) \le 2.0\big\}.
\tag{13}
$$
若 $0\in\Pi_{\mathcal G}$ 或 $1\in\Pi_{\mathcal G}$（含全零头与极平坦剖面），作为保守操作规则直接安全拒收全部干预并精确输出原冻结臂 $a_0$（与 `ctrl_p3_fixed_prior` 的覆盖规则在 §5.1 显式区分）。对每个内点 $\pi\in\Pi_{\mathcal G}\subset(0,1)$，以数值稳定 sigmoid 计算工作后验 $p_i(\pi)=\sigma\!\big(h_i+\log\tfrac{\pi}{1-\pi}\big)$；在边界端点处按精确极限定义为 $p_i(0)\equiv 0.0,\ p_i(1)\equiv 1.0$。
$$
p_i(\pi)=\begin{cases}0.0,&\pi=0,\\ \sigma\!\big(h_i+\log\tfrac{\pi}{1-\pi}\big),&\pi\in(0,1),\\ 1.0,&\pi=1.\end{cases}
\tag{14}
$$
*(若需用于 `ctrl_p3_direct_h`，定义网格极大点 $\widehat\pi_{\mathcal G}=\min\arg\max_{\pi\in\mathcal G}\ell(\pi)$，取平局最小索引；若 $0\in\Pi_{\mathcal G}$ 或 $1\in\Pi_{\mathcal G}$ 则同样回退至 $a_0$。)*

#### 第三步：精确有限样本决策/成对胜率恒等式与条件保守下界

对每张图 $i$ 与候选臂 $j\in\{\text{inv},\text{var},\text{both}\}$ 相对冻结基线 $a_0$，使用**原始未过 sigmoid 的封存边际 $m_{ij}$** 定义硬决策差（阈值 $0$ 含等号，与评分器完全一致）与平局计半中秩差：
$$
d_{ij}=\mathbf 1[m_{ij}\ge 0]-\mathbf 1[m_{i,0}\ge 0]\in\{-1,0,+1\},\qquad
K(u,v)=\mathbf 1[u>v]+\tfrac{1}{2}\mathbf 1[u=v],
$$
$$
R_{ij}=\frac{1}{n}\sum_{k=1}^n K(m_{ij},m_{kj})\in\Big[\frac{1}{2n},\,1-\frac{1}{2n}\Big],\qquad
r_{ij}=R_{ij}-R_{i,0}\in[-1,1].
\tag{15}
$$
对任意二元标签向量 $y\in\{0,1\}^n$（含全 0 或全 1 单类批次！），定义**全局成对胜率增量（unnormalized pairwise win-rate difference）**：
$$
U_j(y)=\sum_{i=1}^n\sum_{k=1}^n y_i(1-y_k)K(m_{ij},m_{kj}),\qquad
Q_j(y)=\frac{U_j(y)-U_0(y)}{n^2}.
\tag{16}
$$
注意：$Q_j(y)$ 对**任意** $y\in\{0,1\}^n$ 均有明确定义（当批次全为单类时 $U_j=U_0=Q_j=0$，绝不把未定义的 AUC 乘以 0）；仅当正负两类均存在（$n_1 n_0 > 0$，即 $0<\bar y<1$）时，精确满足 $Q_j(y) = \bar y(1-\bar y)\,\Delta\mathrm{AUC}_j(y)$。

**定理 4（精确有限样本 $\Delta\mathrm{Acc}$ / $Q_j$ 恒等式与网格条件保守下界）**。*设 $n\ge 1$，所有分数有限。*
1. *（逐样本精确有限样本恒等式）对任意 $y\in\{0,1\}^n$（含任意平局、$n=1$ 及单类批次）恒有 $\sum_{i=1}^n r_{ij}=0$，且：*
   $$
   \Delta\mathrm{Acc}_j(y) \triangleq \mathrm{Acc}(m_{\cdot j},y)-\mathrm{Acc}(m_{\cdot 0},y) = \frac{1}{n}\sum_{i=1}^n (2y_i-1)\,d_{ij},
   \tag{17}
   $$
   $$
   Q_j(y) = \frac{1}{n}\sum_{i=1}^n y_i\,r_{ij},
   \tag{18}
   $$
   *且当 $0<\bar y<1$ 时，$Q_j(y)=\bar y(1-\bar y)\big[\mathrm{AUC}(m_{\cdot j},y)-\mathrm{AUC}(m_{\cdot 0},y)\big]$。*
2. *（条件期望保守下界）令 $\mathcal F$ 包含已交付模型、确定性配置、完整无标签目标批及其固定次序（故 $d_{ij}, r_{ij}, \Pi_{\mathcal G}, p_i(\pi)$ 及所选臂均 $\mathcal F$-可测），记真实条件概率 $\eta_i=\Pr(Y_i=1\mid\mathcal F)$。若对所考察的臂 $j$（对数据驱动切换须对所选臂几乎必然成立，或对全部可选臂同时成立）存在离散网格见证先验 $\pi^\star\in\Pi_{\mathcal G}$ 满足：*
   $$
   \left|\frac{1}{n}\sum_{i=1}^n\big(\eta_i-p_i(\pi^\star)\big)d_{ij}\right| \le \varepsilon\,\frac{1}{n}\sum_{i=1}^n |d_{ij}|,\qquad
   \left|\frac{1}{n}\sum_{i=1}^n\big(\eta_i-p_i(\pi^\star)\big)r_{ij}\right| \le \varepsilon\,\frac{1}{n}\sum_{i=1}^n |r_{ij}|,
   \tag{19}
   $$
   *（无需条件独立假设；特别地，$\max_i|\eta_i-p_i(\pi^\star)|\le\varepsilon$ 是式 (19) 的充分条件），则：*
   $$
   \mathbb E\big[\Delta\mathrm{Acc}_j(Y)\mid\mathcal F\big] \ge L_j^{\text{Acc}} \triangleq \min_{\pi\in\Pi_{\mathcal G}}\frac{1}{n}\sum_{i=1}^n (2p_i(\pi)-1)\,d_{ij} - 2\varepsilon\,\frac{1}{n}\sum_{i=1}^n |d_{ij}|,
   \tag{20}
   $$
   $$
   \mathbb E\big[Q_j(Y)\mid\mathcal F\big] \ge L_j^{\text{pair}} \triangleq \min_{\pi\in\Pi_{\mathcal G}}\frac{1}{n}\sum_{i=1}^n p_i(\pi)\,r_{ij} - \varepsilon\,\frac{1}{n}\sum_{i=1}^n |r_{ij}|.
   \tag{21}
   $$

**证明**。（1）式 (17)：单图预测正确指示量为 $1-y_i+(2y_i-1)\hat y_i$，两臂相减消去 $1-y_i$ 后求平均即证。式 (18)：由 $K(u,v)+K(v,u)\equiv 1$ 与 $K(u,u)=\frac{1}{2}$，全集求和 $\sum_{i,k}K(m_{ij},m_{kj})=n\cdot\frac{1}{2}+\binom{n}{2}\cdot 1=\frac{n^2}{2}$，故 $\sum_i R_{ij}=\frac{n}{2}$、$\sum_i r_{ij}=0$。仅对正类求和得
$$
n\sum_{i=1}^n y_i R_{ij} = \sum_{i:y_i=1}\sum_{k:y_k=0} K(m_{ij},m_{kj}) + \sum_{i:y_i=1}\sum_{k:y_k=1} K(m_{ij},m_{kj}) = U_j(y) + \frac{n_1^2}{2},
$$
其中正类内部和 $\frac{n_1}{2}+\binom{n_1}{2}=\frac{n_1^2}{2}$ 与分数 $m$ 完全无关；两臂相减除以 $n^2$ 即得式 (18)（该推导同时覆盖全平局、$n=1$ 及 $n_1\in\{0,n\}$）。（2）因 $d_{ij},r_{ij}$ 均 $\mathcal F$-可测，对式 (17)–(18) 取关于 $\mathcal F$ 的条件期望得 $\frac{1}{n}(2\eta-1)^\top d_j$ 与 $\frac{1}{n}\eta^\top r_j$；代入 $\eta=p(\pi^\star)+e$，由式 (19) 与 $\pi^\star\in\Pi_{\mathcal G}$ 直接得式 (20)–(21)（且 $2\varepsilon$ 与 $\varepsilon$ 因子在单线性型上可紧达）。$\square$

**关键理论边界与反例声明（为什么绝不能把 $L_j^{\text{pair}}>0$ 偷换为“期望 ROC-AUC 必增”！）**：
1. **20 图精确反例（直接证伪无条件 $\mathbb E[\Delta\mathrm{AUC}\mid\mathcal F]>0$ 推论）**：固定观测，$n=20$，令精确条件后验 $\eta=(0.65,0.35,0.825^{\times 9},0.175^{\times 9})$、$h_i=m_{i,\text{inv}}=\mathrm{logit}(\eta_i)$（满足式 10），基线 $a_0$ 仅交换前两图分数，其余臂等于 $a_0$。构造如下合法相关标签分布（每实现均含正负两类，边缘期望精确等于 $\eta$）：概率 `0.650` 取正类 $\{1,3,\dots,11\}$（$\Delta\mathrm{AUC}=+1/100$）；概率 `0.175` 取正类 $\{2\}$（$\Delta\mathrm{AUC}=-1/19$）；概率 `0.175` 取正类 $\{2,\dots,20\}$（$\Delta\mathrm{AUC}=-1/19$）。此时在 $\pi^\star=0.5\in\Pi_{\mathcal G}=[0.160,0.840]$ 处式 (19) 误差**严格为零**，且双下界均严格为正（$L^{\text{Acc}}=+0.00683>0,\ L^{\text{pair}}=+0.000171>0$，$\mathbb E[Q\mid\mathcal F]=+0.00075>0$），但真实条件期望 ROC-AUC 却**下降 `-1.19` 个百分点**（$0.65/100 - 0.35/19 = -0.01192$）！
2. **精确规范范围**：因此定理 4 仅证明**条件期望准确率增量 $\mathbb E[\Delta\mathrm{Acc}_j\mid\mathcal F]$ 与条件期望成对胜率增量 $\mathbb E[Q_j\mid\mathcal F]$ 的保守下界**。若要进一步约束归一化 $\mathbb E[\Delta\mathrm{AUC}_j\mid\mathcal F]$（当两类几乎必然均出现且令 $W=\bar Y(1-\bar Y)$），由 $|\Delta\mathrm{AUC}_j|\le 1$ 需额外付出分母波动代价：对任意条件固定常数 $w_0>0$，
   $$
   \mathbb E\big[\Delta\mathrm{AUC}_j\mid\mathcal F\big] \ge \frac{L_j^{\text{pair}} - \mathbb E\big[|W - w_0|\mid\mathcal F\big]}{w_0}.
   \tag{22}
   $$
   本文不宣称无条件归一化 AUC 保证，归一化 ROC-AUC 提升交由实证主表与门槛严格检验。
3. **有效触发几何门限与结构空对照提示**：因 $d_j=0$ 或 $r_j=0$ 必令对应下界为 0，故纯阈值平移或严格保序缩放绝不会被本规则选中；在 $\varepsilon=0.05$ 下，触发切换要求最坏先验下差异集上新选标签的平均后验超过 `0.55`、正秩移动组与负秩移动组加权后验差超过 `0.10`。此外，若辅助后验 $p_i(\pi)$ 关于 $m_{i,0}$ 单调非减（例如 `ctrl_p3_m0_only` 在 $\theta_1\ge|\theta_2|$ 时），由排序不等式恒有 $\sum_i p_i r_{ij}\le 0$，因而必然永不触发（属于结构空对照，须与 `ctrl_p3_signed_only` 配套解读）。
4. **多分类备注**：$C>2$ 时式 (17) 推广为 one-hot 准确率差，式 (18) 推广为 One-vs-Rest 类先验加权成对胜率平均 $\frac{1}{C}\sum_c Q_{j,c}(y)$（区别于普通等权宏平均 ROC-AUC）；多分类先验剖面留作后续工作，不在本二分类定理覆盖内。

#### 第四步：确定性全局臂选择规则

锁定预设容差 $\varepsilon=0.05$ 与数值防抖阈值 `1e-12`。仅在同时满足 $L_j^{\text{Acc}} > 10^{-12}$ 且 $L_j^{\text{pair}} > 10^{-12}$ 的臂 $j\in\{\text{inv},\text{var},\text{both}\}$ 中，按字典序最大化 $(L_j^{\text{Acc}},\, L_j^{\text{pair}})$ 选取单一全局臂 $j^\star$（精确平局偏好 `inv > var > both`，标注为人为保守偏好而非风险排序证明）；否则精确复制并输出原冻结臂 $a_0$。输出用于 ROC-AUC 的原始边际为 $m_{i,j^\star}$（禁止先过 sigmoid 再算 AUC，防止浮点饱和平局），用于 Acc 的硬决策为 $\mathbf 1[m_{i,j^\star}\ge 0]$，NLL 采用稳定 logit 公式计算。

---

## 4. 可证伪的合成机制测试与 SOP 隔离负测试（实跑前必过）

明确区分**确定性数学断言**（零容差/机器精度）与**固定随机生成器的统计压力测试**（锁定种子、样本量与数值门槛）：

1. **拷贝不变性与稀释测试（定理 1）**：测试 $k\in\{1,2,4\}$、单节点、孤立点、无边图（$2\times 0$）、全负坐标（验证 $-\infty$ 初始化 max）、平局分数、`LayerNorm` 零方差与零向量截断下 $f_{\text{inv}}(G^{\oplus k})=f_{\text{inv}}(G)$（误差 $<10^{-6}$）；验证式 (5) 不等式（含等号紧达情形）与连通桥接图式 (5b) 的第二项非零性；同时构造一个发生漂移的广延头算例与一个 $C=0,b_2=0$ 的齐次无漂移对照算例。
2. **矩分解与方差翻转反例（定理 2 与假设 2.1）**：用确定性原子分布验证式 (7)–(8) 精确成立（$<10^{-12}$）；复现 §3.2 的 $a=1.5,\beta=-0.47$ 方差替换 ReLU 翻转算例与不等方差算例，防止实现代码隐含错误单调假设。
3. **精确有限样本恒等式、边界与 20 图反例（命题 3 与定理 4）**：穷举 $1\le n\le 4$ 含平局与单类批次的 $Q_j$、$\Delta\mathrm{Acc}_j$ 与 $\sum r_{ij}=0$ 精确性；测试 $\pm 1000$ 极值、全零头、单符号、近平坦与端点 $\pi\in\{0,1\}$ 剖面；**显式编码并验证 §3.3 的 20 图精确反例**（$L^{\text{Acc}}>0, L^{\text{pair}}>0$ 但 $\mathbb E[\Delta\mathrm{AUC}]=-1.19\%$）及式 (20)–(21) 紧达边界。
4. **先验重加权与外推压力测试**：锁定 $n=200$、固定种子 `0..19`、真实条件分布为高斯双峰（类 0 均值 `-1`，类 1 均值 `+1`，标准差 `1.0`）叠加 $\pi_T\in\{0.25, 0.33, 0.50, 0.67, 0.75\}$ 与 $1.5\times \to 4\times$ 缩放扰动，同时验证：（a）显著有益臂被选中；（b）先验诱导有害臂被拒收；（c）有益但幅度小于 $\varepsilon$ 惩罚的保守拒收；（d）外推偏移下失败模式与拒绝原因完整记录。
5. **零偏移空检验**：相同臂下精确回退率 `100%`；固定同分布非相同臂生成器（$n=200$，20 个独立固定种子批次 `0..19`）下，回退率须 $\ge 80\%$ 且平均准确率下降 $\le 0.10$ 个百分点（并报告最坏单批尾损失）。
6. **对抗双世界反转反例（命题 0）**：固定同一模型包与无标签批，在 §2.2 构造的两个对齐世界上验证选择器输出完全相同、两世界遗憾和精确等于 $p_j$，并验证在人为过自信错误干预下实测投影残差显式超过 $\varepsilon$。
7. **SOP 安全与隔离负测试（必需）**：Landlock 禁读目标 `.txt` 与非授权源分片、交付包额外字段拒收、隐藏目标标签扰动不变性、标签编码置换检验、统一预处理/参数检查、跨任务状态/缓存/RNG 清零、非有限值中止及独立评分者逐字节复算 `rescored=True`。

---

## 5. 消融实验矩阵、可观测诊断与锁定决策表

### 5.1 完整消融与因果对照矩阵（19 项，同 5 种子、同划分、严格 `K=0`、无目标早停）

| 分组 | 变体键 | 源训练 / 有效参数 | 目标适配 / 选择器（各自独立最小权限包） | 隔离验证的唯一科学问题 |
|---|---|---|---|---|
| **历史与路线 A 锚点** | `ref_plain_gin` | v1.1 原 `plain`（$128F+116,994$） | 冻结不动（复现并核对历史基线） | 强原单头源基线锚点 |
| | `ref_frozen_joint` | v1.1 原 `d=4` 联合源训（$M=I$） | 冻结不动（零 TT-BN，全重新复算） | 隐藏最强历史源基线锚点 |
| | `ref_plain_p3`（纯路线 A） | 共用 `ref_plain_gin` 检查点 | 6+1 响应头 $(m_0,m_v-m_0,m_b-m_v,|m_0|,|m_v|,|m_b|)$ 选 `{Frozen, Var, Both}` | 不改骨干、纯推理 `P3-Gate` 的完整能力（另附固定 `plain_var`/`plain_both` 参照） |
| **等参容量与结构对照（C6, M2）** | `ctrl_sum2_bn_matched` | 双 `sum` 头 + BN（**精确 $128F+183,428$**） | 冻结不动 | **严格等参排混淆**：排除“+66,434 参数 / 双头集成”解释 |
| | `ctrl_sum2_ln_matched` | 双 `sum` 头，第二头换 `LN`（**精确等参**） | 冻结不动 | **拆离 `LN` vs 池化**：分离归一化改动与 `[mean,attn,max]` 池化 |
| | `ctrl_inv_bn_matched` | `v2` 架构，不变头 `LN` 换 `BN`（**精确等参**） | 冻结不动 | 交叉验证 `LN` 对不变头的独立作用 |
| | `ctrl_jk_fixed` | `v2` 架构 + 固定 $h_v^{\text{JK}}=\frac{1}{3}(h^{(1)}+h^{(2)}+h^{(3)})$（**零增参**） | 冻结 + `P3-Gate`（另报冻结行） | **检验 M2 竞争假设**：多跳聚合是否缓解 `3→0` 的 3-hop OOV 支持缺失？ |
| **v2 读出臂与源监督消融（H1, H2）** | `v2_frozen_full` ($a_0$) | `Scale-Decoupled GIN`（$128F+183,428$） | 冻结不动 | **隔离 H1** 与所有选择器增益的直接配对基线 |
| | `v2_arm_inv_only` ($a_{\text{inv}}$) | 同 `v2` 检查点 | 固定仅用 $f_{\text{inv}}$ | 检验纯拷贝不变路径的 12 方向表现 |
| | `v2_arm_ext_only` | 同 `v2` 检查点 | 固定仅用 $f_{\text{ext}}(\widehat\mu_S,\widehat v_S)$ | 互补检测共训后广延路径是否独立有效 |
| | `v2_arm_ext_var` ($a_{\text{var}}$) | 同 `v2` 检查点 | 固定广延方差校准 | 检验固定方差校准表现 |
| | `v2_arm_ext_both` ($a_{\text{both}}$) | 同 `v2` 检查点 | 固定广延双矩校准（另附 `mean_only` 诊断） | 检验固定双矩校准在 `0→3` 与 `0→1`/`3→0` 的得失 |
| | `v2_no_aux_frozen` / `v2_no_aux_p3` | $\lambda_{\text{inv}}=\lambda_{\text{ext}}=0$ 源训 | 分别报冻结与配对新拟合 `P3-Gate` | 检验式 (4) 双分支独立监督是否必需 |
| **主方法（H3）** | **`v2_full`（唯一主方法）** | `Scale-Decoupled GIN` | **`P3-Gate` 选 $\{a_0,a_{\text{inv}},a_{\text{var}},a_{\text{both}}\}$** | **唯一预注册主方法与放行候选** |
| **选择器因果对照（同源检查点、同四臂）** | `ctrl_p3_signed_only` | 同 `v2` 检查点 | 仅前 4 维有符号特征（去 `|m|`，4+1 岭头） | 检验非对称 `|m|` 项净效用并避免结构空对照混淆 |
| | `ctrl_p3_m0_only` | 同 `v2` 检查点 | 仅 $(m_0,|m_0|)$ 2+1 岭头 | 检验基线单头信号（按 §3.3 显式标注结构空对照行为） |
| | `ctrl_p3_shuffled_h` | 同 `v2` 检查点 | 固定 5 组确定性置乱种子 `{100,101,102,103,104}` 分别算单格指标后在单格内取均值（保 $\Pi_{\mathcal G}$ 不变） | 隔离逐图响应对齐（排除仅靠全局先验统计受益） |
| | `ctrl_p3_fixed_prior` | 同 `v2` 检查点 | 锁死 $\Pi=\{0.5\}$（显式覆写端点拒收规则） | 隔离未知先验估计的必要性 |
| | `ctrl_p3_mle_point` | 同 `v2` 检查点 | 取单点 $\Pi=\{\widehat\pi_{\mathcal G}\}$（保留同端点拒收规则） | **隔离敏感性区间宽度** vs 单点先验估计 |
| | `ctrl_p3_no_rank_guard` | 同 `v2` 检查点 | 仅要求 $L_j^{\text{Acc}}>10^{-12}$（平局按固定臂序） | 隔离成对胜率护栏 $L_j^{\text{pair}}$ 的必要性 |
| | `ctrl_p3_direct_h` | 同 `v2` 检查点 | 内点按 $h_i+\operatorname{logit}\widehat\pi_{\mathcal G}\ge 0$ 预测，端点回退 $a_0$ | 检验受限四臂选择 vs 直接辅助分类器的权衡 |

*(注：文献风格对照 `ctrl_ttbn_all` 与 `ctrl_conf_em_no_im` 须在 `plan.json` 中逐项锁定检查点、可更参数、优化器/步数/学习率后作为附属对照单列；USBD 原文数据仅作非同口径背景参照。)*

### 5.2 必须由独立评分者复算的 6 组可观测机理诊断

1. **全指标与依赖感知不确定度**：统一报告 12 方向及 `0→{1,2,3}` 子集的 `Acc`, `ROC-AUC`, `BAcc`, `PosRate`, `Recall_0/1`, `ECE`（15 个 $[0,1]$ 等宽箱，单图置信度为 $\max(\sigma(m),1-\sigma(m))$、正确性为 $\mathbf 1[\mathbf 1[m\ge 0]=y]$）, 稳定 logit `NLL`，以及按配对种子差值汇总的均值、标准差、最差方向与负迁移比例（明确指出 24 方向与共享源模型间存在相关性，不把 120 单元当作 120 个独立样本）；另附仅用于开发分析的冻结分数事后阈值上界（Oracle Ceiling）。
2. **臂触发、可用空间与配对遗憾**：以每组 `split × direction × seed` 为单元，相对同一 $a_0$ 报告：可用双改善臂占比（测 H2）、触发率与拒收原因分布（端点/零差异/$L^{\text{Acc}}$ 不足/$L^{\text{pair}}$ 不足）、触发单元中**同时**满足 $\Delta\mathrm{Acc}\ge 0 \land \Delta\mathrm{AUC}\ge 0$ 的联合成功率、平均与最坏损伤、以及相对单元内最优单臂的配对遗憾。
3. **可观测实测投影残差（修正 C5，绝不把 $y_i$ 与 $\eta_i$ 混淆）**：对每个臂及权重 $w\in\{d_j, r_j\}$，在 $\|w\|_1>0$ 时报告有符号实测残差 $\sum_i(y_i-p_i(\pi))w_i/\|w\|_1$、绝对值、有效样本量 $n_{\text{eff}}=\|w\|_1^2/\|w\|_2^2$（$\|w\|_1=0$ 记 `NA`），分别在 $\widehat\pi_{\mathcal G}$ 与事后经验先验 $\bar y$ 下报告；同时计算**实测充分条件审计量**
   $$
   \varepsilon_{\text{obs}} = \min_{\pi\in\Pi_{\mathcal G}}\max_{j,\,w\in\{d_j,r_j\}:\,\|w\|_1>0}\frac{\big|\sum_{i=1}^n (y_i - p_i(\pi))w_i\big|}{\|w\|_1},
   $$
   同时输出“仅限所选臂”与“全臂共享见证”两个版本（若 $\Pi_{\mathcal G}$ 为空、发生端点回退或所有候选投影均有 $\|w\|_1=0$，对应 $\varepsilon_{\text{obs}}$ 记 `NA`；标明该量包含有限样本标签方差，与条件期望前提式 19 区分解读）。
4. **先验剖面经验覆盖与误差**：严格区分**离散网格成员关系**（$\bar y\in\Pi_{\mathcal G}$）与**离散集合凸包覆盖**（$\min\Pi_{\mathcal G}\le\bar y\le\max\Pi_{\mathcal G}$），分别报告凸包覆盖率、区间宽度、到 $\Pi_{\mathcal G}$ 的最近网格距离 $\min_{\pi\in\Pi_{\mathcal G}}|\pi-\bar y|$、端点触发率与 $|\widehat\pi_{\mathcal G}-\bar y|$（涵盖所有拒收单元）。
5. **盲封存 4× 拷贝探测与双分支协同诊断**：在目标适配阶段盲算并封存真实目标图的 $k=4$ 拷贝预测，解封后报告 $f_{\text{inv}}$ 翻转率（应为 `0.00%`）与边际最大漂移；在源端采用嵌套留群折外评估、在目标端仅对已封存输出评估 $f_{\text{inv}}$ 与 $f_{\text{ext}}$ 各自独立精度、边际相关性与互补正确比例。
6. **完整训练与推理预算台账**：完整披露每系列神经拟合次数（单 P3 系列 `8` 次/源任务，即 40 源任务共 `320` 次；全消融总拟合次数按复用的公共检查点精确列账）、目标前向耗时、峰值显存与交付包字节数（对比 `v1.1` 时须在同一硬件、同批大小、预热与同步下实测，不预言加速倍数）。

### 5.3 锁定的 Phase 1（Dev：`Mutagenicity`）确定性放行决策表与 Phase 2 确认判据

**统一计算口径**：所有差值 $\Delta_{sdt}(A,B)=100\big(M_{sdt}(A)-M_{sdt}(B)\big)$ 均以全精度百分点计算，**先对同方向 5 个配对种子取均值，再对同一划分内 12 个有向任务等权求均值**；除明确写明“两划分平均”外，所有门槛均须在 `Mutagenicity Node` 与 `Mutagenicity Edge` **各自独立**满足（含等号，缺任一单元或非有限值直接阻断）。

#### A. 主方法 `v2_full` 全部 4 条锁定数值门槛（全须通过）

1. **Gate 1（全面超越基线与固定臂）**：在 Node 与 Edge **各自**的 12 方向均值上，相对同期复现复算的 `ref_plain_gin` 须满足 $\Delta\mathrm{Acc}\ge +1.00$ 且 $\Delta\mathrm{AUC}\ge +1.00$；相对 `ref_frozen_joint` 须满足 $\Delta\mathrm{Acc}\ge +0.50$ 且 $\Delta\mathrm{AUC}\ge +0.50$；相对等参对照 `ctrl_sum2_bn_matched` 须满足 $\Delta\mathrm{Acc}\ge +0.50$ 且 $\Delta\mathrm{AUC}\ge +0.50$；且相对自身全部四条固定臂（`v2_frozen_full`, `v2_arm_inv_only`, `v2_arm_ext_var`, `v2_arm_ext_both`）各自在两划分均值上须满足 $\Delta\mathrm{Acc}\ge +0.30$ 且各划分上均 $\ge 0.00$。
2. **Gate 2（实质攻克双向极端跨规模迁移）**：在 Node 与 Edge **各自**上，`0→3` 与 `3→0` 相对 `ref_plain_gin` 须分别达到 $\Delta\mathrm{Acc}\ge +1.50$ 且 $\Delta\mathrm{AUC}\ge +1.50$，且在 `0→3` 上至少有 3/5 个配对种子同时实现 $\Delta\mathrm{Acc}>0\land\Delta\mathrm{AUC}>0$，在 `3→0` 上也各自至少有 3/5 个配对种子同时实现 $\Delta\mathrm{Acc}>0\land\Delta\mathrm{AUC}>0$（按方向各自判定，不要求两方向取同一批种子交集）；两极端方向平均相对 `ref_plain_gin` 须达到 $\Delta\mathrm{Acc}\ge +3.00$ 且 $\Delta\mathrm{AUC}\ge +2.50$。
3. **Gate 3（严格保护近距离与强先验偏移方向）**：在 Node 与 Edge **各自**上，相对 `ref_plain_gin` 在 `0→1`、`1→2`、`3→1` 每一方向上 $\Delta\mathrm{Acc}\ge -0.50$ 且 $\Delta\mathrm{AUC}\ge -1.00$；全 12 方向任意单方向 $\Delta\mathrm{Acc}\ge -1.50$ 且 $\Delta\mathrm{AUC}\ge -2.00$；12 方向平均 `BAcc` 相对 `ref_plain_gin` 非负且 `ECE` 增量 $\le +1.50$ 点；相对自身 `v2_frozen_full` 在全 12 方向任一方向 $\Delta\mathrm{Acc}\ge -1.00$。
4. **Gate 4（选择器因果有效性与触发质量）**：
   - 在两划分均值上，`v2_full` 相对 `ctrl_p3_shuffled_h` 与 `ctrl_p3_fixed_prior` 须分别达到 $\Delta\mathrm{Acc}\ge +0.25$，相对 `ctrl_p3_direct_h` 须满足 $\Delta\mathrm{Acc}\ge -0.20$（允许受限四臂的小幅保真代价并在分析中量化权衡）；（`ctrl_p3_signed_only`、`ctrl_p3_mle_point`、`ctrl_p3_no_rank_guard` 与 `ctrl_p3_m0_only` 的对比将分别裁决 `|m|`、区间宽度与成对胜率护栏的独立必要性，未达 `+0.15` 时必须撤回对应子组件必要性主张）；
   - 在每个划分的 60 个 `direction × seed` 单元中，非 $a_0$ 触发数至少 **6/60**（含 `0→3` 与 `3→0` 各自至少 2/5 种子触发），已触发单元相对 `v2_frozen_full` 的**联合非负率**（同一单元同时满足 $\Delta\mathrm{Acc}\ge 0 \land \Delta\mathrm{AUC}\ge 0$）须 $\ge 2/3$，且所有已触发单元中最差单单元准确率损失不得超过 **`3.00` 点**。

#### B. 确定性放行决策表（严格按顺序命中第一条即止，严禁事后切换主方法）

| 优先级 | 触发条件 | 唯一允许动作 |
|---|---|---|
| 1 | 任一溯源、Landlock 隔离、盲封存、配对输出或逐字节复算 `rescored=True` 失败 | **HOLD**：冻结全部下游结论，排查工程证据问题，禁止基于分数重跑或调参 |
| 2 | 主方法 `v2_full` 未满足 Gate 1–4 中任一条 | **STOP（止损）**：归档 Dev 实证结果（若纯架构 `v2_frozen_full` 单独通过外部基线与保护项，仅作 Dev 发现记录），**严禁开启 Phase 2 确认集** |
| 3 | `v2_full` 全部通过 Gate 1–4，但触发**简洁性否决**：`ref_plain_p3`（纯路线 A）在两划分均值上 Acc 与 AUC 同时不低于 `v2_full`（差值 $\ge 0.00$） | **STOP（简洁性否决）**：停止 `v2_full` 扩展，单独登记更简洁的 Dev 发现；若改走纯路线 A，须在确认集保持封锁下另行立项并重新预注册 |
| 4 | Gate 1–4 全部通过、未触发简洁性否决，且经独立复核与主控授权 | **ADVANCE**：仅将锁定的单一主方法 `v2_full` 与必要核心对照推进至 Phase 2 联合盲封存确认 |

#### C. 预锁定的 Phase 2（Confirm：`NCI1` + `PROTEINS`，Node & Edge 共 4 任务）复现判据

- **隔离与联合封存**：在读取确认集任何**目标评分标签**前（同数据集旋转任务中各域作源域时严格按任务隔离，源标签绝不回流至目标适配或分析），4 组确认集任务的全部主方法与对照预测一次性完成盲适配与联合 `BLIND FREEZE`，再由独立评分者统一评分并逐字节复算 `rescored=True`。
- **预锁定确认集成功判据**（Phase 2 跑前冻结，绝不挑集汇报）：
  1. 在 4 组确认任务中，至少 **3/4** 组相对 `ref_plain_gin` 同时实现 $\Delta\mathrm{Acc}>0\land\Delta\mathrm{AUC}>0$，且 4 组各自相对 `ref_plain_gin` 均满足 $\Delta\mathrm{Acc}\ge -0.50$；
  2. 在 4 组确认任务均值上，`v2_full` 相对 `v2_frozen_full` 须满足 $\Delta\mathrm{Acc}\ge 0.00\land\Delta\mathrm{AUC}\ge 0.00$，相对 `ctrl_p3_shuffled_h` 须满足 $\Delta\mathrm{Acc}\ge 0.00\land\Delta\mathrm{AUC}\ge 0.00$ 且至少 3/4 组在 Acc 上非负；同时如实披露触发单元联合非负率与实测投影残差 $\varepsilon_{\text{obs}}$，若出现系统性失效则明确界定方法适用边界。
