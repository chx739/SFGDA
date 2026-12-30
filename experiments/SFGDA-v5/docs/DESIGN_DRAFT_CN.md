# SFGDA-v5 设计稿：从图内跨跳边交互到图间任务感知亲和（EdgeSpecRFF-GDA）

> **版本状态**：R2 预注册修订稿（已吸收 R1 独立 Codex 复核 `/tmp/sfgda_v5_design_review_r1.md` SHA-256 `bd2fb6b4...` 全部 3 项阻断修订与理论/消融/内存补充，待独立 Codex R2 终核 `DESIGN_PASS`；尚未生成实现代码，尚未接触任何真实数据）。
> **前序证据锚点**：基于已通过独立 Tier-1 复核并逐字节复算 `rescored=True` 的 [SFGDA-v3.1](../../SFGDA-v3.1/reports/SUMMARY.md)（`sfgda-v31-phase1-02`）、[SFGDA-v4](../../SFGDA-v4/reports/SUMMARY.md)（`sfgda-v4-phase1-01`）与机制筛查 [SFGDA-v3.1-decomposition](../../SFGDA-v3.1-decomposition/reports/SUMMARY.md)（`HOLD` 探针）。

---

## 1. 研究问题与定位

### 1.1 核心研究问题

> 两张图即便在 0–3 跳上拥有完全相同的节点局部邻域多重集，也可能以不同方式把这些局部结构沿图内边连接起来。在严格无源（零源样本交付、零目标标签 `K=0`、零目标反向传播）条件下，能否让单次凸源分类器联合学习“哪些跨跳图内边连接方式具有判别力”，并将这一判别子空间桥接到目标图的图间近邻亲和图构建中，同时突破排序（ROC-AUC）与分类（Accuracy）天花板？

本方法打通图领域自适应中**两类本质不同却此前割裂的边**：
1. **图内边（Intra-graph edges，$A$）**：连接同一张样本图 $G$ 内的节点 $(u, v)$，决定局部结构如何组合；
2. **图间边（Inter-graph edges，$W$）**：连接目标域中两张无标签样本图 $(G_i, G_j)$，决定预测分数如何在目标流形上扩散平滑。

### 1.2 从 V3.1 → V3.1-decomp → V4 沉淀的精确科学动机

前序实验在 Phase 1 6 基准 × 12 方向 × 5 种子（72 项有向任务、360 次迁移）上已经彻底摸清纯节点求和 `SpecRFF` 的能力边界：

| 历史基线（官方 `rescored=True`） | 72 项 Acc / AUC | 48 项(MN) Acc / AUC | 24 项(PROT) Acc / AUC | 48 项胜 15 方法包络线 (`69.91%`) | USBD `0→{1,2,3}` (vs `66.64%`) |
|---|---:|---:|---:|---:|---:|
| `s0_frozen`（冻结节点求和 SpecRFF） | 68.41 / 71.37 | 71.19 / 76.04 | 62.86 / 62.03 | 29/48 (`7.25`) | 67.20 (`+0.56`, 8/12) |
| `V3.1 默认`（`rff_plus_lin, k=15, cos1`） | 68.82 / 72.58 | 70.76 / 76.52 | 64.95 / 64.68 | 29/48 (`7.25`) | 68.52 (`+1.87`, 9/12) |
| `V3.1 rff_k15`（`rff_only, k=15, cos1`） | 69.22 / **72.86** | 71.26 / **77.11** | **65.13** / 64.34 | 30/48 (`7.50`) | **69.13** (`+2.49`, 9/12) |
| `V3.1 single_g`（`rff_only, k=10, cos2`） | 69.31 / 72.79 | 71.44 / 77.08 | 65.05 / 64.22 | 28/48 (`7.00`) | 69.00 (`+2.36`, 8/12) |
| **`V4 ctrl_fixed_k0`**（`single_g` + 零参 $K_0$） | **69.43** / 72.79 | **72.04** / 77.08 | 64.22 / 64.22 | **33/48 (`8.25`)** | — |

三项决定性发现直接指明了 `SFGDA-v5` 应该动哪几层、不该动哪几层：
1. **单图纯 RFF 随机游走传播必须保留**：`V3.1-decomp` 双向证伪了后置分跳拆图（共用支撑被行归一化洗平 `|T_h-T|=0.0093`，独立分跳破坏四跳联合过滤反降 `-0.108% Acc / -0.125% AUC`）。
2. **源内 OOF 切点学习必须放弃、零参数 `fixed_k0` 应作为主读出**：`V4` 证明所有源内 15 折 OOF 校准/切点头在强先验翻转域全线翻车（`V4_default` `-0.56%`，`PROTEINS_edge` `-3.04%`），而零参数沿用 $K_0$ 直接将 48 项分子图推至 `72.04%`（`33/48`）。
3. **真正的剩余瓶颈在于表征表达力与任务无关的目标构图**：`V3.1-decomp` 与 `V4` 均冻结了节点求和表征 $\Phi(G)$ 与排序 $g$，导致 72 项 ROC-AUC 被死锁在 `72.79%–72.86%`。要突破这一上限，必须在**节点求和之前**显式捕获图内边连接关系，并让目标亲和图感知源分类器依赖的连接模式。

---

## 2. 理论分析：固定深度节点聚合的表达盲区

### 命题 1（固定深度 `SpecRFF` 节点聚合的边配对不可辨识性与局部反例）

在固定编码器参数（权重、偏置、源域 RMS `scales` 与源中位距 `med_ds`）及 0–3 跳深度的 `SFGDA-v3.1` 架构下，节点 $v$ 在第 $h\in\{0,1,2,3\}$ 跳的多尺度 RFF 表示 $p_v^{(h)}\in\mathbb{R}^{1024}$ 仅依赖以 $v$ 为根、半径不超过 $h$ 的有根邻域树 $N_h(v)$（含节点属性与度）。因此整图 RFF 求和项与直接线性均值项分别满足：
$$
w^\top\Phi(G) = \sum_{v\in V} \psi_{\mathrm{rff}}(N_3(v)), \qquad
u^\top\ell(G) = \frac{1}{|V|}\sum_{v\in V} \psi_{\mathrm{lin}}(N_1(v)).
$$
（注意 $\ell(G)$ 含外部图规模因子 $\frac{1}{|V|}$，并非纯无标度求和，但对相同节点数且拥有相同 $N_3(v)$ 多重集的两图依然恒等。）若两张图 $G_1, G_2$ 拥有相同的节点数与完全相同的半径 $\le 3$ 有根邻域多重集，则对任意固定的编码器参数与线性分类头必有 $\Phi(G_1)=\Phi(G_2)$ 且 $\ell(G_1)=\ell(G_2)$。

**构造性反例与精确差值（16-环对 $C_{16}$）**：设 $G_1, G_2$ 均为 16 节点无向环 $C_{16}$，每图恰有 2 个标记节点（类别 1），其余 14 个为普通节点（类别 0）；$G_1$ 中两标记节点的最短路径距离为 $7$，$G_2$ 中为 $8$。因 $7,8 > 2\times 3$，两图中任意节点的半径 $\le 3$ 邻域至多含 1 个标记，按距最近标记的距离 $0,1,2,3,\ge 4$ 计，两图节点频次完全相同（$2,4,4,4,2$），故在固定编码器统计量下 $\Phi(G_1)=\Phi(G_2)$、$\ell(G_1)=\ell(G_2)$。设距标记距离为 $3$ 的节点压缩表示为 $a\in\mathbb{R}^{d_z}$，距离 $\ge 4$ 的节点压缩表示为 $b\in\mathbb{R}^{d_z}$（其余距离节点在 0–3 跳上的编码在两图中一一对应）。对比两图的无向边集合，$G_1$ 恰好把 $G_2$ 中的两条 $(a,b)$ 边替换为一条 $(a,a)$ 边与一条 $(b,b)$ 边；由于两图全部节点度恒为 $2$、边数 $m=16$，度加权参照项 $\frac{dd^\top}{2m}$ 精确抵消，从而：
$$
\Delta C = C_{\mathrm{mod\_sum}}(G_1) - C_{\mathrm{mod\_sum}}(G_2)
= \left(aa^\top + bb^\top\right) - \left(ab^\top + ba^\top\right)
= (a - b)(a - b)^\top \succeq 0.
$$
因此，只要非退化编码器与随机符号投影使 $a\neq b$（例如排除零编码权重等退化情形），就有 $\|\Delta C\|_F = \|a-b\|_2^2 > 0$，即中心化边交互矩阵在固定 3 跳深度下严格区分这对不可辨识图。

> **理论边界与消融启示**：① 本命题针对**固定深度 3 跳且固定编码器统计量**的 `SpecRFF` 给出严格见证，不作一般高阶 WL 表达力宣称；② 在 $C_{16}$ 例子中，$a$ 与 $b$ 仅在第 3 跳坐标 $h=3$ 上存在差异，故 $\Delta C$ 仅在同跳块 $C_{33}$ 上非零，无法单独证明跨跳非对角块 $C_{hh'}$ ($h\neq h'$) 的实证必要性——因此 R2 专门新增同跳对角块消融 **`ctrl_diag_hop_only`** 直接在真实迁移数据上检验跨跳交互的独立贡献。

---

## 3. 方法设计（EdgeSpecRFF-GDA）

### 3.1 节点编码与跨跳随机符号压缩（精确可执行随机流与方差刻画）

严格沿用 [SFGDA-v3.1/src/preprocessing.py](../../SFGDA-v3.1/src/preprocessing.py) 与 [features.py](../../SFGDA-v3.1/src/features.py) 的预处理与 0–3 跳编码器：
- 仅在当前源域拟合预处理词表（未知目标类别映射至源 `UNK`）或连续特征总体均值/标准差；每图去除自环与重边得对称无向邻接 $A\in\{0,1\}^{|V|\times|V|}$，度向量 $d=A\mathbf{1}$，无向边数 $m=\frac{1}{2}\sum_{v\in V} d_v$，活跃节点数 $|V_{\mathrm{active}}|=|\{v\in V: d_v > 0\}|$。
- 编码器参数 `DIM=128, EPS=0.314159265, GAIN=1.5, BIAS=0.25`，仅在源域拟合无标签 RMS `scales` 与源中位距 `med_ds`（目标中位距仅用于目标亲和向量 $t_h$，严禁用于 $p_v^{(h)}$ 与 $Z$）。
- 完整保留原 4096 维节点求和 $\Phi(G)=\operatorname{concat}_{h=0}^3 \sum_{v\in V} p_v^{(h)}$（每跳 3 频带 `(0.15,512),(0.50,256),(1.50,256)`）与 $2F$ 维直接线性均值 $\ell(G)$。

**精确可执行随机符号投影流与单一舍入路径**：对每个 `seed` 与跳数 $h\in\{0,1,2,3\}$：
1. 实例化 `rng = np.random.Generator(np.random.PCG64(seed * 10007 + 909 + 41 * hop))`；
2. 一次性以 **C-order 有符号 `int64`** 抽取整块 `bits = rng.integers(0, 2, size=(1024, 24), dtype=np.int64)`（严禁更改为 `int8` 或分列抽取，否则 PCG64 流将发生近 50% 符号翻转）；
3. 映射为 `R_h_max = (2 * bits - 1).astype(np.float64)`（形状 `(1024, 24)`，取值 $\{-1.0, +1.0\}$）；
4. 在流式 `readout` 内累加未缩放的逐跳投影 $U_h(v) = (R_h^{\max})^\top p_v^{(h)} \in \mathbb{R}^{24}$；
5. 对任意注册宽度 $q\in\{8, 16, 24\}$（默认 **$q=16$**），**唯一锁定舍入路径**：从**每一跳**各自切取前 $q$ 列拼接后一次性乘以 $s_q = \frac{1}{2\sqrt{q}}$：
   $$
   z_v^{(q)} = \frac{1}{2\sqrt{q}}\operatorname{concat}_{h=0}^3 \left(U_h(v)[:q]\right) \in \mathbb{R}^{d_z}, \qquad d_z = 4q.
   $$
   （禁止先缩放存 `Z_24` 再乘 $\sqrt{24/q}$ 以避免二次舍入路径分歧。）

**引理 1（跨跳压缩的条件无偏内积与嵌套正相关方差缩减）**：固定节点特征组 $\{x_h\}_{h=0}^3, \{y_h\}_{h=0}^3$（各 $1024$ 维），在理想独立 Rademacher 投影下，定义内积估计量 $I_q = \langle z_u^{(q)}, z_v^{(q)}\rangle$：
1. **条件无偏性**：因 $\mathbb{E}[R_h R_h^\top]=q I_{1024}$ 且 $s_q^2 q = 1/4$，有 $\mathbb{E}[I_q] = \frac{1}{4}\sum_{h=0}^3 \langle x_h, y_h\rangle$（$q=16$ 时 $d_z=64, s_{16}=1/8$）。
2. **精确方差与嵌套耦合差值方差**：令 $16V = \sum_{h=0}^3 \left(\|x_h\|_2^2\|y_h\|_2^2 + \langle x_h,y_h\rangle^2 - 2\sum_{i=1}^{1024} x_{hi}^2 y_{hi}^2\right)$，则 $\operatorname{Var}(I_q) = \frac{V}{q}$；对任意嵌套前缀宽度 $q < p$，因前 $q$ 列完全共享，有正协方差 $\operatorname{Cov}(I_q, I_p) = \frac{V}{p}$，从而差值方差为
   $$
   \operatorname{Var}(I_q - I_p) = V\!\left(\frac{1}{q} - \frac{1}{p}\right) < V\!\left(\frac{1}{q} + \frac{1}{p}\right).
   $$
   即嵌套前缀相比独立重抽显著降低 `q=8/16/24` 对比的蒙特卡洛方差（但仍存在 $V(1/q - 1/p)$ 尾部随机项，且内积无偏不自动意味着非线性拟合后的分类器无偏）。

### 3.2 模块度中心化边交互矩阵与 5 种注册算子

令 $Z\in\mathbb{R}^{|V|\times d_z}$ 的第 $v$ 行为 $(z_v^{(q)})^\top$。**显式先判空边**：对全部算子，凡 $m=0$ 一律先置 $C(G)=\mathbf{0}\in\mathbb{R}^{d_z\times d_z}$（绝不触发零除）。当 $m>0$ 时，**逐图独立中心化**（严禁跨批次中心化），定义默认（**`mod_sum`**）模块度中心化边交互矩阵：
$$
\boxed{
C_{\mathrm{mod\_sum}}(G) = \frac{1}{2} Z^\top \left(A - \frac{dd^\top}{2m}\right) Z \in \mathbb{R}^{d_z\times d_z}.
}
$$

**引理 2（稀疏低秩计算恒等式与边界性质）**：设图内度加权均值 $\mu = \frac{Z^\top d}{2m}\in\mathbb{R}^{d_z}$，则在实数域上精确恒有
$$
\frac{1}{2}(Z - \mathbf{1}\mu^\top)^\top (AZ - d\mu^\top)
= \frac{1}{2}\left(Z^\top AZ - 2m\,\mu\mu^\top\right)
= \frac{1}{2}Z^\top\left(A - \frac{dd^\top}{2m}\right)Z.
$$
*性质*：① 孤立节点（$d_v=0, (AZ)_v=0$）对应行贡献严格为 $0$；② 常数特征 $Z=\mathbf{1}c^\top$ 被精确消去（$C_{\mathrm{mod\_sum}}=0$）；③ 浮点实现中该稀疏式与稠密式存在 $O(10^{-12})$ 级舍入差异而非逐比特一致，并在向量化前强制对称化 $C \leftarrow \frac{1}{2}(C+C^\top)$。

**全部 5 种注册 `edge_mode`**：
1. `none`：不含边交互通道（$q=0, D_e=0$，退化为 `SFGDA-v3.1` 基线）；
2. `mod_sum`（预注册默认）：$C_{\mathrm{mod\_sum}}(G)$；
3. `mod_sum_diag`（R2 新增同跳对角块消融）：取 $C_{\mathrm{mod\_sum}}(G)$ 并仅保留 4 个 $q\times q$ 同跳主对角块 $C_{00}, C_{11}, C_{22}, C_{33}$，将全部跨跳非对角块 $C_{hh'}$ ($h\neq h'$) 严格置零（保持相同向量化维数 $D_e$ 与统一包格式；因跨跳列全零，强凸 L2 逻辑回归唯一解自动置零对应 $B_{hh'}=0$，使 $M, R(G)$ 亦保持严格块对角）；
4. `mod_deg`（风险 2 活跃度归一）：$C_{\mathrm{mod\_deg}}(G) = \frac{|V_{\mathrm{active}}|}{2m}\, C_{\mathrm{mod\_sum}}(G)$。因每个活跃节点度 $\ge 1$，恒有 $\frac{|V_{\mathrm{active}}|}{2m}\in(0, 1]$（在完美匹配图上取等号 $1$），可消除显式平均度乘子 $\bar d_{\mathrm{active}}$ 放大效应（但不能保证消除所有域偏移），且天然防孤立点数值爆炸；
5. `raw_sum` 与 `raw_deg`（风险 1 去中心化与 2×2 补全对照）：$C_{\mathrm{raw\_sum}}(G)=\frac{1}{2}Z^\top A Z$（对称化），$C_{\mathrm{raw\_deg}}(G)=\frac{|V_{\mathrm{active}}|}{2m}C_{\mathrm{raw\_sum}}(G)$。

### 3.3 源端方差匹配与单次凸逻辑回归

定义对称矩阵等距向量化 $\operatorname{svec}:\mathbb{S}^{d_z}\to\mathbb{R}^{D_e}$（$D_e = \frac{d_z(d_z+1)}{2}$；$q=8,16,24$ 对应 $D_e=528, 2080, 4656$）：按行优先上三角 $0\le i\le j<d_z$，对角取 $S_{ii}$，非对角取 $\sqrt{2} S_{ij}$，满足 $\operatorname{svec}(X)^\top\operatorname{svec}(Y)=\langle X,Y\rangle_F$ 与 $\|\operatorname{svec}(X)\|_2=\|X\|_F$。记 $c(G)=\operatorname{svec}(C(G))$。

对源域 $N_S$ 张图（要求同时包含正负两类以保证有限截距最优解存在），用显式中心化差计算：
$$
\bar a = \frac{1}{N_S}\sum_{i=1}^{N_S} a_i, \qquad
V(a) = \frac{1}{N_S}\sum_{i=1}^{N_S}\|a_i-\bar a\|_2^2 \ge 0, \qquad
\alpha = \alpha_{\mathrm{mult}}\sqrt{\frac{1+V(\Phi)/4}{1+V(c)}} > 0.
$$
默认 $\alpha_{\mathrm{mult}}=1.0$ 时，缩放后边块方差 $\alpha^2 V(c) = (1+V(\Phi)/4)\frac{V(c)}{1+V(c)}$（常数 $c$ 时为 $0$；在大方差区且不计 $\ell(G)$ 时近似占增广 RFF 总方差的 $1/5$）。拼接 $x(G)=[\Phi(G),\ell(G),\alpha c(G)]\in\mathbb{R}^{4096+2F+D_e}$，用保护型 Cholesky-Newton 求解器一次性求解（截距 $b$ 不惩罚，梯度无穷范数容差 `1e-10`，最大更新 `100` 步）：
$$
\min_{\theta,b}\sum_{i=1}^{N_S}\left[\log(1+\exp(f_i))-y_i f_i\right]+\frac{\lambda}{2}\|\theta\|_2^2,
\qquad f_i = b + \theta^\top x(G_i),
$$
其中 $\lambda > 0$（默认 `1.0`，搜索 `{0.5, 1.0, 2.0}`）须**显式贯通**梯度、块残差、原问题与 Woodbury 求解、惩罚项与目标变化量（或等价地对 $X/\sqrt{\lambda}$ 求解单位正则并严格回检原始梯度 $\le 10^{-10}$），并在单测中断言 `primal` 与 `woodbury` 分支等价。拆块 $\theta=[w, u, v]$ 并置 $b_{\mathrm{edge}}=\alpha v$、$B=\operatorname{svec}^{-1}(b_{\mathrm{edge}})$，则按 $B$ 表达的实际正则惩罚为 $\frac{\lambda}{2\alpha^2}\|B\|_F^2$（故在固定源特征下，$\alpha_{\mathrm{mult}}\in\{0.25,0.5,1.0,2.0\}$ 相对默认值等效调节 $B$ 的正则系数为 `{16×, 4×, 1×, 0.25×}`）。目标端冻结源分数为：
$$
\boxed{
f(G) = b + w^\top\Phi(G) + u^\top\ell(G) + b_{\mathrm{edge}}^\top c(G)
= b + w^\top\Phi(G) + u^\top\ell(G) + \langle B, C(G)\rangle_F.
}
$$

### 3.4 图内判别方向到目标图间亲和图的谱桥接

目标端使用 `SFGDA-v3.1` 目标中位距带宽（`(0.20, 256), (0.80, 256)`）计算每跳 512 维节点和 $t_h(G)$，并去除 `V3.1` 中 `unit(t_h)` 与 `unit(t_h/|V|)` 的重复块，固定以 4 块去重拼接 `rff4` $= [\operatorname{unit}(t_0),\dots,\operatorname{unit}(t_3)]\in\mathbb{R}^{2048}$ 为基准（注：当 $10^{-12} < \|t_h\|_2 \le |V|\cdot 10^{-12}$ 时，旧 8 块版会将均值副本清零而 4 块版保留单位向量；实现须统计该近阈值触发次数与邻域边界平局数）。

对对称化后的 $\frac{1}{2}(B+B^\top)=U\operatorname{diag}(\lambda)U^\top$，定义：
$$
M = U\operatorname{diag}\!\left(\sqrt{|\lambda|}\right)U^\top \in \mathbb{S}_+^{d_z}, \qquad
S = U\operatorname{diag}\!\left(\operatorname{sign}(\lambda)\right)U^\top \in \mathbb{S}^{d_z}, \qquad
R(G) = \frac{1}{2}\left(MC(G)M + (MC(G)M)^\top\right).
$$

**命题 2（谱桥接的精确恢复、核形式与有界混合）**：
1. **精确边分恢复与图间核形式**：因 $MSM=B$（含 $\lambda_a=0$ 情形），恒有 $\langle S, R(G)\rangle_F = \langle B, C(G)\rangle_F$；归一化前的矩阵内积满足精确核等式
   $$
   \langle R(G_i), R(G_j)\rangle_F = \operatorname{tr}\!\left(C(G_i)\,|B|\,C(G_j)\,|B|\right),
   $$
   该核对整体符号翻转 $B\mapsto -B$ 不变。需要明确边界：该恢复恒等式表明归一化前 $R(G)$ 完整承载了有符号边贡献所需的线性泛函信息，但**本身不先验保证**在非线性归一化与 $k$ 近邻截断后必然优于 1 维标量边分，故须通过 `ctrl_aff_scalar` 实证检验。
2. **基不变性**：$M=|B|^{1/2}$ 为标量谱函数，对特征向量正负号及重根子空间内任意正交基变换严格唯一不变。
3. **有界混合与零退化恢复**：定义两种归一化模式（默认 `bounded_1`，对照 `unit`）及混合权重 $\eta_r \ge 0$（默认 `1.0`）：
   $$
   r_{\mathrm{bounded\_1}}(G) = \frac{\operatorname{svec}(R(G))}{\sqrt{1 + \|R(G)\|_F^2}}, \qquad
   r_{\mathrm{unit}}(G) = \operatorname{unit}(\operatorname{svec}(R(G))),
   $$
   $$
   \boxed{
   e(G) = \operatorname{unit}\!\left(\left[\operatorname{unit}(t_0(G)),\dots,\operatorname{unit}(t_3(G)), \sqrt{\eta_r}\,r(G)\right]\right) \in \mathbb{R}^{2048+D_e},
   }
   $$
   其中 $\operatorname{unit}(v)=v/\|v\|_2$（当 $\|v\|_2 > 10^{-12}$，否则 $\mathbf{0}$）。设图 $G$ 拥有 $L\in\{0,1,2,3,4\}$ 个非零目标跳块 $\operatorname{unit}(t_h)\neq \mathbf{0}$：当 $L>0$ 时，加权边块在拼接向量平方范数中的占比满足 $\frac{\eta_r\|r(G)\|_2^2}{L+\eta_r\|r(G)\|_2^2} \le \frac{\eta_r}{L+\eta_r}$（实数域上 `bounded_1` 严格小于，但 `float64` 极端大 $\|R\|_F$ 饱和时可舍入至等号；`unit` 在 $r\neq 0$ 时取等号；$L=0$ 且加权边块非零时占比为 $1$，全零向量时占比记为 `null`/未定义）。当 $\eta_r=0$ 时，仅加权块 $\sqrt{\eta_r}r(G)=\mathbf{0}$（$r(G)$ 本身可非零）；当 $B=\mathbf{0}$ 或 $\eta_r=0$ 时，$e(G)$ 精确退化为 `rff4` 纯 RFF 几何。

**三项任务感知因果对照算子（精确可执行定义）**：
- **各向同性等平方质量对照（`rff4_edge_iso`）**：$M_{\mathrm{iso}} = \sqrt{\frac{\sum_a|\lambda_a|}{d_z}}\,I_{d_z}$，精确匹配 $\operatorname{tr}(M_{\mathrm{iso}}^2)=\sum_a|\lambda_a|=\operatorname{tr}(M^2)$（即 $M$ 的平方 Frobenius 质量，不保证与 $M$ 有相同目标输出能量），无方向判别信息且 $B=0\Rightarrow M_{\mathrm{iso}}=0$；
- **同谱 Haar 随机正交旋转对照（`rff4_edge_rot`）**：用 `rng = np.random.Generator(np.random.PCG64(seed * 10007 + 7331 + 13 * d_z))` 抽取 `G = rng.standard_normal((d_z, d_z), dtype=np.float64)`，做 `Q, R = np.linalg.qr(G)` 并按列乘以 `signs = np.where(np.diag(R) >= 0.0, 1.0, -1.0)`（`0` 映射至 `+1.0`）得 Haar 均匀正交阵 $Q\in O(d_z)$，令 $M_{\mathrm{rot}} = \frac{1}{2}(QMQ^\top + (QMQ^\top)^\top)$。其与 $M$ 逐一共享全部 $d_z$ 个特征值而破坏与 $B$ 特征向量的对齐（注：若 $M$ 已各向同性则旋转无效，单测须同时覆盖各向异性 $B$）；
- **1 维标量边分对照（`rff4_edge_scalar`）**：$s_E(G)=\langle B,C(G)\rangle_F$，$r_{\mathrm{scalar}}(G)=\left[\frac{s_E(G)}{\sqrt{1+s_E(G)^2}}\right]\in\mathbb{R}^1$（保持相同 $<1$ 范数上界与 $B=0$ 退化性质）。

### 3.5 单图传播与可执行确定性决策契约

严格继承 [SFGDA-v3.1/src/specrff_adapt.py](../../SFGDA-v3.1/src/specrff_adapt.py)（第 199–302 行）的确定性构图与 PPR 扩散细节：
1. **构图与破平局**：目标图须具有唯一规范整数 `ids`（按升序排列）与有限分数。计算点积 `row = e_i @ E^T`，**先排除自身** `row[i] = 0.0`，筛选严格正相似候选 `candidates = np.flatnonzero(row > 0.0)`，按**升序元组 `(-dot, gid)`** 即 `order = np.lexsort((ids[candidates], -row[candidates]))` 取前 `k_max = min(25, n - 1)` 个近邻缓存，对每个 $k\in\{5,10,15,25\}$ 截取前 $k$ 项赋权 $(e_i^\top e_j)^p$（$p\in\{1,2\}$）并对称化 $W=\frac{1}{2}(W^{\mathrm{raw}}+(W^{\mathrm{raw}})^\top)$；
2. **瑞利商与扩散求解**：若总度 $\sum_i d_i \le 10^{-12}$ 或度加权方差 $\sum_i d_i(f_i-\bar f_D)^2 \le 10^{-18}$，令 $\rho=0.0$；否则取 $\rho\in[0,2]$ 裁剪值并令 $\gamma=\operatorname{clip}\!\left(\frac{c\rho}{\max(1-0.5\rho, 0.25)}, 0, 3\right)$。`rw` 与 `sym` 均仅在活跃节点（$d_i>0$）上作用，孤立节点保留 $g_i=f_i$；PPR 迭代上限 `500` 步，相对无穷残差按 $\max(1.0, \|f\|_\infty)$ 归一且收敛阈值 `1e-12`，超限严格 fail-closed 报错；
3. **可执行确定性判决（修正 R1 排序表述歧义）**：
   - **`fixed_k0`（预注册默认）**：
     ```python
     K0 = int(np.count_nonzero(f >= 0.0))
     order = np.lexsort((ids, -g))   # 严格按 (-g, gid) 升序：g 降序，精确同分按 gid 升序
     hard = np.zeros(len(g), dtype=bool)
     hard[order[:K0]] = True
     ```
     保证精确选中 $K_0$ 张图（$K_0=0$ 全 `False`，$K_0=n$ 全 `True`），对输入排列置换完全不变；
   - **`zero_thresh`（同期对照）**：`hard = (g >= 0.0)`；
   - **ROC-AUC 评分轨**：平滑变体使用连续分数 `g`，冻结变体使用连续分数 `f`。

---

## 4. 复杂度、精确内存/磁盘公式与 SF-GDA 边界

| 维度 | `SFGDA-v3.1` 纯 RFF | `SFGDA-v5` 主方法（$q=16$） |
|---|---:|---:|
| 源分类器特征维数 | $4096 + 2F$ | $6176 + 2F$（`q=8/24` 为 `4624/8752 + 2F`） |
| 目标亲和向量维数 | 4096（含 2× 重复块） | 4128（`2048` 节点 + `2080` 边） |
| 主模型交付增量（`edge_svec_B`） | 0 B | `16,640` B（`16.25 KB`；`q=8/24`: `4,224 / 37,248` B） |
| 源样本 / 源节点嵌入 / 目标标签 | 0 / 0 / 0 | 0 / 0 / 0（严禁与预测数 $K_0$ 混淆 `K=0` 目标零标签） |

- **流式块缓冲与跨域内存核算**：`q_max=24` 时单块 `NODE_CAP=32768` 的未缩放逐跳累加缓冲 $U$ 需 $32768\times 96\times 8\approx 24$ MiB（再加 `AZ` 临时缓冲与分块图拓扑）。因 `features.py` 原先跨 4 跳保留全部 `parts`，实现时须在完成第 3 跳 `readout` 后**逐块即时计算每图 $C(G)$ 并释放块缓冲**（大图保留跨 tile 边流式 `neighbors()` 逻辑），避免域级常驻大缓冲。
- **Phase 1 磁盘与 Phase 2 `ogbg-molhiv` 并发核算**：详列于 [EXPERIMENT_DESIGN.md §4.1](EXPERIMENT_DESIGN.md)（按精确字节与 TFLOP 公式预算，Phase 2 `ogbg-molhiv` 按峰值 RSS 动态限并发至 `6–8` 进程，严禁依据 GPU 数量臆测 CPU BLAS 耗时）。
- **五大底线**：跨全部数据集统一架构/特征/边交互公式，绝不按数据集或图规模分流；零跨域词表渗透；严格 `K=0` + 五角色 Linux Landlock 拒读实测；先只读 `BLIND FREEZE` 再独立双进程逐字节复算 `rescored=True`。
