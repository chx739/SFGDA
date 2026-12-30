# SFGDA-v5 · 风险导向实验预注册与全量超参搜索方案（R2）

> **版本状态**：R2 预注册修订稿（完整闭环 R1 Codex 复核 `/tmp/sfgda_v5_design_review_r1.md` 全部 3 项阻断项与高价值补充，待独立 Codex R2 终核 `DESIGN_PASS` 后进入 Tier-1 实现；Phase 2 独立确认池 100% 封锁）。
> **方法设计依据**：[DESIGN_DRAFT_CN.md](DESIGN_DRAFT_CN.md) 与机器可读单源配置 [configs/plan.json](../configs/plan.json)。

---

## 1. 面向四大核心风险的三区块实验架构

全部配置使用统一 11 元强类型规范身份键（整数 `sketch_q`, `k` 与十进制字符串 `alpha_mult`, `l2_reg`, `eta_r` 保持强类型）：
$$
\mathrm{key} = (\text{edge\_mode},\ \text{sketch\_q},\ \text{alpha\_mult},\ \text{l2\_reg},\ \text{aff\_type},\ \eta_r,\ \text{r\_norm},\ k,\ \text{power},\ \text{lap\_rule},\ \text{decision}).
$$

- **Block 1（36 项命名主方法与风险消融对照，`ALIASES`）**：精确解耦四大风险，含新增的同跳对角块消融 **`ctrl_diag_hop_only`** 与固定步长配对 **`ctrl_rw_fixed1` vs `ctrl_sym_lap`**；直接承担 Phase 1 放行门控与论文主消融表；
- **Block 2（504 项全量源端超参搜索，`SRC_GRID`）**：完整笛卡尔积扫描全部源端结构与正则超参（`72` 源模型 × `7` 代表性目标读出）；
- **Block 3（1,008 项全量目标端超参搜索，`TGT_GRID`）**：在主源模型 `M_main` 上完整笛卡尔积扫描目标构图、边混合权重、归一化、邻居数、相似度幂次、扩散算子与决策规则。
  > 明确声明：Block 2 与 Block 3 是以主锚点为中心的**条件切片搜索**（`src_grid` 固定主目标参数，`tgt_grid` 固定主源参数），并非 `72 × 1,008` 全联合笛卡尔积。

**精确去重规模与规范 ASCII JSON SHA-256（排序无尾换行，类型严格匹配）**：
- `ALIASES`（36 项对象）：`6a73330db25d7aa3422602c861e1d5fef7f0ff06342b9e62cc2471ba1ab700f4`
- `SRC_GRID`（504 项有序集）：`2ef9916c80fd7cbbe6063e91227032a1facfe9e734a3f8bff2b42774bac184f7`
- `TGT_GRID`（1,008 项有序集）：`2cceb59ffb8331d13fbfa95647d00d8992e190403ece3c7091a59f5c5dac7e5a`
- **Phase 1 去重并集 `ALL_KEYS`（1,528 项）**：`57e139fc9ba324d2300f6ca2a9438a9a5ecba33b79481aed9ca6593b094f899b`
- **单模型可晋升子集 `ELIGIBLE_PROMOTION_KEYS`（1,526 项，剔除 2 项双模型诊断键 `rff4_edge_M_from_main`）**：`127ac04768bcdef18c365c77284c89d143fc9ce7ebdd39d0f5e559d2b9f01d00`
- **Phase 2 确认池精简锁定集 `CONFIRM_KEYS`（23 项，`5` 源模型）**：`e602bf912339dac2ecbe7f8a78d21c8ff4ba0cc8959a5fd84a4a7659317cbe06`
- **Phase 1 共享计算分解（非乘积）**：每源-种子单元 **`76`** 个唯一源模型（120 单元合计 `9,120` 次凸拟合）；每迁移 **`157`** 次唯一 kNN 嵌入构图、**`802`** 条去重连续分数轨、**`1,528`** 条逻辑配置（360 迁移合计 `550,080` 条逻辑评测行）。

---

## 2. Block 1：主方法与 35 项风险导向消融对照（固定 `k=10, cos2, rw_ray_2.0` 除非另注）

### 2.1 主方法与历史同跑基准（7 项）

| 别名 | 11 元规范键核心配置 | 作用与对标锚点 |
|---|---|---|
| **`V5_default`** | `mod_sum, q=16, α=1.0, λ=1.0, rff4_edge_M, η_r=1.0, bounded_1, fixed_k0` | **唯一预注册主方法**（门控主归属项） |
| `V5_default_zero` | 同上，决策改为 `zero_thresh` | 剥离 `fixed_k0` 与 `g>=0` 决策差异 |
| `ctrl_v31_frozen_f` | `none, q=0, none, zero_thresh` | 同跑冻结 V3.1 基线（历史参考 `68.41% / 71.37%`） |
| `ctrl_v31_single_g` | `none, q=0, rff4, 10, cos2, rw_ray_2.0, zero_thresh` | 同跑 V3.1/V3.2 单图基线（历史参考 `69.31% / 72.79%`） |
| **`ctrl_v31_fixed_k0`** | `none, q=0, rff4, 10, cos2, rw_ray_2.0, fixed_k0` | **同跑 V4 最强零参基线**（历史参考 `69.43% / 72.79%`，48 项 `72.04%` / `33/48`） |
| `ctrl_v31_k15_zero` | `none, q=0, rff4, 15, cos1, rw_ray_2.0, zero_thresh` | 同跑 V3.1 最强 AUC 基线（历史参考 `69.22% / 72.86%`，`30/48`） |
| `ctrl_v31_k15_k0` | `none, q=0, rff4, 15, cos1, rw_ray_2.0, fixed_k0` | V3.1 `k=15, cos1` 叠加零参 `fixed_k0` 强基线 |

> **4 块 `rff4` 基准声明**：`rff4` 为本版本唯一锁定参考亲和几何；在 $10^{-12} < \|t_h\|_2 \le |V|\cdot 10^{-12}$ 窗口内与旧 8 块 `rff_only` 可产生有限余弦差，且微小浮点差在平局边界亦可能互换近邻，故 `ctrl_v31_*` 以本次同跑为准，与 `sfgda-v31-phase1-02` 的对照记为只读诊断。

### 2.2 冻结源表达力 6-向对照（5 项 + `ctrl_v31_frozen_f`）

| 别名 | 源模型 | 检验问题 |
|---|---|---|
| `ctrl_v5_frozen_f` | `mod_sum, q=16, α=1.0, λ=1.0` | **风险 1a**：单靠 $C_{\mathrm{mod\_sum}}$ 能否直接抬升冻结源 Acc 与 ROC-AUC？ |
| `ctrl_diag_hop_only_frozen_f` | `mod_sum_diag, q=16, α=1.0, λ=1.0` | **R2 新增**：冻结源阶段，跨跳非对角交互 $C_{hh'}$ 相对仅同跳对角块 $C_{hh}$ 的净贡献 |
| `ctrl_mod_deg_frozen_f` | `mod_deg, q=16, α=1.0, λ=1.0` | **风险 2a**：活跃度归一在冻结源阶段能否缓解 `Edge` 偏移尺度漂移？ |
| `ctrl_raw_adj_frozen_f` | `raw_sum, q=16, α=1.0, λ=1.0` | **风险 1e**：冻结源阶段模块度中心化 vs 原始邻接 $A$ |
| `ctrl_raw_deg_frozen_f` | `raw_deg, q=16, α=1.0, λ=1.0` | 补全源端 `(模块度 vs 原始 A) × (边求和 vs 活跃度归一)` 精确 2×2 表 |

### 2.3 风险 1：2×2 解耦、跨跳消融与任务感知谱权重 5-向对照（14 项）

| 别名对（`_k0` / `_zero`） | 配置说明 | 精准证伪目标与依赖契约 |
|---|---|---|
| `ctrl_edge_cls_only_{k0,zero}` | 源用 `M_main`，目标图仅用 `rff4`（$\eta_r=0$） | 隔离“源分类器加边交互”纯收益 |
| `ctrl_edge_aff_only_{k0,zero}` | 冻结分用 `base_v31` ($f_{\mathrm{v31}}$)，目标图复用同源/同种子 `M_main` 的 `W` (`rff4_edge_M_from_main`) | **双模型内部诊断项（严禁入主包与严禁晋升确认池）**：强制校验两包同源/同种子/同 `input_spec`/`encoder_spec`，缺失或失配 fail-closed；用 `base_v31` 的 $f$ 重算 $\rho, \gamma, K_0$；**$W$ 与 $f$ 解耦缓存，严禁仅按 $W$ 缓存 $g$**。与上三项在两种判决下均做配对差分中差分（DiD） |
| `ctrl_diag_hop_only_{k0,zero}` | 源与目标改用 `mod_sum_diag`（跨跳块清零） | **R2 新增**：检验跨跳边交互 $C_{hh'}$ ($h\neq h'$) 相对纯同跳块 $C_{hh}$ 的端到端净收益 |
| `ctrl_aff_iso_{k0,zero}` | 目标图用各向同性等平方质量 $M_{\mathrm{iso}}=\sqrt{\|B\|_*/64}\,I$ | 检验 $B$ 的方向信息是否优于无方向等质量边相似度 |
| `ctrl_aff_rot_{k0,zero}` | 目标图用同谱 Haar 正交旋转 $M_{\mathrm{rot}}=QMQ^\top$ | 检验逐一保持全部 64 特征值时，对齐 $B$ 特征子空间的因果增益 |
| `ctrl_aff_scalar_{k0,zero}` | 目标图边块退化为 1 维有界标量边分 $s_E/\sqrt{1+s_E^2}$ | 实证检验矩阵 $R(G)=MC(G)M$ 是否真优于 1 维标量边分 |
| `ctrl_aff_r_unit_{k0,zero}` | 目标图边块改用 `unit(svec(R))` | **风险 2b**：检验尺度不变归一化能否消除 `0→3` vs `3→0` 饱和不对称 |

### 2.4 风险 1e / 风险 2a / 配对拉普拉斯消融（10 项）

| 别名对（`_k0` / `_zero`） | 配置说明 | 精准证伪目标 |
|---|---|---|
| `ctrl_raw_adj_{k0,zero}` | `raw_sum` 端到端 | 检验模块度中心化相对原始邻接 $A$ 的端到端增益 |
| `ctrl_mod_deg_{k0,zero}` | `mod_deg` 端到端 | **风险 2a**：检验活跃度归一在 `PROTEINS_edge` 与极端规模偏移上的收益 |
| `ctrl_raw_deg_{k0,zero}` | `raw_deg` 端到端 | 补全端到端 2×2 消融（仅限 Dev；Phase 2 确认池不含 `raw_deg`，相关 2×2 结论严格限定在 Dev） |
| `ctrl_rw_fixed1_{k0,zero}` | 主模型配固定步长 `rw_1.0` | **R2 新增配对基准**：在完全相同固定步长 $\gamma=1.0$ 下与 `ctrl_sym_lap` 公平对比 |
| `ctrl_sym_lap_{k0,zero}` | 主模型配固定步长 `sym_1.0` | 对标 `ctrl_rw_fixed1` 检验 `rw` 常数保持优势（不与自适应 `ray_2.0` 混比） |

---

## 3. Block 2 & Block 3：全量超参搜索设计（仅限 Phase 1 Dev）

### 3.1 Block 2：全量源端超参搜索（`SRC_GRID`，72 源模型 × 7 评测 = 504 项）

- `edge_mode` $\in\{\text{mod\_sum}, \text{mod\_deg}\}$ (`2`) × `sketch_q` $\in\{8, 16, 24\}$ (`3`) × `alpha_mult` $\in\{0.25, 0.5, 1.0, 2.0\}$ (`4`) × `l2_reg` $\in\{0.5, 1.0, 2.0\}$ (`3`) = **`72`** 源模型。
- 每个源模型均在固定目标锚点 `(k=10, cos2, rw_ray_2.0)` 上评测 7 条线：`frozen` (`zero_thresh`) + `{rff4, rff4_edge_M(1.0, bounded_1), rff4_edge_M(1.0, unit)} × {fixed_k0, zero_thresh}`。

### 3.2 Block 3：全量目标端超参搜索（`TGT_GRID`，1,008 项）

- 在主源模型 `M_main` 上做完整笛卡尔积：`9` 目标嵌入（`(rff4, 0.0, none)` ∪ `{rff4_edge_M} × {0.25, 1.0, 2.0, 4.0} × {bounded_1, unit}`）× `k ∈ {5, 10, 15, 25}` (`4`) × `power ∈ {cos1, cos2}` (`2`) × `lap_rule ∈ {rw_0.5, rw_1.0, rw_2.0, rw_ray_1.0, rw_ray_2.0, rw_ray_3.0, sym_1.0}` (`7`) × `decision ∈ {fixed_k0, zero_thresh}` (`2`) = **`1,008`** 项。

### 3.3 探索排名与 Phase 2 晋升资格分离（闭环 R1 阻断项 #3）

- **全量探索冠军（`V5_DevBest_All1528`）**：在全部 `1,528` 项中按 72 项等权均值 `Fraction` Accuracy 降序 → 72 项 ROC-AUC 降序 → 强类型规范键升序选出，仅作开发探索披露，**严禁直接放行或晋升**；
- **单模型可晋升候选（`V5_DevBest_Eligible1526`）**：仅在 `1,526` 项**单源模型配置**（显式剔除双模型诊断键 `ctrl_edge_aff_only_{k0,zero}`）中按相同精确序选出。即便如此，该项亦**绝不触发自动放行**——仅当 Phase 1 结束后由总控另行预注册锁定该单一配置并签发独立 Phase 2 批准凭证时，方可作为最多 1 项显式标注的探索候选随 23 项确认对照共同盲测。

---

## 4. 精确算力/内存/磁盘公式、诊断与完整五分支放行门控

### 4.1 精确资源核算与分阶段范围（修正 R1 估算偏差）

- **Phase 1 开发集**（`6` 基准 × `4` 源 × `5` 种子 = `120` 单元，`360` 迁移；全为单线程 CPU BLAS 计算，**不以 GPU 数量承诺耗时**）：
  - **源模型包磁盘**：76 模型 × 120 单元中仅原始 `float64` 权重（`4096 + D_e`）即占约 `466.3 MB` + `144,000 × mean(F)` 字节（另含 JSON 头与截距），故预算 **`0.6–0.9 GB`**；
  - **盲适配输出磁盘**：每迁移存 `802` 条去重 `float64` 连续分数轨 + `1,528` 条按行位打包布尔判决（`np.packbits`），原始体积公式为 `6,416·n + 1,528·ceil(n/8)` 字节/迁移（外加索引、诊断与只读 `BLIND FREEZE.json`）。平均 `n ≈ 650–800` 时 360 迁移原始约 **`1.6–2.0 GB`**（`savez_compressed` 约 `0.8–1.2 GB`），在 `/root/autodl-tmp` 充裕空间内按实测基准核算。
- **Phase 2 独立确认池（100% 封锁）**：
  - 获独立二阶段批准后，仅在确认集源域上**重新拟合 `5` 个确认源模型**（`none`, `mod_sum`, `mod_sum_diag`, `mod_deg`, `raw_sum`，及可选最多 1 项另行预注册的单模型候选），仅评测并封存 **`23` 项精简锁定对照**（+ 可选 1 项）；
  - **`ogbg-molhiv` 峰值 RSS 护栏**：$N_S \approx 10,282$、$p \approx 6,200\text{--}6,400$ 时，`primal` 逻辑回归单进程需存 `X` 与加权副本（各 ~`520 MB`）、`H` 与 Cholesky 因子（各 ~`325 MB`）及中间缓冲，合计峰值约 **`1.6–2.2 GB`/进程**、单步牛顿约 `0.92 TFLOP`。实现时须先在合成同规模形状上基准测 RSS，对 `ogbg-molhiv` 按峰值 RSS 限并发至 **`6–8` 进程**（采用分块对称 Gram 累加与经校验的原地 Cholesky），严禁盲目开 18 进程导致 OOM。

### 4.2 必报机制诊断量与统计严谨性声明

- **盲侧无标签诊断**：源 $\alpha_{\mathrm{effective}}$、$\|B\|_F$、$\|B\|_*$、$B$ 有效秩 $\operatorname{tr}(|B|)^2/\|B\|_F^2$ 与正/负特征值能量比（当 $B=0$ 时上述比值显式标 `null` 禁除零）；按迁移方向（如 `0→3` vs `3→0`）分层的目标 $\|R(G)\|_F$ 5%/50%/95% 分位数、活跃平均度 $\bar d_{\mathrm{active}}$、$r(G)$ 平方范数占比均值、`rff4` 近阈值（`1e-12`）触发计数、近邻边界平局计数、相对 `rff4` 的 top-10 Jaccard 重叠率（空邻域显式标 `null`）、瑞利商 $\rho$/步长 $\gamma$ 及 `fixed_k0` 跨越同分块的批次数占比。
- **封存后评分与统计声明**：严格按 5 种子均值再 72 项（或 24 项 PROTEINS）等权均值精确 `Fraction` 汇总；ROC-AUC 按正负样本对胜率（平局记 `1/2`）精确 `Fraction` 计算，若目标分片出现单类则严格判定无效并阻断；同步报告两种决策下的 2×2 DiD、`sym_1.0` vs `rw_1.0` 配对差、相对 `ctrl_v31_k15` 的 AUC 稳健性、逐种子配对差与留一数据集稳健性（显式说明 360 次迁移共享源/目标域与种子，不作独立同分布显著性误用）。USBD（KDD '26）与 48 项 15 方法包络线仅作分轨道外部背景参照，未发表单元格留 `—`，严禁混算子集均值。

### 4.3 完整五分支 Phase 1 放行门控（精确 `Fraction`，与 `configs/plan.json` 逐条一致）

设本次同跑中：$A_{\mathrm{ref}} = \max(\mathrm{Acc}(\text{ctrl\_v31\_single\_g}),\ \mathrm{Acc}(\text{ctrl\_v31\_fixed\_k0}))$，$U_{\mathrm{ref}} = \mathrm{AUC}(\text{ctrl\_v31\_fixed\_k0})$，$P_{\mathrm{ref}} = \mathrm{Acc}_{\text{24PROT}}(\text{ctrl\_v31\_fixed\_k0})$。定义公用准入谓词：
$$
\mathrm{pass}(x) \iff
\left(\mathrm{Acc}(x) - A_{\mathrm{ref}} \ge \frac{25}{10000}\right)
\land \left(\mathrm{AUC}(x) - U_{\mathrm{ref}} \ge \frac{20}{10000}\right)
\land \left(\mathrm{Acc}_{\text{24PROT}}(x) - P_{\mathrm{ref}} \ge -\frac{50}{10000}\right).
$$
严格按以下顺序取**第一条命中分支**（边界等号通过 $\ge$ 准入，但严格 `>` 比较在平局时为 `False`；任何 `DevBest` 均不可覆盖门控）：

| 优先级 | 条件 | 裁决代码 |
|---:|---|---|
| 1 | `valid != True`（不完整、未验证、隔离失败、数值/单类异常、哈希不符或 `rescored != True`） | **`INVALID_RUN_BLOCKED`** |
| 2 | `pass(V5_default)` 且 $\mathrm{Acc}(\text{V5\_default})$ **严格大于** `ctrl_edge_cls_only_k0`、`ctrl_aff_iso_k0`、`ctrl_aff_rot_k0`、`ctrl_raw_adj_k0` 四项 | **`RELEASE_V5_FULL_TO_PHASE2`** |
| 3 | `pass(ctrl_edge_cls_only_k0)` | **`RELEASE_EDGE_CLS_ONLY_HOLD_AFF`** |
| 4 | `pass(ctrl_mod_deg_k0)` 且 $\mathrm{Acc}(\text{ctrl\_mod\_deg\_k0}) > \mathrm{Acc}(\text{ctrl\_raw\_deg\_k0})$ | **`RELEASE_MOD_DEG_CANDIDATE_HOLD_SUM`** |
| 5 | 其余情形 | **`HOLD_DEV_STOP`** |

> 任何放行裁决均**不自动解锁 Phase 2**：打开 `FRANKENSTEIN` / `ogbg-molhiv` / `DD` 必须另行签发绑定 Phase 1 `summary.json` 64 位小写十六进制 SHA-256 的仓库外二阶段批准凭证。
