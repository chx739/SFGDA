# SFGDA-v2 预注册实验设计

> **对应定稿设计**：[DESIGN_DRAFT_CN.md](DESIGN_DRAFT_CN.md)（已通过两轮独立 Codex 数学与协议审计 `ctx_99a7dab5e80d` & `ctx_bc5a746101f7` 并逐项闭环 R3 全部意见）
> **状态**：已锁定预注册配置（[plan.json](../configs/plan.json)），进入 Tier-1 代码实现、合成与 SOP 隔离单测、独立只读源码复核 `PASS` 及 Phase 1（`Mutagenicity` Dev）执行流程。

## 1. 唯一预注册主方法与严格权限边界

- **唯一主方法**：`v2_full`（`Scale-Decoupled GIN` + 面向离散敏感性先验集 $\Pi_{\mathcal G}$ 的 `P3-Gate` 成对决策–成对胜率选择器）。
- **源端交付白名单（严格 $K=0$）**：最终冻结模型张量、BN 缓冲（含源全批双精度总体 `Graph-BN` 矩）、`input_spec`（`{input_dim, vocab_tokens, has_node_attributes, degree_feature_dim}`）、`p3_head`（9 个标量系数 $\widehat\theta\in\mathbb R^8,\ \widehat c\in\mathbb R$）、`config`、`sha256_manifest`。各受限对照使用独立最小权限交付包；严禁交付源图、合成源图、源先验、原型或临时折状态。
- **目标端盲适应**：单域无标签 `.npz` 分片 + 交付包，Linux Landlock 拒读源数据与全部 `.txt` 标签，零目标反向传播、零伪标签、零目标早停。

## 2. 架构、训练与选择锁定超参

- **共享编码器**：3 层 GIN，`hidden_dim=128`，`dropout=0.0`，每层 `Linear -> ReLU -> Linear -> ReLU -> Node-BatchNorm1d`；输入为单源词表 + OOV + 2 维规范度特征。
- **双路径读出**：
  - 不变路径 $f_{\text{inv}}$：`[mean, attn, max(-inf init)]`（384 维）→ `Linear(384,128) -> LayerNorm(128,1e-5) -> ReLU -> Linear(128,128) -> F.normalize(1e-12) -> Linear(128,2)`（精确 `+66,434` 有效参数）。
  - 广延路径 $f_{\text{ext}}$：`sum`（128 维）→ `Linear(128,128) -> Graph-BatchNorm1d(128) -> ReLU -> Linear(128,128) -> F.normalize(1e-12) -> Linear(128,2)`（`33,538` 有效参数）。
- **源训练**：Adam（`lr=1e-3, wd=1e-12, batch_size=32, max_epochs=100`，singleton 末批丢弃），$\lambda_{\text{inv}}=\lambda_{\text{ext}}=0.5$，90%/10% 源内验证选 $E^\star$（Acc → CE → 最小 epoch），全源重训 $E^\star$ 轮后双精度重算源图级总体矩；源内按节点数与边数各分 3 互斥群做 6 折折外拟合 8+1 类平衡岭回归（$\lambda_h=0.01$，L-BFGS `1e-10`），单源任务固定 8 次神经训练。
- **目标选择（`P3-Gate`）**：离散网格 $\mathcal G=\{0,0.001,\dots,1\}$，$\tau_\Pi=2.0$，$\varepsilon=0.05$，双下界 $L_j^{\text{Acc}}>10^{-12}\land L_j^{\text{pair}}>10^{-12}$，字典序最大化 $(L_j^{\text{Acc}}, L_j^{\text{pair}})$（平局 `inv > var > both`），端点或无胜出臂精确回退 $a_0$。

## 3. 19 项消融与因果对照 + 4 行放行决策表

完整 19 项变体定义（含等参 `ctrl_sum2_bn_matched` / `ctrl_sum2_ln_matched` / `ctrl_inv_bn_matched`、零增参 `ctrl_jk_fixed`、`ref_plain_gin`、`ref_frozen_joint`、`ref_plain_p3` 及 7 项选择器匹配对照）、6 组可观测机理诊断、7 项合成/SOP 负测试及 4 行确定性放行决策表见 [DESIGN_DRAFT_CN.md §4–§5](DESIGN_DRAFT_CN.md) 与 [plan.json](../configs/plan.json)。Phase 2（`NCI1`、`PROTEINS`）保持 100% 封锁，仅在 Phase 1 全部通过且无简洁性否决后一次性联合盲封存执行。
