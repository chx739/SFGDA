# 基线登记与可比性

本页登记已核验的参考基线与协议差异，作为 `SFGDA-v1` 及后续版本的统一对照依据。所有主比较必须在同一划分、同一数据权限与统一独立复算下完成；公开论文数值仅作背景参考，不直接替代同协议复现成绩。

## 1. USBD (KDD '26) — 源端协同蒸馏基线

- **论文来源**：Yingxu Wang, Kunyu Zhang, Mengzhu Wang, Siyang Gao, Nan Yin. *USBD: Universal Structural Basis Distillation for Source-Free Graph Domain Adaptation*. KDD '26, pp. 5125–5136, DOI `10.1145/3770855.3817842`。
- **官方代码**：`https://github.com/wyxwyx46941930/USBD`，核对提交 `ff58f935297589c450203cdbc85fe10abea0522b`（核对日期：2026-12-26）。
- **任务与评价口径**：
  - 图级闭集分类；TU 数据集报 Accuracy (%)，`ogbg-molhiv` 报 ROC-AUC (%)；5 次独立运行均值±标准差。
  - 结构偏移按节点数（`node_*`）与边数（`idx_*`）各切 4 域 `0..3`；原文 Table 2/4/5 仅报 `0→1, 0→2, 0→3`（3 方向），Table 3 消融报 `Mutagenicity` 双向 6 方向。
  - 官方代码 `main.py` 对单域 `.npy` 索引未打乱按 80%/10%/10% 切分，用全目标 `all_idx` 计算目标指纹、在后 10% `test_idx` 上评测。
- **权限与交付核验（论文与代码实质差异）**：
  - 论文 §3.1 声称仅交付源模型 $f_S$，但论文 §3.3、Algorithm 1 与代码均未使用预训练源模型 $f_S$；实际由源端在原始带标签源图 $\mathcal{D}_S$ 上运行双层蒸馏，向目标端交付带标签合成图基 $\mathcal{S}_{\text{syn}}=\{(A_k, X_k, Y_k)\}_{k=1}^K$（`generator_state`）与谱锚点。
  - 目标端从目标无标签图仅提取 1 个全局标量 $\bar{\mathcal{E}}_T$，随后**从随机初始化重新训练**推理 GNN。
- **官方代码已确认缺陷**：
  1. 仓库缺失 `losses` 模块（`meta_trainer.py` 无法导入）及 `idx/*.npy` 划分文件，仅硬编码 4 个数据集，未设置随机种子，原仓不可直接运行。
  2. `models/gnn.py` 中 `GINConv` 忽略 `edge_weight`，而 `synthetic/generator.py` 用硬阈值生成离散 `edge_index`，导致默认 GIN 骨干下 $\mathcal{L}_{\text{sem}}$ 对结构参数 $\Theta_k$ 梯度恒为零。
  3. 论文与代码默认超参及核函数多处不一致（`hidden_dim` 128 vs 64，`inner_steps` 20 vs 50，`adapt_epochs` 20 vs 200，高斯核 vs L1 核）。
  4. Table 4/5 中 `DD` 数据集的非 SFDA 基线数值小数点后逐位相同，疑似直接转抄历史表格。
- **可比性判定**：
  - **协议类别**：源端可控协同设计（Source-Controlled SF-GDA）。
  - **与 `SFGDA-v1` 的关系**：二者均允许源端按方法训练并交付模型包；但 `SFGDA-v1` 仅交付冻结模型参数与单个标量 $\widehat{\rho}$，**不交付任何合成源图或源标签**，隐私与信息交付边界严格严于 USBD。
  - **对比口径**：公开表格数值仅列为背景参照（注明原文 `0→{1,2,3}` 口径）；正式主比较以同划分、同骨干（3 层 GIN，`hidden_dim=128`）、同随机种子、同独立复算管线下的实测对照为准。

## 2. 同协议内部对照基线（`SFGDA-v1` 固定主对照）

在相同划分（`data/*.npy`）、相同 3 层 GIN/GINE 骨干（`hidden_dim=128`）、相同 5 种子与严格 `K=0` 盲评分下固定纳入以下对照：

| 对照键 | 说明 | 检验目标 |
|---|---|---|
| `plain_source_gin` | 常规仅交叉熵训练的源模型，目标端冻结直测 | 排除“收益仅来自源端额外结构正则” |
| `joint_frozen_id` | 按式 (12) 联合训练源模型，目标端冻结 $M=I_d$（等价 $\rho=0$） | 隔离目标端度量校准本身带来的净增益 |
| `ig_direct_rho1` | 联合训练源模型 + 目标端保度换边估计 $\widetilde M$ + 强制 $\rho=1$ | 检验直接校准的上限与负迁移风险 |
| `ig_source_ce_rho` | 联合训练源模型 + 目标端 $\widetilde M$ + 源端交叉熵选择 $\rho$ | 对照源端目标函数（交叉熵 vs 净纠错率） |
| `ig_full_netcorr`（主方法） | 联合训练源模型 + 目标端 $\widetilde M$ + 源端净纠错率选择 $\widehat{\rho}$ | 唯一预注册主方法 |
| `ig_no_base_branch` | 去掉常规分支 $b_c(G)$ 的纯几何分类器变体 | 检验几何项自身判别力，防 $W\to 0$ 假稳定 |
| `ig_shortcut_eq5` | 使用固定节点属性/0-hop 快捷势差式 (5) 替代完整 GNN 图势式 (2–4) | 对照完整 GNN 图势 vs 无回流外生势（检验真伪捷径与计算效率） |
| `ctrl_random_nonedge` | 同等前向预算下，随机非边对比替代保度 2-edge 交换 | 检验是否需要保度比较 |
| `ctrl_masked_edge` | 同等前向预算下，常规遮边预测替代保度 2-edge 交换 | 检验简单连边预测是否同样有效 |
| `ctrl_random_rot_metric` | 将 $\widetilde M$ 保持相同特征值谱做随机正交旋转 $Q^\top \widetilde M Q$ | 检验各向异性方向本身而非谱范数缩放是否有效 |

## 3. 默认基线与结果展示规范

- **默认对比基线**：后续版本默认以 **USBD（KDD '26）** 作为外部主对比基线（同步对照同协议内部冻结源基线与组件消融）。同划分实测复现优先；公开论文 Table 2 / 4 / 5 仅含 `0→{1,2,3}`（且 `PROTEINS` 未测 Node/Edge 结构偏移），仅作背景参照并显式标明未测项 `—`，严禁编造或混算。
- **数据集与指标口径**：数据集写全名（`Mutagenicity`、`NCI1`、`PROTEINS`、`FRANKENSTEIN`、`DD`、`ogbg-molhiv`），按 `Node`（`node_*`）与 `Edge`（`idx_*`）并列。TU 数据集主报 Accuracy %（同步报告 ROC-AUC %），`ogbg-molhiv` 主报 ROC-AUC %。先在方向内汇合配对种子，再等权汇总 12 方向。
- **固定十二方向结果表格式**：所有方法 README、汇总报告与聊天汇报默认采用 [experiments/_template/reports/SUMMARY.md](../experiments/_template/reports/SUMMARY.md) 规定的十二方向表（`0→1` 至 `3→2`，表尾依次列 **`<版本> 统一最优`**、**`<版本> 默认`**、**`USBD`**、**`相对 USBD`**、**`胜出方向`** `x/12`），预注册默认主结果与全量超参搜索事后统一最优分列，绝不混算不同数据集或不同协议总分。
