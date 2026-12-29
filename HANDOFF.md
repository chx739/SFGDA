# SFGDA 新会话交接

本项目开展 **Source-Free Graph Domain Adaptation（SFGDA，无源图域适应，图级闭集二分类，严格 `K=0` 目标标签隔离）** 研究。请以当前仓库为独立工作区，先读 [AGENTS.md](AGENTS.md)、[实验 SOP](docs/experiment_sop.md)、[无源协议](docs/source_free_protocol.md)、[基线登记](docs/baseline.md) 与 [实验总台账](experiments/README.md)。

## 当前进度与已验证资产

1. **已完成并归档五代完整实验（全部经独立 Codex 逐行复核 `PASS` + Landlock 隔离 + `BLIND FREEZE` + `rescored=True`）**：
   - `SFGDA-v1` → `SFGDA-v1.1` → `SFGDA-v2` → `SFGDA-v2.1` → `SFGDA-v3`（详见 [experiments/README.md](experiments/README.md) 与各版本 `README.md` / `docs/DESIGN_DRAFT_CN.md` / `reports/SUMMARY.md` / `reports/ANALYSIS.md`）。
2. **默认外部基线与标准报表**：已固化以 **USBD（KDD '26）** 为默认外部参照，标准输出采用 12 方向 × 6 基准结果表 + `0→{1,2,3}` USBD 原文背景附表（未发表格严格留 `—`，禁外推）。
3. **独立确认池 100% 封锁**：`FRANKENSTEIN`（Node/Edge）、`ogbg-molhiv`（Node/Edge）、`DD`（Node）至今保持零接触、零污染，严禁在未通过 Phase 1 放行门控前读取。

## 核心实证结论与下一阶段（`SFGDA-v4`）切入点

- `SFGDA-v3`（`HOLD_DEV_STOP`）与 `dualenc_scalehop` 读盘探针（`UNREVIEWED_EXPLORATION`）已钉死**“100% 冻结源编码器 + 纯输出层后处理”**的物理天花板（6 基准均值上限 ~67.22%，`NCI1 0→3` 冻结编码器 ROC-AUC 被锁死在 `55.1%–55.9%`）。
- 同时验证了图域偏移中的重要结构性规律：**强结构耦合标签偏移**（`NCI1` $P(Y=1)$ `0.73→0.32`、`PROTEINS` `0.17→0.76`）使传统类别平衡 IM 与混淆矩阵求逆型 BBSE/EM 系统性退化，而无求逆概率均值先验估计（`rawprob_sum`）可在 6/6 基准大幅压低先验 MAE。
- **下一阶段建议方向（`SFGDA-v4`）**：打破 100% 冻结编码器限制，设计**先验感知的无源目标端表征/轻量参数适配**，同时解决 `0→3` 极端图规模偏移下的特征排序坍塌（AUC）与结构耦合标签偏移（Acc），经 Phase 1 全量过关后再解封 Phase 2 确认池。

## 纪律红线

- 本地仅作总控（设计、代码编辑、只读审计、调度与 Git 归档），全部正式训练、单测与独立复核均在远端双卡服务器执行（双卡各 12 进程，单线程 BLAS，Codex 使用 `gpt-6.3-astra ultra`）。
- 严格区分自动运行、直接执行、跳过审查与 Git 推送四类权限；严禁提交 `results/`、检查点、分片或临时日志。
