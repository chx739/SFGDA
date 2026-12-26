# 实验模板

复制整个目录到同级的新版本目录，替换文档和配置中的“待填版本”，更新[实验台账](../README.md)。每个版本单独登记，保留已封存的历史版本。

**状态**　尚未预注册、未批准、未运行。该目录不包含可运行模型或实验结果。

1. 先按[无源协议](../../docs/source_free_protocol.md)确定研究范围，核验[基线](../../docs/baseline.md)。
2. 在[实验设计](docs/EXPERIMENT_DESIGN.md)登记问题和对照，在[计划](configs/plan.json)登记版本、访问边界与选模规则。未确定的项保持为空。
3. 在[资产清单](datasets/README.md)记录允许公开的来源与摘要，在 `src/`、`scripts/`、`tests/` 实现本版本逻辑、调用入口和合成测试。
4. 按[实验 SOP](../../docs/experiment_sop.md)完成复核、批准和远端验证后更新[结果摘要](reports/SUMMARY.md)和[分析报告](reports/ANALYSIS.md)。

正式报告应写明版本、主方法、运行 ID、复现入口、复核与复算状态和可引用范围。
