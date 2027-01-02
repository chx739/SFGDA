# v7.1 实现接口分工

生效科学设计见 EXPERIMENT_DESIGN.md 和 configs/plan.json。源训练与盲适配必须使用 CUDA，协调器、独立评分和复算无需 CUDA。任务单线程。禁止静默切换科学逻辑。

工作树为 SFGDA。约定 PYTHONPATH 按 SFGDA-v7.1/src、SFGDA-v7.1/scripts、SFGDA-v7、SFGDA-v7/scripts、仓库根组合。新模块使用独立平面名称，历史 src.* 解析到 SFGDA-v7，原 v7/scripts/common.py 的 save/read/sha/canonical 及 sfgda._arrays.read_npz/write_npz 可复用。新模块不写入旧方法目录。传入 source 标识一律为 benchmark+'/'+str(source_id)，seed 为 int，device 为 'cuda:0' 等字符串或合成 CPU 的 'cpu'。输入顺序为 gid 严格升序，父包为经摘要校验的 main.bin 原始字节。

## 模型（src/v71model.py 及其新依赖）

- fit_aux(graphs, y, base_raw, source, seed, device) 返回 (aux_raw: bytes, diagnostics: dict)。部署新头 schema 及主包绑定由模型作者定义，不得含样本或训练明细。
- validate_aux(aux_raw, base_raw, source, seed) 校验白名单、身份、摘要与有限性，失败抛错。
- predict(graphs, base_raw, aux_raw, source, seed, device) 返回 (arrays, diag)。arrays 仅含 ids int64[N]、scores float64[39,N]、hard uint8[39,N]、keys 字符串数组[39] 及仅用于封存重放的 trace float64[10,N]（原始 f、四个 p、size_prob、四个 Sh），均为 numpy，顺序严格同 plan.keys。诊断必须 JSON 可序列化，含按键映射的 counts（判正数）、主点 u / v / q 和 saturated（是否真正被半径截短）、gate_mean。允许保存用于重放的其他无标签材料，禁止模型、输入与类别。不能用 JSON 存巨型数组。
- replay(arrays, diag) 从未评分的输出核对形状、键与决策，重算决策数量、排序和硬判，验证同分、同轨与共享等价。错误抛出。协调器已检查 ids 与 roster。
- fit_aux 和 predict 返回的诊断均含 compute 字段，至少给出 cuda 布尔值、device 字符串、matmul_count 整数、peak_allocated_bytes 与 peak_reserved_bytes 整数、cuda_ms 浮点数，实际 CUDA 同步后记录。真实任务强制 cuda=true、非零乘法次数/显存/时间。实际物理卡元数据另由运行器登记。

## 调度及封存（scripts/run71.py 及其新依赖）

运行器管理盲阶段、协调器、双评分、批准、验证及最终发布。留出 score 与 rescore 写目录，输出文件独立生成。模型及评分模块由下面接口调用。运行器与评分代码之间的正式边界如下。

- 常量 KEYS 取 tuple(plan['keys'])。BENCHMARKS 顺序同 plan（dataset+'_'+shift）。cell 顺序为 s=0..3、t=0..3 跳过 s==t、seed=0..4。每个评分进程对每个 cell 单独调用 metrics71.score_cell(y, arrays, diag, s, t, seed) 得到确定性的 JSON dict。封存身份、评分收据、重放、读写权限与输入摘要由运行器处理，指标模块不得自己打开业务文件。
- results 是 {benchmark:[cell_dict,...]}。两份独立报告完成并逐字节比对通过后，运行器再调用 metrics71.finish(results, run_id) 返回 (analysis: dict, markdown: str, grid_csv: str, directions_csv: str)。analysis 含 decision（dict，含 valid=True、H1/H2 布尔、H3 分组及 winners）。运行器将返回内容写为 analysis.json、report.md、GRID.csv、DIRECTIONS.csv，登记各自 SHA，另产含 run_id、approval、scoring_approval、freeze、report、artifacts、counts、resources、rescored=True、decision 的 summary.json。诊断与汇总不得含逐图信息。只在验证成功后发布。
- 真实运行前后使用轻量外部签批与完成收据。合成端到端接口按运行器作者定义，可使用受限的仿真模块做流程测试，必须另有真实模型小图和评分测试。CPU 夹具禁止产生成绩，GPU 夹具直接验设备和隔离。
