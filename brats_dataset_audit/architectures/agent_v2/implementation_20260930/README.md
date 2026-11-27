# Agent V2 实施交付 · 2026-09-30

代码：[/data02/chujingyi/nnUNet-agent-v2](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/README.md)。原仓库继续服务正在运行的 SemanticMissing。

1. [公平比较与完整 test100×15 结果](01_FAIR_COMPARISON.md)：回答 ModDrop、SemanticMissing、Agent 的区别及推荐 baseline。
2. [改了哪些代码、如何整理、验证情况](02_CODE_CHANGES.md)：已实现 P1 与独立 null peer 消融，历史计划其余部分暂不混入。
3. [接下来训练什么、消融矩阵与可运行命令](03_TRAINING_AND_ABLATIONS.md)：训练由用户启动。
4. [完整结果表与配对区间](results_test100/RESULTS.md)：当前 Agent 对 ModDrop 的 missing14 平均提升 0.4460 个百分点，通信净收益仍待 M0/Local-only。

检查证据：[核心及完整 patch](checks_cuda.json)、[实际恢复/推理入口](checks_runtime.json)、[训练设置](fairness_settings.json)、[目录映射](layout_migration.json)、[最终核查](verification.json)。
