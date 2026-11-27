# 实现验证与边界

**2026-10-15 补充：** 下表为 10 月 14 日实际覆盖范围，未覆盖轮末指标汇总。用户正式训练在首轮结束因 `expert_names` tuple 与 nnUNet collator 不兼容退出，这是检查遗漏。修复及新增的训练/验证/保存流程回归记录见 [fix_20261015](fix_20261015/README.md)。

日期：2026-10-14。**未启动数据集正式训练，未运行新的test100预测，未改写现有模型checkpoint或结果。** 所有优化器检查使用随机合成数据、独立临时结果目录和CPU。

## 1. 已通过的检查

| 检查 | 结果/证据 |
|---|---|
| 6个新trainer可被nnUNet标准发现机制找到 | 全部通过 |
| 每个新类实际构建、计算总loss、反向传播、执行优化器更新 | 有限loss；Generalist有梯度 |
| optimizer包含每个网络参数且无重复 | 通过 |
| 全15种物理mask | 输出有限；缺失专家权重为0；存在专家权重和为1 |
| 缺失专家跳过计算 | forward hook逐一核对调用次数 |
| 隐藏通道不泄漏 | 改变所有被遮蔽通道的数值，输出逐位不变 |
| 全缺失输入 | 明确抛错，不计算空softmax |
| 第五专家权重导出 | 每病例每mask得到3区域×5专家=15行 |
| 门控通信可训练性 | 初始修正恒等；后续Q/K/value/gate梯度非零 |
| Local隔离 | 更改另一个专家状态不改变本专家修正 |
| 零发送者 | attention为0，输出无NaN |
| 阶段续训 | epoch index49、99、119保存恢复，下一步参数逐位一致 |
| 验证干预 | 含移除Generalist输出边与发送边；不记录上次训练残留梯度为验证梯度 |
| 原4专家CSV兼容 | 15个mask导出与修改前函数完全一致 |
| Legacy公式等价 | 混合患者mask、非零修正头下，新4+1模块关闭第五节点与原4节点Comm/Local一致 |

主要机器记录：[generalist_checks.json](verification/generalist_checks.json)、[原公式对照](verification/legacy_control_equivalence.json)。脚本为[verify_generalist.py](verify_generalist.py)、[verify_controls.py](verify_controls.py)。合成网络检查采用64×64×32 patch及缩小joint宽度，不是正式训练或性能评估。

## 2. 实际plans的初始化与参数量

另按真实128×160×112 plans构建网络，不做全patch前向：

| 模型 | 总参数数 |
|---|---:|
| 原CommV2 | 38,626,562 |
| 新Generalist | 40,586,247 |
| 增加 | 1,959,685（约5.07%） |

新旧joint encoder/decoder的训练前SHA256，与已训练baseline日志里的初始化值完全一致。四个旧专家参数在合成构建中逐项相同。实际plans的记录：[full_configuration_initialization.json](verification/full_configuration_initialization.json)。

## 3. 代码完整性

修改前对60个既有Python文件保存哈希并备份源包。原trainer和网络类均未修改；唯一修改的既有Python文件是`brats2021_audit_v2/agent_evaluate.py`中的路由聚合函数，使其能保留第五列。已有4专家输出兼容性已经验证。

新脚本`evaluate_generalist_15_modalities.py --help`已运行；其导入V2命名空间，而旧名称的评估脚本仍导入旧命名空间。证据：[帮助输出](verification/evaluation_help.txt)、[代码变更审计](evidence/source_change_audit.json)。

源文件、论文源码快照与哈希用于后续追踪。文献代码只做下载、阅读和版本核对，没有执行不相关项目的安装脚本或训练任务。PDF解析器安装在`/tmp/brats_research_pdf`，没有改动训练环境依赖。

## 4. 尚未验证的部分

没有进行300轮训练、真实病例新模型推理、完整patch GPU反向/显存峰值测试，因而**不能报告新模型的Dice提升、速度提升或适配32GB卡的保证**。当时6块GPU均已有较高显存占用，本轮使用CPU做有界功能验证。

第一轮用户训练应保留现有batch与patch，记录显存和步时；如必须改变batch，应对所有参与严格比较的模型采用相同变更并单列实验，不把它与旧预算结果混为同协议。

交互式LLM部分没有实现，也没有性能结论。训练后的Generalist分工是否可解释、是否比原模型更鲁棒，需要逐病例/逐mask评估、匹配消融及多seed结果支持。
