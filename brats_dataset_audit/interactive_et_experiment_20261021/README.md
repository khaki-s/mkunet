# LegacyV2 五专家：ET 正负提示与 LLM 实验

核对日期：2026-10-21。基座：nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300。

**当前已下载官方 nnInteractive 和 Qwen，优先执行 [03_PRETRAINED_READY_TO_RUN.md](03_PRETRAINED_READY_TO_RUN.md)：无需重训，先 val80，再固定协议测试 test100。** 手动分步入口为 [run_pretrained_interaction.sh](run_pretrained_interaction.sh)。

若选择训练本项目四模态纠错器，则冻结现有五专家模型，仅用 train320 训练该纠错器。这是另一条路线，不是使用官方预训练模型的必经步骤。

自定义纠错器训练路线命令见 [00_TRAIN320_VAL80_COMMANDS.md](00_TRAIN320_VAL80_COMMANDS.md)。validate_corrector.py 支持两种后端；默认验证，显式 test 模式要求独立名单和已完成的验证协议；两种模式都不更新权重。

1. [01_RUNBOOK.md](01_RUNBOOK.md)：环境、下载、概率导出、纠错器训练、正负点、LLM、补点与撤回的具体命令。
2. [02_ET_EXPERIMENT_AND_REFERENCES.md](02_ET_EXPERIMENT_AND_REFERENCES.md)：ET 病例证据、实验表、指标、文献对应关系与当前实现边界。
3. [inventory.json](inventory.json)：实际检查的 checkpoint SHA256、数据划分、旧评估来源。
4. [validation_et_pilot.csv](validation_et_pilot.csv)：8 个验证集 ET 调试病例，来源为旧 validation_15m 的 epoch 299；正式比较需要重新用 best checkpoint 产生共同起点。
5. [prepare_group.py](prepare_group.py)：调用现有 prepare_case.py 的批量包装；默认只打印命令，加 --execute 才准备 NPZ；不训练、不下载。

## 已准备的清单

| 文件 | 用途 |
|---|---|
| manifests/train32_full.json | 原 train320 中固定 seed=0 抽取 32 例，功能试跑 |
| manifests/train320_full.json | 完整原训练集 |
| manifests/val8_full.json | 有目的选取的 8 个验证调试病例，不能用于无偏总体结论 |
| manifests/val80_full.json | 完整原验证集，选择实验设置 |
| manifests/test100_full.json | 原 100 例测试集，设置固定后的最终评价 |
| manifests/corrector_train32.json | 纠错器试跑输入，指向准备后才生成的 NPZ |
| manifests/corrector_train320.json | 纠错器正式训练输入，指向准备后才生成的 NPZ |

这些清单的原始 MRI 路径已检查存在，train/validation/test 病例归属已核对。尚未产生概率图、交互 NPZ 或纠错器权重。

最初增加实验说明、清单和数据准备包装脚本；随后按执行流程需求增加独立验证入口及合成数据检查。没有修改既有模型结构、安装依赖、下载权重或启动真实数据训练。此目录不是新的模型版本。

已检查：5 组 MRI manifest 可由现有读取器解析；所有原始输入路径存在；说明中的 Bash/JSON 代码块语法；示例中文规则解析；4 个现有 CLI 的 --help；32/8 例准备命令的 dry-run。没有执行真实病例纠错或 Qwen 权重加载，因此这些检查不代表 ET 效果验证。见 [verification.json](verification.json)。
