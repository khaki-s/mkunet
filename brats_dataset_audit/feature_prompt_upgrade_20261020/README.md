# 专家特征注入与交互修正：代码交付

日期：2026-10-20。对应用户本轮要求：保留已有消融，新增专家→主干特征注入；实现正负提示局部修正、可选开放权重LLM控制及反馈训练接口。

## 已实现的入口

| 部分 | 入口 | 状态 |
|---|---|---|
| Local五专家＋主干特征注入 | `nnUNetTrainer_BraTSAgentGeneralistFeatureLocal300` | 新训练类，保留原Local类 |
| Comm五专家＋主干特征注入 | `nnUNetTrainer_BraTSAgentGeneralistFeatureComm300` | 新训练类，保留原Comm类 |
| 自有四模态局部修正器 | `interactive/model.py::TorchPromptCorrector` | 复用官方PlainConvUNet；需训练其新权重 |
| 现成三维交互基线 | `interactive/backends.py::NNInteractiveBackend` | 直接调用官方nnInteractive类；需自行安装/下载权重 |
| 文字控制 | `RuleController` / `LLMController` | 同一结构化动作接口；本地Qwen权重接口已留 |
| 离线反馈训练 | `scripts/brats2021_audit_v2/interactive/train_corrector.py` | 模拟多轮点击或人工确认的train反馈；不会由推理自动启动 |

源码根目录为 `/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/`。

## 阅读顺序

1. [01_FEATURE_INJECTION.md](01_FEATURE_INJECTION.md)：原融合机制、新特征路径、数学与训练命令。
2. [02_INTERACTIVE_USAGE.md](02_INTERACTIVE_USAGE.md)：输入坐标、正负点/框、多轮撤回、现成后端、反馈训练。
3. [03_PAPER_AND_IMPLEMENTATION_MAP.md](03_PAPER_AND_IMPLEMENTATION_MAP.md)：顶会论文、官方类、开放权重、哪些是本项目适配。
4. [04_CODE_RETENTION_AND_CLEANUP.md](04_CODE_RETENTION_AND_CLEANUP.md)：旧目录为什么不能删、已有结果对应源代码、快照。
5. [05_EXPERIMENTS_AND_CHECKS.md](05_EXPERIMENTS_AND_CHECKS.md)：消融、验证范围和未完成的真实训练评估。

旧 `brats2021_audit` **保留**，并保存升级前源码快照；原实验类、模型参数和预测结果没有被替换。新增模块有自己的文件夹，已有模型仍可用于最终消融。

本轮没有启动正式300轮训练、test100或下载大模型。CPU功能验证只证明接口、梯度、坐标和生命周期成立；不代表新架构或交互模型已提高真实病例Dice。完整图形标注界面、文本embedding调制decoder、UNet到MLLM语义对齐尚未实现；本版实现的是Python/命令行交互后端和文字工具控制。
