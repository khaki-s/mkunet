# LegacyV2 同规模第五专家与交互路线核查（2026-10-26）

当前自动分割起点仍是 `nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300`。
FeatureLocal/FeatureComm 的代码和结果保留为已有消融，不追加这两个方向的新实现。

1. [01_GENERALIST_SIZE_AND_FUSION.md](01_GENERALIST_SIZE_AND_FUSION.md)：新增训练类、真实参数量、现有融合方程，以及为什么只交换线性加权顺序不产生新方法。
2. [02_INTERACTIVE_PAPERS_TRAIN_TEST.md](02_INTERACTIVE_PAPERS_TRAIN_TEST.md)：8篇LLM论文与3个交互依据，逐篇说明训练、测试、提示来源、代码和权重；重点回答非两阶段方法。
3. [03_CODE_AND_COMMANDS.md](03_CODE_AND_COMMANDS.md)：本次交互修复、官方切片框与三维ROI的区别、运行命令和可选纠错器训练。
4. [verification_fullsize.json](verification_fullsize.json)：新训练类的CPU合成数据检查。
5. [verification_interactive.json](verification_interactive.json)：交互接口、训练目标和验证协议的检查记录。

本次没有启动患者数据训练或GPU推理，没有覆盖旧实验结果。新类增加模型规模，真实训练显存和效果待用户实验。交互研究与第五专家扩容分别使用固定基线开展，以便判断改动贡献。
