# Baseline 与缺失训练对照

- 原完整输入 Baseline300：基础四通道 nnU-Net。
- ModDrop300：相同主干，增加与 agent 相同的缺失采样；已经完成 test100×15。
- ModDropLoss300：在 ModDrop 上加 ExclusiveLoss，作为损失匹配对照。

当前定义与公平性：[2026-09-30 比较说明](../agent_v2/implementation_20260930/01_FAIR_COMPARISON.md)。

原始标签及实验背景：[3D 计划](../../BRATS2021_3D_NNUNET_CODE_PLAN.md)。

整理后的公共主干/损失/训练代码：[baseline](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/baseline/trainer.py)；缺失采样 trainer 与 agent 共享 [agent_v1/trainer.py](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/agent_v1/trainer.py)。
