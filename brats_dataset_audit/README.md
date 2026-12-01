# BraTS 实验与代码文档索引

## 当前工作入口

**2026-09-30：[Agent V2 实施、完整 test100 比较与训练方案](architectures/agent_v2/implementation_20260930/README.md)。**

整理后的代码在 [/data02/chujingyi/nnUNet-agent-v2](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/README.md)，原 `/data02/chujingyi/nnUNet` 保留给正在运行的 SemanticMissing 和历史模型。切换到新目录后再编辑/训练 V2。

| 架构／范围 | 对应文档 |
|---|---|
| nnU-Net baseline、ModDrop、ExclusiveLoss 对照 | [baseline](architectures/baseline/README.md) |
| SemanticMoE、SemanticMissing | [semantic_moe](architectures/semantic_moe/README.md) |
| 原 AgentComm / Local / LoMix | [agent_v1](architectures/agent_v1/README.md) |
| Agent V2 与独立消融 | [agent_v2](architectures/agent_v2/README.md) |
| 数据标签、划分、统计协议 | [shared](architectures/shared/README.md) |

实验数据、审计结果和运行日志统一存放在 [SAM_unet](/data02/chujingyi/data/SAM_unet)，沿用原来的实验子目录和文件名。SAM 导出与三维残差精修使用 [foundation_autoprompt_20261113](/data02/chujingyi/data/SAM_unet/foundation_autoprompt_20261113) 作为默认数据根目录。三维窗口沿用 `windows/<split>/<case_id>/mask_<编号>/<数组名>.npy`，例如 `windows/train/BraTS2021_00006/mask_01/image.npy`。

历史研究：[2026-09-29 的 15 篇协作文献与原 V2 计划](agent_collaboration_review_20260929/README.md)。该日的部分评估状态是冻结快照，最新 complete 结果应读取 2026-09-30 的实施交付。
