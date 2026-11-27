# Agent V1：原始一轮通信

对应 AgentCommLoss300、AgentLocalLoss300 与已有 LoMix 开关，保留原算法用于消融。

- [缺失 agent 原始设计](../../MISSING_MODALITY_AGENT_CODE_PLAN_20260923.md)
- [原实现记录](../../MODALITY_AGENT_IMPLEMENTATION_20260923.md)
- [2026-09-29 文献与诊断](../../agent_collaboration_review_20260929/README.md)
- [最新完整 test100 结果](../agent_v2/implementation_20260930/results_test100/RESULTS.md)
- [整理后的代码](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/agent_v1/network.py)

原 checkpoint 继续使用原仓库做推理与恢复；新目录保留相同参数键及旧导入兼容层，供新的独立消融使用。
