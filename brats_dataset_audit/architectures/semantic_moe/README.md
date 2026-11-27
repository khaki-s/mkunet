# SemanticMoE 与 SemanticMissing

SemanticMoELoss300 是完整四模态专家融合模型；SemanticMissing300 使用同类四专家/区域融合与 ExclusiveLoss，增加显式缺失输入与相同 modality dropout，关闭通信。当前正在训练的 SemanticMissing 保持使用原代码。

- [SemanticMoE 历史设计](../../MOE_SEMANTIC_FUSION_PLAN_20260917.md)
- [原始代码备份](../../semantic_moe_300_code_backup/MOE_SEMANTIC_FUSION_PLAN_20260917.md)
- [当前公平比较与 M0 的角色](../agent_v2/implementation_20260930/01_FAIR_COMPARISON.md)
- [整理后的 SemanticMoE 网络](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/semantic_moe/network.py)
- [共享的 missing-aware 专家实现](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/agent_v1/blocks.py)
