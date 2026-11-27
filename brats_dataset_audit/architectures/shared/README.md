# 共享数据与协议

固定模态顺序 T1/T1ce/T2/FLAIR；内部标签 0=背景、1=ED、2=NCR、3=ET；区域 WT={1,2,3}、TC={2,3}、ET={3}。

- [原始数据审计与标签依据](../../BRATS2021_3D_NNUNET_CODE_PLAN.md)
- [固定 test100 模态文件清单](../../test100_four_modalities_manifest.json)
- [最新公平训练与评估协议](../agent_v2/implementation_20260930/01_FAIR_COMPARISON.md)
- [严格只读统计代码](/data02/chujingyi/nnUNet-agent-v2/nnunetv2/utilities/brats2021_audit/evaluation/comparison.py)

共享划分为 320 train / 80 val / 100 test；主要结果比较始终使用这 100 test，val 用于开发及模型选择。
