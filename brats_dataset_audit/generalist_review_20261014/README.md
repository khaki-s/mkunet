# BraTS Generalist与通信研究交付（2026-10-14）

**2026-10-15 修复说明：** 用户首次正式训练暴露了五专家 Trainer 指标中 tuple 导致轮末汇总失败的问题；已移除该字段在训练指标中的重复返回，并补测轮末生命周期。原因、验证结果和重跑命令见 [五专家首轮退出修复](fix_20261015/README.md)。下文早期验证记录不包含轮末汇总，不能视为完整训练流程已验证。

**下一步先跑“旧Local＋第五专家”和“旧Comm＋第五专家”，无需先把四专家Comm调到明显胜出。** 与已完成的四专家LocalV2/CommV2构成2×2消融，先回答第五专家是否有用、它是否改变通信收益。新的门控通信是第二批候选，不要求一次跑完全部类。

```bash
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistLegacyLocalV2Loss300
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300
```

沿用原环境、seed=0和300轮预算；完整环境变量、评估命令及其余消融见[实现与训练方案](02_GENERALIST_IMPLEMENTATION_AND_TRAINING.md)。本轮未启动正式训练。

## 已落实的决定

* **SemanticMissing暂不参考。** 当前测试checkpoint只完成164轮；用户后续自行补完。当前结果不用于判定架构优劣或设计新模型。共同joint主干初始化哈希一致，不能把本次差异简单归于seed。
* **现有通信未显示稳定优势。** CommV2相对LocalV2的missing14三区域均值差为−0.072个百分点，病例配对95%区间跨0；这不是“通信一定无意义”的结论。
* **新增的是独立Generalist。** 原joint主干之外的第五轻量UNet读取当前全部可用模态，参与直接监督、五路路由与可选通信。物理输入仍为4槽位及显式4位mask。
* **原类不修改。** 新增6个可发现trainer；共享评估函数仅增加第五列支持，旧四专家导出已做一致性验证。
* **LLM为可选路线。** 当前先验证五专家；空间供需通信、质量校准、模态组合监督等非LLM方向也已整理。

## 文档入口

| 文件 | 内容 |
|---|---|
| [01_RESULT_AUDIT.md](01_RESULT_AUDIT.md) | 训练完成度/初始化/比较资格；目前已完成模型的test100结果 |
| [02_GENERALIST_IMPLEMENTATION_AND_TRAINING.md](02_GENERALIST_IMPLEMENTATION_AND_TRAINING.md) | 已实现结构、实际总loss、6个类、训练与15组合评估命令 |
| [03_COMMUNICATION_MATH_AND_REFERENCES.md](03_COMMUNICATION_MATH_AND_REFERENCES.md) | 原QKV退化推导、论文/源码对应、Gated候选与严格2×2消融 |
| [04_MICCAI2026_29_AGENT_REVIEW.md](04_MICCAI2026_29_AGENT_REVIEW.md) | 用户CSV全部29篇，公开代码核查、优先阅读与限制 |
| [05_LLM_UNET_INTERACTIVE_PLAN.md](05_LLM_UNET_INTERACTIVE_PLAN.md) | 工具式纠错、真正的特征对齐、交互数据/几何/评估计划；未实现 |
| [06_VERIFICATION.md](06_VERIFICATION.md) | 功能、梯度、断点续训、兼容性检查及尚未验证的GPU显存 |
| [07_NEXT_DIRECTIONS_AND_DECISIONS.md](07_NEXT_DIRECTIONS_AND_DECISIONS.md) | 第一批两类的选择依据、结果决策表、非LLM后续方向 |

## 证据与源码

* `analysis/`：固定100病例的比较表与协议记录。早期原始表含SemanticMissing的审计行，正式比较按`eligibility.json`排除它。
* `literature/`：29个官方页面、9篇重点全文、作者仓库固定commit和源码抽查。不是所有论文的“代码链接”都已有实现，文档明确区分。
* `verification/`：随机合成检查的机器结果。6个trainer全部通过，未进行真实数据训练。
* `source_before/`、`evidence/`：修改前源包和哈希；用于审计，旧V2续训仍需匹配它自己的训练指纹。

代码位于`/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/`；公开类注册文件位于`nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py`。
