# BraTS 缺失模态 Agent：代码诊断、15 篇文献与下一步计划

更新日期：2026-09-29。输出位置为本次新建的 `agent_collaboration_review_20260929`，原有计划与实验输出保留。

## 建议阅读顺序

1. [100 test 核对与两版代码分析](01_TEST100_AND_CODE_ANALYSIS.md)：完整输入结果、baseline 的 15 组合、病例配对置信区间、路由分工与通信弱作用的日志证据。
2. [2025–2026 年 15 篇 agent／专家协作文献](02_AGENT_COLLABORATION_15_PAPERS_2025_2026.md)：正式出处、论文链接、公开代码入口、实际协作机制及对当前模型的迁移边界。
3. [Agent V2 代码改进计划](03_AGENT_V2_CODE_PLAN.md)：缺失训练匹配对照、残差初始化、直接修正监督、可拒绝消息、两轮状态更新、旧权重微调与验收标准。

## 当前判断

- 已确认比较集合是相同的 **100 例 test**，与 320 train / 80 val 无交集。
- 完整输入下，Agent 相对 SemanticMoE 的 WT/TC/ET 均值差为 **−0.2548 / −0.1362 / −0.4227 个百分点**。病例 bootstrap 区间均跨 0；不能据此证明优胜或等效。
- 截至证据快照，baseline 的 100×15 已完成；Semantic 和 Agent 尚在运行，未把部分结果写成完整 test100 排名。
- 模态融合路由已表现出区域分工；通信 attention 接近均匀，固定 val patch 删除消息未改变 Dice。下一步先验证通信净收益，再增加复杂度。
- 当前 AgentComm 是从头训练。真正继承已有 SemanticMoE checkpoint 的适配是独立路线，应单列预训练与微调预算。
- 文献共 **15 篇，2025 年 11 篇、2026 年 4 篇**，覆盖指定的 ICCV/ECCV/TMI/NeurIPS/ICML/AAAI。15 个公开仓库均核对了实际源码入口；没有宣称已经复跑论文或验证全部依赖与权重可用。

## 可复核材料

| 文件 | 内容 |
|---|---|
| [local_evidence_snapshot.json](local_evidence_snapshot.json) | 2026-09-29 08:44 UTC 的只读实验、日志与运行进度快照 |
| [full_input_paired_bootstrap.csv](full_input_paired_bootstrap.csv) | 100 病例配对差值与 10,000 次 bootstrap |
| [baseline_summary_by_mask.csv](baseline_summary_by_mask.csv) | baseline 的 15 模式、五个区域/互斥类别统计 |
| [baseline_summary_by_cardinality.csv](baseline_summary_by_cardinality.csv) | 按可用模态数、all15、missing14 的汇总 |
| [fixed_val_patch_interventions.csv](fixed_val_patch_interventions.csv) | 固定验证 patch 的输出/消息干预记录，不是整例 test 评估 |
| [checkpoint_metadata.json](checkpoint_metadata.json) | Semantic / Agent 的 best、final 阶段与通信开关 |
| [cross_model_protocol_check.json](cross_model_protocol_check.json) | 三模型 test15 的病例、输入、GT、TTA 等一致性检查 |
| [paper_catalog.json](paper_catalog.json) | 15 篇论文的结构化元数据及迁移判断 |
| [public_repository_audit.json](public_repository_audit.json) | 公开源码树 SHA、路径、文件数；Puppeteer 单独指定分支 |
| [deliverable_verification.json](deliverable_verification.json) | 本次文档链接、篇数、代码入口及本地源文件指纹核查 |

`audit_local_evidence.py` 和 `verify_public_repositories.py` 是本次证据提取脚本，未训练模型、未执行分割推理。重新运行前应注意它们会刷新同名快照；若要保留本次记录，请先复制到另一个带时间戳的目录。

本次交付是研究分析与代码计划。现有训练/评估源码没有修改，当前 GPU 评估没有被停止或另起任务。后续以完整的 100 test×15 结果判断缺失鲁棒性，以相同缺失训练条件下的 M0 与 local-only 消融判断通信贡献。
