# MICCAI 2026：用户清单中29篇agent论文的核查与取舍

核查日期：2026-10-14。范围为你提供的`reference/论文清单.csv`中的29条，并不声称会议全部agent论文恰好29篇。29个官方页面均已读取；与本任务较近的9篇另下载全文并核对CSV的SHA256。没有把网页“Code”链接存在当作完整代码已经发布。

## 1. 全部29篇：任务类型、实际公开代码、可借鉴部分

“源码存在”表示在固定commit的文件树发现Python源文件并抽查README/部分实现；没有安装这些论文的完整依赖、下载全部模型或复现其结果。404只表示本次公开访问不可用。

| 序号 | 论文（官方页面） | 方向 | 作者仓库核查 | 对本任务的启示与限制 |
|---|---|---|---|---|
| 1 | [A Clinical Guideline-Grounded Hybrid Agentic Framework for Holistic Epilepsy Management](https://papers.miccai.org/miccai-2026/0004-Paper2852.html) | 工具编排 | [源码](https://github.com/khoapham154/epi_guide/tree/71904e87730a2955f3be9607aa108521ab26423a)；46个.py，已固定版本 | 模态模型输出结构化证据，再由指南约束协调；适合报告/工作流，不是可微特征通信。 |
| 2 | [A Guideline-Aware AI Agent for Zero-Shot Target Volume Auto-Delineation](https://papers.miccai.org/miccai-2026/0009-Paper5049.html) | 轮廓工具，重点 | [库链接](https://github.com/Oncosoft-Research/OncoAgent)：本次访问失败（HTTP Error 404: Not Found） | 把指南转为3D轮廓操作；可参考文字到执行接口，不证明LLM与UNet特征已经对齐。 |
| 3 | [Agent-Guided Relational Concept Discovery: Toward Interpretable Surgical Margin Assessment](https://papers.miccai.org/miccai-2026/0040-Paper5424.html) | 概念学习 | [源码](https://github.com/nooshinmaghsoodi/cem-qwen-reims/tree/2d9c72d9661a0df6472c38724cf0dea08eb4b282)；4个.py，已固定版本 | 用agent修订概念及权重；可启发语义监督，但REIMS光谱不是MRI体素。 |
| 4 | [An Artifact-Based Agent Framework for Adaptive and Reproducible Medical Image Processing](https://papers.miccai.org/miccai-2026/0049-Paper2038.html) | 工程可复现 | [库链接](https://github.com/MASILab/medimg-agent)：本次访问失败（HTTP Error 404: Not Found） | 产物契约和确定性执行；适合保存每次交互前后mask、参数和坐标。 |
| 5 | [AutoLand: A Data-Efficient Automated Agentic Workflow for Universal Medical Landmark Detection](https://papers.miccai.org/miccai-2026/0082-Paper0716.html) | 模型选择 | [库链接](https://github.com/ChiZai123456/AutoLand)：本次访问失败（HTTP Error 404: Not Found） | 根据物理特征选择工具/网络；适合配置辅助，不能直接当分割网络层。 |
| 6 | [BCER Agent: Reliable Long-Horizon MRI Workflow Execution via Compilation, Artifact Binding, and Bounded Local Recovery](https://papers.miccai.org/miccai-2026/0090-Paper0902.html) | 长流程控制 | [源码](https://github.com/Albertlongzi/BCER/tree/cd0f1cd89102650595faf3a33416ef460d5c8250)；421个.py，已固定版本 | 计划、产物绑定、局部恢复；适合多轮修正会话的状态管理。 |
| 7 | [Can Agents Distinguish Visually Hard-to-Separate Diseases in a Zero-Shot Setting? A Pilot Study](https://papers.miccai.org/miccai-2026/0145-Paper1616.html) | 诊断辩论 | [源码](https://github.com/TruhnLab/Contrastive-Agent-Reasoning/tree/b22a606661b607c2272105f8fc82f7158571a4fb)；12个.py，已固定版本 | 对比仲裁与拒绝无证据结论；不要把多agent投票当可靠的像素GT。 |
| 8 | [ClinLoop: Human-AI Collaborative Agents for Multimodal Breast Cancer Diagnosis Under Incomplete Clinical Data](https://papers.miccai.org/miccai-2026/0173-Paper2960.html) | 缺失模态，重点 | 官方页面未找到公开库链接 | 诊断agent与质控agent协作、人工反馈；可借鉴不确定性触发复核，非分割模型。 |
| 9 | [Colon-Bench: An Agentic Workflow for Scalable Dense Lesion Annotation in Full-Procedure Colonoscopy Videos](https://papers.miccai.org/miccai-2026/0183-Paper1043.html) | 标注流程，重点 | [源码](https://github.com/ajhamdi/colon-bench-eval/tree/9537e490e0fcc60ce1f44a83e8fd69e673ee06f5)；43个.py，已固定版本 | 候选框、跟踪、视觉核验与人工审查；适合交互训练数据构建。 |
| 10 | [CPAgents: Agentic Composite Phenotype Generation for Cardiac Disease Association](https://papers.miccai.org/miccai-2026/0212-Paper0092.html) | 表型发现 | [库链接](https://github.com/LumaLabAI/CPAgents)：本次访问失败（HTTP Error 404: Not Found） | 分析/提出/验证的统计循环；可借鉴消融验证，不直接提供特征融合模块。 |
| 11 | [CURA: Calibrated Uncertainty with Retrieval and Agents for Trustworthy Multimodal Medical Decision Support](https://papers.miccai.org/miccai-2026/0233-Paper2024.html) | 校准与拒绝 | [源码](https://github.com/UNITES-Lab/CURA/tree/cedd57e1e9d1983a2393ee6bcc9b2a2c9ba18a38)；146个.py，已固定版本 | 校准后验及拒答机制；可参考拒绝不可靠修正，但QA保证不能迁移为Dice保证。 |
| 12 | [DermAgent: A Multi-Tool Agentic System for Evidence-Grounded and Traceable Reasoning in Dermatology](https://papers.miccai.org/miccai-2026/0263-Paper0286.html) | 工具与检索 | [源码](https://github.com/YizeezLiu/DermAgent/tree/5da78b3a5a9e73f713e0949a56a1acc167918b23)；58个.py，已固定版本 | Plan-Execute-Reflect及确定性审查；适合指令/结果审计，不是UNet特征对齐。 |
| 13 | [DUCX: Decomposing Unfairness in Tool-Using Chest X-Ray Agents](https://papers.miccai.org/miccai-2026/0319-Paper2160.html) | 偏差审计 | [源码](https://github.com/Nanboy-Ronan/DUCK/tree/24eee2a5151dd5d3a85283832be34555f782c5c7)；55个.py，已固定版本 | 拆分工具选择、流转和推理偏差；可审计不同缺失组合的失败分布。 |
| 14 | [Evo-RAD: Navigating Rare Retinal Disease Diagnosis via Self-Evolving Agentic Retrieval](https://papers.miccai.org/miccai-2026/0360-Paper1081.html) | 检索决策 | [源码](https://github.com/SDH-Lab/Evo-RAD/tree/2340535e96d1e252fb236cf28fd94c976932a06b)；18个.py，已固定版本 | 针对稀有疾病动态改进证据检索；可借鉴难例检索，不能用test标签回灌。 |
| 15 | [FetalAgents: A Multi-Agent System for Fetal Ultrasound Image and Video Analysis](https://papers.miccai.org/miccai-2026/0385-Paper0018.html) | 视觉专家工具，重点 | [源码](https://github.com/birthlab/FetalAgents/tree/d721cd874c4e9a8ad3a69b21cca913051785ae10)；207个.py，已固定版本 | 统一调度分割/测量/诊断工具；可参考独立工具封装而非重训所有专家。 |
| 16 | [From Scanning Guidelines to Action: A Robotic Ultrasound Agent with LLM-Based Reasoning](https://papers.miccai.org/miccai-2026/0406-Paper2814.html) | 具身动作 | [源码](https://github.com/yuan-12138/RUSSAgent/tree/e3683bc2a3d3fe31b634d27083cefb3fa00e14cb)；47个.py，已固定版本 | 指南解释到扫描动作；可参考可执行动作与反馈，不建议先移植机器人RL。 |
| 17 | [Human-In-The-Loop Multi-agent Ventilator Decision Support with Contextual Bandit Preference Learning](https://papers.miccai.org/miccai-2026/0478-Paper0552.html) | 人类偏好 | 官方页面未找到公开库链接 | 结构化拒绝反馈与contextual bandit；可参考交互反馈，分割奖励需另行定义。 |
| 18 | [LongMedBench: Benchmarking Medical Agents for Long-Horizon Clinical Decision-Making](https://papers.miccai.org/miccai-2026/0593-Paper4292.html) | 长会话评估 | [源码](https://github.com/Yanzhen-CN/LongMedBench/tree/05c956b97070fe7839f6051dbf18225cbde5f86b)；52个.py，已固定版本 | 历史记忆与时间顺序评估；可参考多轮提示上下文，不提供mask decoder。 |
| 19 | [MedRAG-SCA: A Retrieval-Augmented Self-correcting Agent for Clinically Compliant Cross-Modality MRI Synthesis](https://papers.miccai.org/miccai-2026/0641-Paper3774.html) | 影像合成，重点 | [库链接](https://github.com/exsinger-hub/MedRAD-SCA)：当前未发现Python实现，不能称完整开源 | 检索指南加多角色critic修正合成结果；可参考错误反馈，不当作缺失模态真实信息。 |
| 20 | [Multi-agent Test-Time Adaptation for Robust Medical Image-to-Image Translation](https://papers.miccai.org/miccai-2026/0680-Paper2376.html) | 测试时适配，重点 | [源码](https://github.com/arco-group/Multi-Agent-TTA/tree/f359dabe1c8ec2776a54d9801472501267edd845)；57个.py，已固定版本 | 预测、监测、选择、更新四角色；先区分推理纠错与改变权重的TTA实验。 |
| 21 | [OPGAgent: An Agent for Auditable Dental Panoramic X-ray Interpretation](https://papers.miccai.org/miccai-2026/0735-Paper0308.html) | 牙科工具 | [源码](https://github.com/Zhaolin-Yu/OPGAgent/tree/466b59396fa21be0d8d2a86fd35adeabbdfde780)；631个.py，已固定版本 | 空间层级工具+共识协调；可参考冲突解决和可追踪工具输出。 |
| 22 | [QCAgent: An Agentic Framework for Quality-Controllable Pathology Report Generation from Whole Slide Image](https://papers.miccai.org/miccai-2026/0838-Paper1286.html) | 局部证据 | [源码](https://github.com/cs-w0r1d/qcagent/tree/af57e36f82083d76089f1ec5ab5ed69edba0f79d)；15个.py，已固定版本 | 按用户检查清单定位WSI证据并反思；适合局部ROI复核与修正日志。 |
| 23 | [Quantify, Collect, and Correct: Evidence-Driven Multi-agent Framework for Critical Evidence Refinement in Emergency Rooms](https://papers.miccai.org/miccai-2026/0843-Paper4233.html) | 证据收集 | [源码](https://github.com/HaoyuCao/QCC_MAS/tree/40986cd66213c2eea2a54fa19911ddf794c0bccd)；25个.py，已固定版本 | 量化证据、补充缺项、核对结论；适合决定是否继续请求交互提示。 |
| 24 | [RACA: Rule-Aligned Collaborative Agents for Evidence-Grounded Breast Ultrasound Classification](https://papers.miccai.org/miccai-2026/0846-Paper2740.html) | 规则约束 | [库链接](https://github.com/Swecamellia/RACA)：当前未发现Python实现，不能称完整开源 | 显式诊断规则与校准；可参考一致性检查，勿当作体素级路由训练公式。 |
| 25 | [SAGEAgent: A Self-evolving Agent for Cost-Aware Modality Acquisition in Multimodal Survival Prediction](https://papers.miccai.org/miccai-2026/0915-Paper0802.html) | 模态获取，重点 | [源码](https://github.com/Chongyu1117/SAGEAgent/tree/abd4a9b79b7a367351f85fe219850bf362b3fc2b)；28个.py，已固定版本 | 根据收益/成本决定是否获取下一模态；可启发推荐补充检查，区别于固定缺失分割。 |
| 26 | [SeedPro: Place Brachytherapy Seeds Like Expert Clinicians via Hierarchical Reinforcement Agents](https://papers.miccai.org/miccai-2026/0930-Paper3635.html) | 层次RL | [源码](https://github.com/Haitao-Lee/SeedPro.git/tree/4f5be8d3c7c0171d56f55ebedddf2c10f9d9fb1e)；11个.py，已固定版本 | 放疗种子布局的层次动作规划；已有真实序列动作，非静态MRI专家注意力。 |
| 27 | [Source-Free Domain Adaptation for Medical Image Segmentation via LLM-Agent Collaboration](https://papers.miccai.org/miccai-2026/0975-Paper4948.html) | LLM纠错分割，最高 | [源码](https://github.com/TianyuZhang-hdu/RaMA/tree/9431d2f992a32ee9766fa744cf17ef6f7c7d287e)；42个.py，已固定版本 | LLM输出空间约束，多个SAM修正并按可靠性自训练；最接近文字/框纠错路线。 |
| 28 | [TissueCodePilot: A Code-Action Agent for AI-Assisted Spatial Tissue Analysis](https://papers.miccai.org/miccai-2026/1062-Paper1741.html) | 代码agent | [库链接](https://github.com/hula-ai/TissueCodePilot)：当前未发现Python实现，不能称完整开源 | 按请求生成可执行组织分析流程；适合离线分析，不能自动成为分割特征学习。 |
| 29 | [TSegAgent: Zero-Shot Tooth Segmentation via Geometry-Aware Vision-Language Agents](https://papers.miccai.org/miccai-2026/1094-Paper0737.html) | 几何视觉语言，重点 | [源码](https://github.com/znshje/TSegAgent/tree/5dea4d347966121a7cdbb18e7a08009af1a2d310)；16个.py，已固定版本 | 多视角渲染+SAM候选+几何/VLM识别；可参考空间绑定，网格方法不能原样用于MRI。 |

## 2. 优先阅读与真正的代码连接点

**RaMA（27）最接近“指出分割不好，再修正”。** 原任务是心脏分割的无源域适配。`src/llm/score.py`把原图与预测叠加图给MLLM，获得分器官评分、FP/FN点；`src/refinement/`调用不同SAM；`src/finetune_target.py`用修正伪标签和评分更新分割模型。这是通过图像、坐标和结果传递信息，不是直接把UNet中间张量送入LLM。其2D、器官定义、评分提示和目标域训练设定均需适配。我们第一阶段只做冻结权重的交互推理，避免把TTA收益混入自动分割结果。

**OncoAgent（2）支持“语言→执行规则→3D轮廓”路线。** 可借鉴指南解析、结构化空间操作；本次作者库公开访问返回404，不能作为可直接运行的复现依赖。论文不证明LLM能凭一句“这里不好”直接优化任意UNet特征。

**FetalAgents（15）支持“调度已有视觉专家”路线。** 仓库含多类视觉工具和外部模型封装，可参考工具输入输出与任务路由。对当前工程更适合把分割、ROI检查、体积测量做成工具，不必把所有专用模型变成语言模型。

**TSegAgent（29）支持“语言必须绑定可靠几何”。** 已检查`mesh_renderer.py`、`predictor.py`、`fdi_classifier.py`：利用多视角与像素—网格关系产生牙齿候选、结合VLM识别。MRI需换成体素世界坐标和切片变换，不能套用牙弓/网格先验。

**ClinLoop（8）、SAGEAgent（25）提供不同缺失模态方向。** 前者区分诊断与质控、用人工确认反馈处理不完整数据；后者主动决策是否获取下一诊断模态。它们可启发“何时请求人工/补充模态”，但不是证明当前四个MRI专家需要相互QKV通信。ClinLoop本次未找到公开仓库；SAGEAgent有实际源代码。

**Multi-Agent TTA（20）与MedRAG-SCA（19）适合纠错闭环研究。** 前者有实际预测/监测/适配代码；后者本次库只发现文档，没有Python实现。两者均不应直接成为当前300轮控制实验的新训练loss。

上述每篇的正式出处见表中官方页面。详细本地证据见[literature](literature/)及[最终核查清单](literature/miccai_review_ledger.json)；早期抓取记录中的pdftotext缺失已用临时目录中的pypdf完成文本提取，原PDF未改动。

## 3. 这29篇不能替代的部分

工具调用型agent论文多数不训练UNet特征到LLM token的映射。如果研究目标是端到端语义对齐，还需Sa2VA/STAMP等自然图像视觉语言分割的代码依据，见[交互与对齐计划](05_LLM_UNET_INTERACTIVE_PLAN.md)。如果目标仍然是自动缺失模态分割，应先做五专家2×2消融，LLM不是前置条件。

不要把LLM自报confidence直接当校准概率，不要让模型声称“缺失的T1ce显示了某征象”，不要用test100人工纠正标签继续训练后仍报告原测试集的泛化提升。交互式推理可以使用测试时用户提示，但须单列交互次数、提示来源与是否更新权重。
