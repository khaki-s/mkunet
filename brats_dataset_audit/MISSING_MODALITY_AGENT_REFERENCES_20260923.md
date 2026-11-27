# BraTS 缺失模态与 Modality Agent：2025–2026 文献及公开代码核验

核验日期：**2026-09-23**。配套方案：[四模态 Agent 与 15 组合代码计划](MISSING_MODALITY_AGENT_CODE_PLAN_20260923.md)。

## 1. 结论与适用范围

优先组合是 **SimMLM 的缺失屏蔽和分支监督 + PNDC 的模态正负贡献分析 + LoMix 的多尺度辅助监督**。在当前 SemanticMoE300 上增加消息交换和预测修正，形成四个模态 agent，是本项目拟研究的设计，不是下列论文已经验证的 BraTS2021 结论。

下文区分缺失模态分割、agent 工作流、预印本与待发布项目。**有四个专家和路由器不等于已有四个协作 agent；agent 命名本身不保证性能提升。** 正式实验按用户确认统一设计为 300 轮，保留当前有效的 ExclusiveLoss 和 SemanticMoE 结构。

“代码已核验”表示已读取作者公开仓库文件树、检查模型/训练/评估入口；SimMLM、LoMix 另读取了核心源码。**本次未安装、训练或复现这些仓库的结果**。代码可用、数据/权重可获得、端到端复现成功是三个不同层次。

## 2. 优先参考：正式顶会/顶刊与公开分割实现

| 编号 | 文献与正式来源 | 官方代码及已核验入口 | 对本项目的用途与限制 |
|---|---|---|---|
| R1 | Sijie Li, Chen Chen, Jungong Han. **SimMLM: A Simple Framework for Multi-modal Learning with Missing Modality**. **ICCV 2025 主会**, 24068–24077。[论文](https://openaccess.thecvf.com/content/ICCV2025/html/Li_SimMLM_A_Simple_Framework_for_Multi-modal_Learning_with_Missing_Modality_ICCV_2025_paper.html) | [LezJ/SimMLM](https://github.com/LezJ/SimMLM)：`dataset/processors.py`、`models/dmome.py`、`loss/blended_loss.py`、专家预训练和联合训练 pipeline/trainer，含验证逻辑 | 最直接的起点：单模态专家、区域融合、缺失屏蔽、MoFe 配对排序。分割实验为 BraTS2018，不直接横比本项目 BraTS2021 分数。 |
| R2 | Md Mostafijur Rahman, Radu Marculescu. **LoMix: Learnable Weighted Multi-Scale Logits Mixing for Medical Image Segmentation**. **NeurIPS 2025 主会**。[论文](https://proceedings.nips.cc/paper_files/paper/2025/hash/5f0e54e34ba4c30fbc6f229986dbffb4-Abstract-Conference.html) | [SLDGroup/LoMix](https://github.com/SLDGroup/LoMix)：`trainer.py` 的融合/组合损失和 inference，`train_synapse_lomix.py`、`lib/`、数据工具与依赖 | 组合 decoder 不同尺度的 logits。仓库主体为 2D、多类 CE/softmax，迁移到 3D 区域 sigmoid 监督需明确适配。 |
| R3 | Yansheng Qiu, Kui Jiang, Hongdou Yao, Zheng Wang, Shin’ichi Satoh. **Does Adding a Modality Really Make Positive Impacts in Incomplete Multi-Modal Brain Tumor Segmentation?** **IEEE TMI 2025**, 44(5):2194–2205，DOI 10.1109/TMI.2025.3526818。[论文](https://doi.org/10.1109/TMI.2025.3526818) | [yansheng-qiu/PNDC](https://github.com/yansheng-qiu/PNDC)：`train_PNDC.py`、`models_pndc.py`、`predict.py`、`preprocess.py`、训练/测试 shell 入口 | 检查新模态的局部正负影响；适合设计 agent 的错误检查和负贡献分析。不能假定增加模态在每例、每个体素都必然有利。 |
| R4 | Junjie Shi, Zhaobin Sun, Li Yu, Xin Yang, Zengqiang Yan. **Addressing Imbalanced Modal Incompleteness in Realistic Multi-Modal Medical Image Segmentation via Hierarchical Gradient Alignment**. **IEEE TMI 2026**, 45(6):3066–3081，DOI 10.1109/TMI.2026.3667605。[论文](https://doi.org/10.1109/TMI.2026.3667605) | [Jun-Jie-Shi/HGA](https://github.com/Jun-Jie-Shi/HGA)：`HGA/BraTS-Trainer/train.py`、多种 `train_*.py`、`optim/`、`models/`、`eval_2023.py`，含其他数据集 trainer | 处理模态/组合梯度不平衡。先记录弱模态暴露次数与梯度，再决定是否引入。其不完整训练设定须与本项目完整数据模拟缺失分开报告。 |
| R5 | Xiaoqi Zhao et al. **UniMRSeg: Unified Modality-Relax Segmentation via Hierarchical Self-Supervised Compensation**. **NeurIPS 2025 主会**。[论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f7883c88d25e8cd0f05f06c92375febc-Abstract-Conference.html) | [Xiaoqi-Zhao-DLUT/UniMRSeg](https://github.com/Xiaoqi-Zhao-DLUT/UniMRSeg)：`main-ssl1.py` 至 `main-ssl3.py`、`medical/model/UniMRSeg.py`、三个 trainer、`test.py`、`medical/tester_all_input.py` | 参考完整/缺失表示一致性及分阶段学习。第一版不同时叠加重建、对比、adapter 和蒸馏全部机制。 |
| R6 | Peibo Song et al. **Uni-Encoder Meets Multi-Encoders: Representation Before Fusion for Brain Tumor Segmentation with Missing Modalities**. **CVPR 2026 主会**, 15627–15638。[论文](https://openaccess.thecvf.com/content/CVPR2026/html/Song_Uni-Encoder_Meets_Multi-Encoders_Representation_Before_Fusion_for_Brain_Tumor_Segmentation_CVPR_2026_paper.html) | [Hooorace-S/UniME](https://github.com/Hooorace-S/UniME)：`pretrain.py`、`main.py`、`models/UniME/`、`source/train.py`、`source/test.py`、`source/core/inference.py`、训练脚本与依赖 | 参考共享上下文与模态专属细节结合。两阶段 ViT/CNN 并不兼容当前主干权重，不在首轮整体替换 nnU-Net。 |
| R7 | Seunghun Baek, Jihwan Park, Jaeyoon Sim, Minjae Jeong, Hoseok Lee, Won Hwa Kim. **Residual-Guided Expert Specialization for Incomplete Multimodal Learning (MARS)**. **ECCV 2026 官方会议目录可查**；[官方目录](https://eccv.ecva.net/Conferences/2026/Videos)、[作者论文](https://arxiv.org/abs/2606.30355) | [seunghub/MARS](https://github.com/seunghub/MARS)：`MCubeS/train.py`、`test.py`、`modeling/`；另有 CASIA-SURF、CREMA-D、UPMC Food-101 实现 | 借鉴完整/缺失表示残差引导分工及可部署路由蒸馏。不是四 MRI 模态 agent 论文，推理不能读取完整输入残差。未填写未经核实的正式页码或 DOI。 |

R3 卷期可由[期刊摘要记录](https://pubmed.ncbi.nlm.nih.gov/40031068/)核对；R4 由[作者出版列表](https://xinyang-hust.github.io/publications.html)和[期刊摘要记录](https://pubmed.ncbi.nlm.nih.gov/41734130/)交叉核对。本次 IEEE DOI 网页抓取未成功，方法描述使用公开摘要和作者仓库，没有声称读取其付费全文。

## 3. 真正与 agent 相关的公开实现

| 编号 | 文献与出版层级 | 代码核验 | 可迁移思路及边界 |
|---|---|---|---|
| A1 | Xuefei Wang et al. **Simple Agents Outperform Experts in Biomedical Imaging Workflow Optimization**. **CVPR 2026**。[CVF 论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Simple_Agents_Outperform_Experts_in_Biomedical_Imaging_Workflow_Optimization_CVPR_2026_paper.pdf) | [xuefei-wang/simple-agent-opt](https://github.com/xuefei-wang/simple-agent-opt)：`main.py`、`baselines/`、`pyproject.toml` 等工作流实现 | 借鉴提出方案、执行、评价和修正的闭环。它优化医学图像预/后处理代码，不直接证明模态 agent 分割增益。 |
| A2 | Yinghao Zhu et al. **MedAgentBoard: Benchmarking Multi-Agent Collaboration with Conventional Methods for Diverse Medical Tasks**. **NeurIPS 2025 Datasets and Benchmarks Track**。[论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d59aa09699530c00d4b875a883876641-Abstract-Datasets_and_Benchmarks_Track.html) | [yhzhu99/MedAgentBoard](https://github.com/yhzhu99/MedAgentBoard)：`medagentboard/`、问答/摘要评估与依赖；工作流任务另有独立仓库，部分数据需要访问资格 | 对比多 agent、单模型和专用传统方法，避免把系统复杂度当成有效性。主仓库不是 BraTS 训练代码，也不是所有子任务资产均独立齐全。 |
| A3，补充 | Yucheng Zhou, Lingran Song, Jianbing Shen. **MAM: Modular Multi-Agent Framework for Multi-Modal Medical Diagnosis via Role-Specialized Collaboration**. **Findings of ACL 2025**, 25319–25333。[论文](https://aclanthology.org/2025.findings-acl.1298/) | [yczhou001/MAM](https://github.com/yczhou001/MAM)：`inference.py`、角色协作代码、搜索工具依赖与说明 | 借鉴角色接口和协作组织；这是 LLM 医学诊断，不是四模态像素分割。准确标注 Findings，不写成 ICCV/ECCV 主会。 |

当前最合适的定位是 **可微模态协作 agent（communicating modality agents）**：每个 agent 有本模态观测、局部预测、消息、状态更新和修正动作。它仍是端到端分割网络，不宣称具备语言推理或工具调用能力。若关闭通信后的同参数模型同样好，应按实验事实说明通信没有贡献。

## 4. 未纳入“完整代码的正式顶会方案”的候选

| 候选 | 实际核验状态 | 处理 |
|---|---|---|
| [PathFinder](https://openaccess.thecvf.com/content/ICCV2025/html/Ghezloo_PathFinder_A_Multi-Modal_Multi-Agent_System_for_Medical_Diagnostic_Decision-Making_Applied_ICCV_2025_paper.html)，ICCV 2025 主会 | [项目页](https://pathfinder-dx.github.io/)的 Code/Data/Models 仍标 Coming Soon | 可以参考分工思想，不列为已拿到完整实现。 |
| [MedSAM-Agent](https://arxiv.org/abs/2602.03320)，2026 | [官方仓库](https://github.com/CUHK-AIM-Group/MedSAM-Agent)含推理、RL 基础代码与模型链接；README 仍将 SFT/RL 数据、轨迹生成代码列为待发布；本次未核实正式顶会录用 | 标为预印本及部分复现资产，不冒称 ECCV 2026 正式完整实现。 |
| [MedDAF](https://openaccess.thecvf.com/content/ICCV2025W/CVAMD/html/Xiao_A_Dynamic_Agent_Framework_for_Large_Language_Model_Reasoning_for_ICCVW_2025_paper.html) | ICCV **2025 Workshops**，医学 VQA | 可补充阅读，不计入主会分割方法。 |

本次没有找到并核实“2025–2026 正式顶会、完整代码、四 MRI 模态各一个 agent、支持全部 15 组合”的现成方案；这不构成该方向不存在的证明。也没有把检索不到的 NeurIPS 2026 结果补写成已录用论文。

## 5. 两个核心仓库的具体适配注意事项

### 5.1 SimMLM

已核对[数据处理](https://github.com/LezJ/SimMLM/blob/c9be74ba913db08013b8e573ce6cbda25da9ea1a/dataset/processors.py)、[DMoME](https://github.com/LezJ/SimMLM/blob/c9be74ba913db08013b8e573ce6cbda25da9ea1a/models/dmome.py)与[损失](https://github.com/LezJ/SimMLM/blob/c9be74ba913db08013b8e573ce6cbda25da9ea1a/loss/blended_loss.py)。移植时保留零填充、mask 屏蔽和跳过缺失分支；缺失状态用显式病例级 mask，避免把有效模态中的全零背景 patch 判为缺失。零输出继承 device/dtype/实际 shape。原 MoFe 两侧均有梯度；本方案的单侧 stop-gradient 若启用，明确算新变体并做消融。

**复现范围**：作者 [README](https://github.com/LezJ/SimMLM#3-brats-2018-official-validation-set) 说明 BraTS2018 官方评估服务器已不可用，对应提交预测代码默认停用。因此“公开训练与验证实现”不等于现在仍能重新取得原官方隐藏标签评测分数；本项目继续用自己的固定 320/80/100 划分，不把平台限制误当成代码缺失，也不混用两套数据的结果。

### 5.2 LoMix

[固定版本 trainer.py](https://github.com/SLDGroup/LoMix/blob/464a945ced3ecd5e9a0faa7ab2612a7c8a82240a/trainer.py)组合的是尺度 logits，不是 MRI 输入的 15 种组合。其 softplus 损失权重未归一化；3D 适配拟固定主监督，只对非负辅助损失使用有界归一化权重，防止损失尺度变化误导优化。该版本 concat 分支在 forward 内新建 Conv2d，移植时改为在初始化阶段注册 Conv3d 并纳入 optimizer/checkpoint。原论文的零推理额外开销来自训练期辅助组合；若本项目推理也融合尺度，不能沿用该说法。

上述 3D 改动是工程与研究方案，不称为对原论文的严格复现。具体实验开关和验收见配套代码计划。

## 6. 固定版本与阅读顺序

GitHub commit API 已另行核对两个核心版本：

| 仓库 | commit SHA |
|---|---|
| SimMLM | `c9be74ba913db08013b8e573ce6cbda25da9ea1a` |
| LoMix | `464a945ced3ecd5e9a0faa7ab2612a7c8a82240a` |

其他仓库已核对公开文件树；真正移植时再固定 commit、许可证来源和依赖，避免 HEAD 后续变化。主参考 R1–R7 均查到模型、训练、验证/测试代码，不是只有 README 的空仓库；是否能复现全部结果仍需运行验证。

1. 先读 R1 与当前 `semantic_blocks.py`、`semantic_trainer.py`，完成缺失模态训练/推理闭环。
2. 读 R3，建立路由、分支干预、真实输入移除三类独立证据。
3. 参考 A1/A3 的协作思想，实现一次消息交换，与同参数无通信模型比较。
4. 单独适配 R2，用少量尺度组合验证梯度与显存。
5. 弱模态仍不足时，再考虑 R4/R5/R7。R6 作为共享/专属表征的结构参考，不在首版堆叠。

文献中的其他数据集收益不作为本项目预期数字，也不复制其热力图权重作为本项目结果。正式投稿的作者表和 BibTeX 以链接中的出版记录为准。
