# 先跑什么，以及除LLM以外还有哪些方向

## 1. 现在优先跑两个五专家类，不必先“修好Comm”

第一批：

```bash
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistLegacyLocalV2Loss300
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300
```

两者都新增同一个Generalist，分别保持原LocalV2、CommV2公式，不混入新self/gate注意力因素。与已有四专家结果构成：

| | Local：无跨专家消息 | Comm：有跨专家消息 |
|---|---|---|
| 四专家 | 已有LocalV2 | 已有CommV2 |
| 五专家 | 新GeneralistLegacyLocal | 新GeneralistLegacy |

这样有三个可检验的问题：

* L5−L4：局部修正条件下，第五专家是否有收益？
* C5−C4：通信条件下，第五专家是否有收益？
* (C5−L5)−(C4−L4)：第五专家是否改变通信的增量收益？

最后一项在病例层面计算差中差，跨模态组合仍绑定同一病例；再看多seed稳定性。它是实验中的交互效应，不是从attention权重推断的贡献。

Generalist带来额外参数、总计算和每次出现的监督，不能把L5−L4全部归因为“智能体协同”。预算允许时，再加等参数/相近FLOPs的宽Local或共享多模态分支对照。当前两类的作用是先识别方向，而不是一次证明所有机制。

## 2. 如何根据结果决定下一步

| 观察到的结果 | 更有依据的下一步 |
|---|---|
| L5与C5均提高，二者接近 | 保留L5作为简单有效方案；优先研究Generalist可靠性、输出融合和计算成本 |
| C5稳定高于L5 | 才有理由继续强化通信；检查哪类缺失组合受益，并做关闭消息/发送者干预 |
| L5提高、C5下降 | 新专家有效但现通信可能有负迁移；优先抑制不可靠/冗余消息，避免扩大通信规模 |
| 两者均未提高 | 先检查Generalist训练质量、路由权重、joint/generalist互补性和算力分配；无需立即引入LLM |
| 平均提高但单模态或全模态明显退步 | 按预先约定的验证指标选择，不用test100挑选单个mask做定向超参数优化 |

本轮实现的Gated候选及self-only Local是**第二批**机制实验。无需现在把六个新类都训练一遍。SemanticMissing由用户后续补完；目前不参考其未完成结果决定上述路线。

## 3. 不依赖LLM的改进方向及优先级

### A. 按空间需求发送消息，而不是每patch统一广播（最直接的通信后续）

[CoSDH，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_CoSDH_Communication-Efficient_Collaborative_Perception_via_Supply-Demand_Awareness_and_Intermediate-Late_Hybridization_CVPR_2025_paper.html)研究自动驾驶多agent协同检测，以供需关系筛选协作区域，并结合中间特征与末端结果协作。[官方库固定版本](https://github.com/Xu2729/CoSDH/tree/b270b69fe133c0c1ca2044ad072cd77fc21863fb)含训练配置、模型和loss，已抽查通信mask与供需loss实现。

对当前模型的拟议适配：在1/8或1/16分辨率上预测接收者的错误/需求图，结合发送者的可靠性，选择少量3D位置或ROI发送消息。和现有全局QK相比，问题从“谁整体重要”变成“在哪里确实需要哪个专家的信息”。MRI通常已经共配准，不必搬入车辆坐标变换与带宽仿真。

源码连接点：[通信区域筛选](https://github.com/Xu2729/CoSDH/blob/b270b69fe133c0c1ca2044ad072cd77fc21863fb/opencood/models/comm_modules/where2comm.py)、[主模型](https://github.com/Xu2729/CoSDH/blob/b270b69fe133c0c1ca2044ad072cd77fc21863fb/opencood/models/point_pillar_comm_multiscale.py)。抽查到的主模型需求mask来自平滑后的点密度阈值，通信筛选支持confidence与request mask相乘；**它没有现成的MRI错误概率头**。把需求图改成预测分割错误是拟议适配，必须另行监督与消融。库内另有供需loss文件，但所读OPV2V配置默认选用`point_pillar_loss`，不能把未启用的文件当作该配置实际总loss。

**不要直接把高softmax概率当可靠性**。需求/可靠性监督只来自训练标签或训练集内部预测误差，并在验证集检验校准；原CoSDH的检测loss不能直接复用于WT/TC/ET。先保留原分割目标，单独消融空间选择，再考虑需求监督。当前未实现这一路线。

### B. 消息拒绝与路由校准（成本较低，本轮已有一个候选）

[Gated Attention，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)的[官方实现](https://github.com/qiuzh20/gated_attention/tree/f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2)提供query相关输出门控。已实现为第二批候选，其效果须与同参数local/ungated对照验证。

还可以检验：Generalist在某组合上不可靠时是否被过度加权；关闭其输出与关闭其发送消息是否产生不同影响。先诊断再决定是否增加质量预测头，不要强行规定“某模态必须擅长某区域”或让权重贴合期望热图。

### C. 学习模态组合的一致性与增量价值（改训练目标，不一定改通信）

[SimMLM，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Li_SimMLM_A_Simple_Framework_for_Multi-modal_Learning_with_Missing_Modality_ICCV_2025_paper.html)公开的[BlendedLoss](https://github.com/LezJ/SimMLM/blob/c9be74ba913db08013b8e573ce6cbda25da9ea1a/loss/blended_loss.py)有MoFe：对同病例多/少模态预测的分割loss差做正部惩罚。它直接针对“增加模态仍可能变差”，比泛泛增加语言模型更贴近当前目标。

若采用，应配对同一病例/增强的S与S∪{m}，明确额外forward预算，给对照相同曝光次数和计算预算。这个约束只能鼓励训练样本平均关系，不能保证每个病例、每个mask测试时单调提升；有噪声模态时硬要求单调也未必合理。本轮没有启用MoFe。

### D. 专家互补与减少冗余（需要先有证据）

[LiMoE，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_LiMoE_Mixture_of_LiDAR_Representation_Learners_from_Automotive_Scenes_CVPR_2025_paper.html)从自动驾驶LiDAR不同表示出发，提供混合与语义监督思路；[R3DM，ICML 2025](https://proceedings.mlr.press/v267/goel25a.html)从多agent强化学习出发，让角色与未来行为相关。可借鉴“分工应对应任务差异”，但不宜用强制正交/均匀负载来制造漂亮热图。当前Generalist与joint都看相同输入，首先检查是否只是重复建模。

[RDcomm，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c32aaa92fcd18a0482d2800473cf1894-Abstract-Conference.html)从率失真角度讨论任务相关与非冗余消息，在检测及BEV分割评估。[作者仓库](https://github.com/gjliu9/RDcomm/tree/ac7cc87673cb0806776899b1320cc7f4c0211ef0)在本次核查仅有README并写明Coming soon，**不是已可直接复用的完整开源实现**；目前只作为理论线索。

### E. 学习何时请求帮助（不同于自动提高每个mask的Dice）

MICCAI 2026 SAGEAgent（[29篇清单第25项及其官方页面](04_MICCAI2026_29_AGENT_REVIEW.md)）的[作者代码](https://github.com/Chongyu1117/SAGEAgent/tree/abd4a9b79b7a367351f85fe219850bf362b3fc2b)研究按成本获取诊断模态。可以发展为：低置信预测时推荐补一类影像、给一处点击或人工复核。需要新的成本/交互指标与用户流程，不能包装成“固定15种缺失输入下不增加信息的自动分割提升”。

## 4. 对LLM的实际定位

LLM更适合解释自然语言意图、规划交互动作、调用工具、管理多轮证据。它不是解决现有Local/Comm差距小的必然方法。若目标是自动分割精度，A–D通常更直接；若目标包括用户指导纠错或模态获取，才开展E和[交互式路线](05_LLM_UNET_INTERACTIVE_PLAN.md)。
