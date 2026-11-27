# AtlasSegFM 与 ReSAM：按论文和代码核实，2026-11-13

本报告只记录本轮实际核实的部分，不把论文标题中的“self-prompting”自动等同于部署时不需要任何外部定位。

## 1. 两个仓库能解决什么

| 项目 | 正式发表依据 | 原方法的提示来源 | 是否冻结大模型 | 与当前任务的关系 |
|---|---|---|---|---|
| AtlasSegFM | ECCV 2026；官方 accepted papers 收录；作者标注 Spotlight | 支持病例的标注经配准搬到 query 空间；可提取点/框，默认密集 mask prompt | nnInteractive 冻结；配准网络和融合 adapter 优化 | 很适合参考“已有 mask → 冻结 nnInteractive → 学习何处保留原 mask”；不是现成的纠错点预测器 |
| ReSAM | CVPR 2026 主会，CVF 正式论文 | 初始点→粗 mask→置信度筛选→自构造框→再次查询 SAM | 基础 SAM 部分冻结，插入 LoRA，并采用 EMA teacher/student | 可参考“用模型响应生成下一种提示”和置信度过滤；原验证仍给初始点，不能直接当完全自动方案 |

发表来源：[ECCV accepted papers](https://eccv.ecva.net/Conferences/2026/AcceptedPapers)、[ReSAM CVF PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Subhani_ReSAM_Refine_Requery_and_Reinforce_Self-Prompting_Point-Supervised_Segmentation_for_Remote_CVPR_2026_paper.pdf)。

## 2. AtlasSegFM：什么是直接可复用的

论文的 support 是有标注的独立病例，query 是要分割的新病例。配准产生 query 上的结构先验，nnInteractive 接收该先验；论文还研究了从先验提取点和框。其 default 是 mask prompt，不是训练一个从错误图预测点位置的网络。论文中的 BrainRT 主要是全脑及放疗危及器官，不等于 BraTS ED/NCR/ET 任务。脑肿瘤没有像眼球、骨骼一样稳定的一一对应位置，因此“别人的肿瘤配准过来就能找出本病例漏分”不能当作成立的前提。[论文 §3–4](https://arxiv.org/html/2512.18176v2)

已保存源码 commit：`5bd08794bdc6bc2afc20af3ff7055f9d417428b1`。

- [step2_FM_segment.py](../third_party/AtlasSegFM/step2_FM_segment.py)：官方实际调用为 `add_initial_seg_interaction(binary_mask, run_prediction=True)`，每个目标独立重置交互。该文件没有训练点框预测网络。
- [step3_fusion_adapter.py](../third_party/AtlasSegFM/step3_fusion_adapter.py)：直接可复用 `FusionAdapter`、`soft_prob_from_binary`、`build_oracle_gate` 和 `fusion_loss`。
- `FusionAdapter(img_ch=1,base_ch=16)` 已有图像通道数参数，本次使用 `img_ch=4`，四模态全部保留，不修改其网络层设计。
- 输入包括图像、两份 mask 的 logit、差值、不一致度和两份熵图。这里源码先由 hard mask 的有符号距离场构造 soft 值；它们不是分割模型输出的真实概率，相关“熵”也不是经过校准的模型不确定性。

官方源码：[step2](https://github.com/yuyi1005/AtlasSegFM/blob/5bd08794bdc6bc2afc20af3ff7055f9d417428b1/step2_FM_segment.py)、[step3](https://github.com/yuyi1005/AtlasSegFM/blob/5bd08794bdc6bc2afc20af3ff7055f9d417428b1/step3_fusion_adapter.py)。

**必须区分论文与公开 demo。** 论文描述的是将 query 融合结果逆变换回 support，在 support GT 上优化 cycle Dice。当前公开 demo 的 Step1 无条件读取 fixed-label，双向运行还把 query label 用作 moving-label；Step3 也硬性要求 query GT 文件，并实际训练 support 两源预测的融合。不能原封不动把这份 demo 宣称为“推理完全不读 query GT”。本项目只加载上述四个定义，不执行原 demo 数据读取路径。论文与代码的优化目标、学习率和迭代数也不完全相同。[论文 implementation details](https://arxiv.org/html/2512.18176v2)、[官方 pipeline](https://github.com/yuyi1005/AtlasSegFM/blob/5bd08794bdc6bc2afc20af3ff7055f9d417428b1/run_pipeline.sh)

## 3. 本次可选后处理模块的数学解释

令原 nnU-Net mask 为 A，冻结 nnInteractive 的候选为 F；源码先构造：

```text
pA = sigmoid(signed_distance(A) / 2)
pF = sigmoid(signed_distance(F) / 2)
zA = logit(pA); zF = logit(pF)
g = sigmoid(FusionAdapter_gate(image, zA, zF, ...))
p_final = sigmoid(zF + g * (zA - zF))
```

所以 g=1 表示保留原 mask，g=0 表示采用 nnInteractive。它是逐体素可靠性选择，而非把 nnInteractive 全量覆盖到强 baseline 上。

源码监督只在两源一个正确、一个错误的体素上给 gate 明确标签：

```text
valid = (F == GT) XOR (A == GT)
gate_target = (A == GT)
L = DiceLoss(p_final, GT)
    + 5 * BCEWithLogits(gate_logit, gate_target)[valid]
    + BCE(p_final, GT)[abs(pF-pA)>0.1]
```

以上函数按源码直接加载；没有自行设计替代 loss。train320 离线 pairs、patch 训练和按 WT/TC/ET 分头是本项目适配，不能叫作 Atlas 原论文的一次性测试时适应复现。

**一个可证明的边界：** 当两份 binary mask 在某体素同为前景时，两 logit 都为正；凸组合仍为正。同为背景也类似。因此这类融合无法修复“两源都漏掉”的体素。它只能在两源发生分歧的地方选择更合适的结果。测试 Dice 提升仍需要候选提供新且正确的信息，以及 gate 能泛化；公式没有保证 Dice 单调上升。

## 4. ReSAM：可借鉴但不能误读的部分

核实 commit：`c30ef449ecb3bf010779c4b47f0dd455a2471646`。

- [utils/model.py](https://github.com/MNaseerSubhani/ReSAM/blob/c30ef449ecb3bf010779c4b47f0dd455a2471646/utils/model.py)：加载 SAM ViT-B，并在图像编码器加入 LoRA。其模型和本地 SAM3 不是同一架构，checkpoint 不能直接互换。
- [train_resam.py](https://github.com/MNaseerSubhani/ReSAM/blob/c30ef449ecb3bf010779c4b47f0dd455a2471646/train_resam.py)：由 teacher 概率熵构造置信度，过滤重叠区域后提取框，再查询 teacher，student 学习伪 mask；teacher EMA 更新。
- [utils/eval_utils.py](https://github.com/MNaseerSubhani/ReSAM/blob/c30ef449ecb3bf010779c4b47f0dd455a2471646/utils/eval_utils.py)：`validate` 调用 `get_prompts(cfg,bboxes,gt_masks)`；point 模式再调用 `get_point_prompts(gt_masks,...)`。
- [utils/sample_utils.py](https://github.com/MNaseerSubhani/ReSAM/blob/c30ef449ecb3bf010779c4b47f0dd455a2471646/utils/sample_utils.py)：从 GT 前景/背景采初始正负点。它减少密集标注训练依赖，但不证明未见病例的初始提示已经自动解决。

对本项目更有用的启发是：大模型产生候选响应；依据该响应产生下一次点框；训练时检查候选调用 nnInteractive 后的真实纠错收益。仅模仿“GT 最大错误位置”而不考虑冻结执行器能否修好，优化目标可能不对齐。这个启发不意味着已经复现 ReSAM。

## 5. 复用范围、状态与读取入口

本轮已实现 [atlas_adapter.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/foundation_prompt_v2/atlas_adapter.py)：

- 原定义 AST 精确加载，源 SHA256 校验；不运行原 query-GT demo。
- 四模态图像输入、区域独立 gate、train320 白名单、无 GT 推理接口。
- 源码原损失；保留同源一致体素；默认作为独立后处理消融，不混入 prompt-only 主结果。
- CPU 合成样本两轮训练/推理和数据隔离验证已通过；没有运行真实病例优化，也没有据此宣称 test Dice 提高。
- 实现说明见 [Atlas可选adapter接口](Atlas_adapter_接口与验证.md)。

快照目录 [third_party/AtlasSegFM](../third_party/AtlasSegFM)。该 commit 的 tree/README 未发现明确代码许可证，已在 provenance 记录原状态，没有替作者添加许可证。

