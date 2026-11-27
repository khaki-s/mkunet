# SAM3、nnInteractive 与 BraTS 后处理代码计划

实验目录为 `foundation_autoprompt_20261113`。对照使用同一份五专家 nnU-Net 初始 mask。主要指标是同病例 WT Dice 平均增益，TC、ET 同时报告，ED、NCR 用于追踪标签迁移。权重训练用 train320，配置选择用 val80，最终固定权重、阈值和融合规则后评分 test100。小样本预实验都保留病例 ID、逐例差值、模型身份和运行日志。

## 已有路线

| 路线 | 输入、训练与用途 | 现有证据 |
|---|---|---|
| GT 点框 → nnInteractive | 从当前 mask 与 GT 的 FN、FP 中选择正确位置、方向和范围，执行一次或多次纠正。用于教师动作、诊断执行器有效性 | 已有 GT 引导实验。效果随目标与预算变化，正确提示也可能使周边退步。[GT 教师与原协议](../interactive_val80_protocol_20261105/analysis_20261109/02_GT教师到无GT提示模型_代码计划.md) |
| nnInteractive dense → Atlas | 原 mask 作为 dense prompt，冻结 192³ nnInteractive。Atlas 学习在原 mask 和候选之间选择 | 无 SAM 对照。你此前引用的固定 train4 学习融合 WT/TC/ET 为 +0.6055/+0.0151/+0.0180 pp。后续原生 192³ 加强训练同为 train4，得到 +0.565/+0.012/+0.071 pp。逐体素 GT Oracle 的 +1.384/+0.350/+0.948 pp 描述这两个候选的互补性。[192³ 训练](05_原生192_Atlas训练与多卡命令.md) · [训练内 Oracle](verification/probe_atlas_train4/两源融合Oracle诊断_仅train4.md) |
| 冻结 SAM3 dense → Atlas 原体积融合 | 由 baseline 提取点、框和软 mask，SAM3 在完整原生轴向切片上分割，使用官方 1008² 图像编码。三个 Atlas 头分别在完整 240×240×155 MRI 体积上训练 | 固定 train4 WT 94.816→95.745%、TC 91.567→91.671%、ET 87.377→87.427%。用原 mask 代替 SAM 候选后逐体素回到 baseline。val4 的 WT/TC/ET 变化为 −0.626/−0.020/−0.106 pp。三卡训练实测每卡 allocated 3.66 / reserved 4.61 GiB。[train4 评分](sam_full_native/pilot_train4_v1/train_diagnostics_mask_box_point/report.json) |
| SAM3 MRI 域微调 | 冻结官方 1008² 编码器，缓存完整切片特征，对 WT 调 prompt encoder 和 mask decoder。预实验保留原 TC/ET，支持同模型双卡 DDP | train4→val4 最好的非零融合系数 WT −0.124 pp。train16→val8 八轮最好的非零系数 WT −0.032 pp，选中 α=0，对应 WT/TC/ET 均 0。[域微调命令](06_SAM域微调与多卡逐条命令_20261117.md) · [val8 独立评分](sam_domain_20261117/pilot_train16_val8_decoder_v1/val8_scores/score.json) |
| SAM3 点框 → PromptMoE 路由 → nnInteractive | 冻结 SAM3 提出有限点框，路由器用 train GT 监督其执行收益。选中动作才交给冻结 192³ nnInteractive，可以 STOP | 旧版 train4 有 20 个候选，五区域宏收益为正的 4 个均来自 WT。新版加入每头最多三切片、原坐标同极性点框、按分歧面积排序、WT 优先奖励及单动作预算，新版的 val4 WT/TC/ET 为 0/0/−0.0010 pp，16 个训练候选均未获正加权奖励。[新版评分](sam_selfprompt_20261118/pilot_train4_val4_v3/val4_scores/summary.json) · [旧候选分解](verification/real_train4_feedback/report/feedback_summary.json) · [新配置](sam_selfprompt_20261118/config_wt_priority_pointbox192.json) |

已归档的旧自动点提示实验用于失败对照。此前第 5 轮 test100 WT/TC/ET 平均变化为 −0.263/−0.709/−4.053 pp。[方法总目录](README.md)

## SAM 生成自提示，再交给 nnInteractive

现有 `foundation_prompt_v2` 已实现切片点框版。本轮在 `sam3_candidates.py` 加入每头多切片的候选排序选项和 SAM FP16，在 `pipeline.py` 加入 WT 优先效用、首轮单动作 Oracle 统计与可配置动作上限。SAM 推理显式切到自己的 CUDA 设备，保证副卡上的 Triton 后处理与张量位于同一设备。路由器的 BF16 输出在转入 NumPy 前转为 FP32。WT 优先权重为 WT 0.6、TC 0.2、ET 0.2。候选继续区分六个方向槽 `WT±、TC±、ET±`，只有实际经过 nnInteractive 的 Dice 增益被用于训练路由器。默认配置仍使用原排序、原奖励和原预算。新配置先用一次动作测覆盖率，避免把多轮误差传播混进首轮比较。

```mermaid
flowchart LR
    X[完整 MRI 与原 mask] --> S[SAM3 完整切片候选]
    S --> P[三维分歧分量转原坐标点框]
    P --> R[路由选择动作或 STOP]
    R --> N[nnInteractive 192³]
    X --> N
    N --> M[纠正后的 mask]
    G[训练 GT] -.方向与教师提示.-> P
    G -.执行收益监督.-> R
```

下一阶段以 **跨切片分歧 + GT 教师动作 + 实际执行收益** 为开发顺序。

1. 在新模块 `sam_prompt_components.py` 中复用 `sam_dense.py` 的原网格候选。对每个头计算 `SAM & ~baseline` 与 `baseline & ~SAM`，保持正、负方向分开。先用 3D 六连通分量和实际毫米距离生成候选，再加连续切片支持、跨模态一致性、原边界距离和脑内约束等特征。训练阶段比较多切片共识和单切片候选的命中率。SAM 分数保留为特征，增益由真实 nnInteractive 响应监督。
2. 对每个分量保留少量分散候选。点取物理距离变换的内部高点，框取同一轴向切片的半开区间，输出 `head、positive、voxel、box_start、box_stop、affine`。优先覆盖边界上的假阳性和假阴性。完全空的原区域无法产生 mask 锚点，应先统计此类病例，再用专家分歧或实际概率提出额外种子。
3. 复用 `prompt_sampling.py` 生成 train320 GT 教师，监督候选方向、教师误差分量覆盖和框纯度。另用 `FrozenCorrector` 在同一 baseline 上逐动作运行，记录候选作用后 WT/TC/ET 的真实增益、伤害及执行时间。记录包含训练-only 教师几何和单独的无 GT 提示。若有 train 内折外初始 mask，优先用于覆盖率和收益学习，按患者分折。
4. 复用 `router.py` 先评估正负两槽的简单收益回归。将 STOP 固定为零效用，增加区域伤害标签，在 train 内患者留出估计 STOP 阈值。动作先限一次，再在训练反馈支持时比较三次。每一步由上一轮真实输出重新提议，GT 不参与推理时的搜索、方向、缩框或恢复。
5. 稳定点框之后独立实现 mask 提示分支。交给 nnInteractive 的输入仍是 MRI 与原 mask。SAM 区域可转换为受限 scribble，或作为第二份 dense seed。先通过接口测试区分两种模式，验证 nnInteractive 的初始 mask channel 被哪一个输入覆盖。每条分支单独产生候选，避免将未经验证的 SAM 整体替换掩盖为提示效果。
6. 保持同一病例、同一标注预算与 192³ 权重，比较 baseline、GT 教师、旧 SAM 点框、新 SAM 点框、无 SAM 医疗候选、SAM dense 融合及 SAM mask 提示。报告 GT 教师动作 Oracle、自动动作 Oracle、路由后实际 Dice、各区域新增空类 FP 和每病例延时。正式评估以完整 val80 的 WT 正增益为首要条件，优先选择 TC/ET 同向的方法。

这套设计分别借鉴 SAMRefiner 从已有 mask 构造复合提示和 PromptMoE 用路由器选择提示的做法，病例级三维几何与 nnInteractive 执行收益是本项目的实现。[SAMRefiner](https://arxiv.org/abs/2502.06756) · [PromptMoE](https://openaccess.thecvf.com/content/CVPR2026/html/Price_PromptMoE_A_Segmentation_Refinement_Framework_Leveraging_Mixture_of_Experts_for_CVPR_2026_paper.html) · [AtlasSegFM](https://github.com/yuyi1005/AtlasSegFM)

## 显存与日志

- nnInteractive 保持原权重和 192³。SAM 保持官方 1008²，每次编码一张完整原生切片。融合模型读取完整原生三维 MRI。点框的编辑作用范围与 nnInteractive 网络的输入尺寸独立。
- 密集融合按病例分卡采集，训练每个区域独立分卡。SAM 域微调是同模型 DDP。点框路线让 SAM 和 nnInteractive 各占一张 GPU，路由器用 CPU 训练。多组 GPU 可并行处理不同病例分片，再校验覆盖并合并反馈。
- V100 缺少 Flash Attention 所需的 Ampere 能力，SAM 走可用注意力内核。`timm.models.layers` 是旧导入路径提醒。两类 warning 均出现在已完成的真实运行日志中。nnInteractive 的最后交互提示同时涉及执行语义。点框组合先提交框，再提交新点，最后一次触发预测，新点作为中心。既有历史在新提示前重放。AutoZoom 文本记录模型对缩放的判断。
- 192³ 首次失败发生在 Conv3D，瞬时申请 22.78 GiB，空闲显存不足。实测工作区上限、换卡序和 channels-last 均仍失败。V2 新增大 Conv3D 的分块计算，使用一体素 halo，拼回完整输出再归一化，保持 192³ 输入与模型参数。显存并行是将阶段或病例分开，单次 Conv3D 仍要在一张卡上容纳其激活和工作区。[PyTorch CUDA 环境变量](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html)

## 本地入口

- `run_sam_full_native.py` 负责原体积融合的两卡采集、三个区域头并行训练、train 诊断及 GT-free 验证预测。
- `foundation_prompt.py` 的 `collect → feedback-report → train → predict → score` 负责 SAM 点框与 nnInteractive。用 `--nninteractive-device` 指定第二张卡，`--cuda-stats` 保存分设备峰值。
- `foundation_sam_domain.py` 负责 SAM3 域微调，训练入口和训练数据缓存步骤见 [06 多卡训练命令](06_SAM域微调与多卡逐条命令_20261117.md)。
