# BraTS2021 × nnU-Net：2025–2026 文献筛选与代码实施计划

> 版本：2026-09-13。目标是优先提高 BraTS2021 的 WT / TC / ET 病例级 Dice，同时维持 nnU-Net 的数据划分、预处理、训练范式和评估口径。本文是**代码计划**，尚未实现或运行新模型。所有计划产物放在 D 盘或现有 E 盘工作区，不使用 C 盘。

## 1. 先给结论

1. **不再把“三层小波、全 skip、强化 HH”作为主路线。**现有结果不能支持它对 BraTS2021 有稳定增益；FADSR 可保留为对照或将来“语义条件化频率路由”的一个分支。
2. **主攻 2D→2.5D**：先以 2D nnU-Net 为主体增加相邻切片输入，再决定是否值得加入 M-Net 式序列模块。它针对当前 2D 模型缺失的切片连续性，而非重复增加单切片表达能力。
3. **最容易落地的结构模块是单深层 skip 的区域语义精炼**，参考 CVPR 2026 AD-GBC；不要一次改所有 skip。
4. **第二条有 BraTS 医学解释的结构路线是轻量模态路由**，参考 ICCV 2025 SimMLM，但不直接复制其四个完整 3D U-Net 专家。
5. **3D 不是没有空间**：现有 3D baseline 已比 2D baseline 高约 0.97 / 1.82 / 1.35 个 Dice 百分点（WT / TC / ET）。2D 的 91% 不是“天花板”；它更像缺失体积上下文的基线。先在 2D 上低成本筛选，再把确实有效的思想迁到 3D。

## 2. 本地证据与公平性边界

从 `Dataset137_BraTS2021` 中同一组 `fold_0/predictions_2d_test/summary.json` 读取到 100 例病例级均值：

| 模型 | WT | TC | ET | 与同维度 baseline 的比较 |
|---|---:|---:|---:|---|
| 2D baseline，200 epoch | 91.06 | 91.34 | 88.46 | 参考 |
| 2D FADSR，100 epoch | 91.24 | 91.62 | 88.87 | +0.18 / +0.27 / +0.41 pp；**epoch 不匹配** |
| 2D FADSR A/db1parity，100 epoch | 91.03 | 91.80 | 88.88 | −0.03 / +0.46 / +0.43 pp；**epoch 不匹配** |
| 3D baseline，200 epoch | 92.03 | 93.16 | 89.80 | 参考 |
| 3D FADSR，200 epoch | 92.02 | 93.14 | 89.80 | −0.01 / −0.02 / +0.00 pp |

3D FADSR 对 3D baseline 的 100 例配对比较，WT / TC / ET 分别只有 42 / 61 / 51 例改善；即使 TC 改善病例过半，平均 TC Dice 仍略降，提示收益被部分失败病例抵消。**这些数字是结果诊断，不应继续拿测试集调超参数。**后续模型选择只看固定的训练/验证划分；100 例测试集仅在锁定方案后报告一次。

已有 `training_log_2026_8_18_16_08_28.txt` 的最后一轮门控记录显示，浅层 `s0/L0` 的 LL 有效增益约 0.027，而 LH/HL/HH 约为 0.0048/0.0040/0.0029；`s0/L0` 分支相对输入的扰动约 2.25%，更深层依次变弱。**这说明模型更倚重 LL 通路，但门控幅度不能直接等同于“某频带对 Dice 的因果贡献”**：还需做屏蔽/替换消融才可下结论。

本地接入点已经明确：

- [`fadsr_unet.py`](nnunetv2/utilities/fadsr_unet.py) 的 `FADSR_PlainConvUNet.forward` 先运行 encoder，再对全部非 bottleneck skip 调用 FADSR，最后原样调用 decoder。
- [`blocks.py`](/nnunetv2/utilities/FADSR/blocks.py) 的 `FADSR` 是 DWT→频带混合→可选 HF shrink / LL enhance→IDWT。
- [`nnUNetTrainer_FADSR.py`](nnunetv2/training/nnUNetTrainer/variants/network_architecture/nnUNetTrainer_FADSR.py) 用 `build_network_architecture` 接管模型，已有多种 100/200 epoch 变体与梯度日志。
- [`dataset.json`](data/nnUNet_raw/Dataset137_BraTS2021/dataset.json) 规定通道顺序为 T1、T1ce、T2、FLAIR；当前标签是区域式 WT=[1,2,3]、TC=[2,3]、ET=[3]。因此设计多头或先验时，必须保持 `ET ⊆ TC ⊆ WT`，不能把三个区域误当互斥类别。

## 3. 文献筛选：不是按新颖程度照搬整网

### A 类：优先进入代码实验

**A1. M-Net，ICCV 2025——跨切片上下文。**[论文](https://openaccess.thecvf.com/content/ICCV2025/html/Lu_M-Net_MRI_Brain_Tumor_Sequential_Segmentation_Network_via_Mesh-Cast_ICCV_2025_paper.html) / [官方仓库](https://github.com/CNU-MedAI-Lab/M-Net) / [`M_Net_Mamba.py`](https://github.com/CNU-MedAI-Lab/M-Net/blob/main/M-Net_code/model/M_Net_Mamba.py)。原论文在 BraTS2019/2023 上使用 Mesh-Cast 和两阶段顺序训练，正对 2D 切片独立预测的缺点。**迁移等级：有价值，但不是一行插入的模块**；它改变取样、训练和推理组织。先做相邻切片堆叠的低风险对照，再决定是否实现 Mesh-Cast。论文仓库说明有切片/序列聚合指标，必须用本项目病例级 Dice 重新评估。

**A2. AD-GBC，CVPR 2026——深层 skip 的区域语义精炼。**[官方代码](https://github.com/SiaShen-dot/AD-GBC) / [`archs_GBC.py` 中 `GranularBall`](https://github.com/SiaShen-dot/AD-GBC/blob/main/archs_GBC.py) / [论文补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Shen_AD-GBC_Anisotropic_Granular-Ball_CVPR_2026_supplemental.pdf)。以可学习中心和各向异性尺度为语义区域，对 skip 特征进行软分配与重建。只在 2D 病灶/器官数据上验证，BraTS/3D 需要自行证明。**实现核对：公开 `GranularBall.forward` 主要是 `softmax(-distance)` 后对学习到的 centers 做加权重建，并没有在该函数里显式实现“由当前像素重新计算球中心”的完整 Set→Ball 聚合。移植时以实际代码为准，并把论文描述与复现实现的差异写入实验记录。**

**A3. SimMLM，ICCV 2025——MRI 模态路由。**[论文](https://openaccess.thecvf.com/content/ICCV2025/html/Li_SimMLM_A_Simple_Framework_for_Multi-modal_Learning_with_Missing_Modality_ICCV_2025_paper.html) / [`models/dmome.py` 的 `DMoMEOutputLevel`](https://github.com/LezJ/SimMLM/blob/main/models/dmome.py) / [官方仓库](https://github.com/LezJ/SimMLM)。原实现是四个完整 3D 专家，router 在输出层融合，且代码内有 `.cuda()`、固定 128³ 测试张量和预设形状，不宜复制进 nnU-Net。可借鉴**模态条件化路由**，自行实现 2D/3D 通用的轻量 modality stem + gating。

### B 类：训练/监督路线；先有诊断证据再启动

**B1. BackSplit，CVPR 2026——细分背景。**[论文](https://openaccess.thecvf.com/content/CVPR2026/html/Saluja_BackSplit_The_Importance_of_Sub-dividing_the_Background_in_Biomedical_Lesion_CVPR_2026_paper.html)。目标是让小病灶模型区分多种非病灶组织。无须加推理模块，但需要可靠的辅助标签。BraTS 可先试脑内/脑外或肿瘤近邻/远端背景；脑组织解剖标签须有外部模型且不能从测试真值生成。**尚未核实可直接复用的官方实现，不能标为“代码即插即用”。**

**B2. Spark3D，CVPR 2025 与 OpenMind，ICCV 2025——3D 脑 MRI 预训练。**[Spark3D 论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Wald_Revisiting_MAE_Pre-training_for_3D_Medical_Image_Segmentation_CVPR_2025_paper.pdf) / [OpenMind 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Wald_An_OpenMind_for_3D_Medical_Vision_Self-supervised_Learning_ICCV_2025_paper.html) / [nnssl 官方框架](https://github.com/MIC-DKFZ/nnssl)。证据强，尤其适合 SSA/MEN 小样本迁移；但预训练主体是 ResEnc-L，而你的当前结构是 PlainConvUNet，不能假设权重可直接加载。应作为**独立预训练/迁移赛道**，不要与 A1–A3 同时改变架构。

**B3. ALHVR，ICCV 2025——高价值不稳定区域。**[论文](https://openaccess.thecvf.com/content/ICCV2025/html/Lei_Adaptive_Learning_of_High-Value_Regions_for_Semi-Supervised_Medical_Image_Segmentation_ICCV_2025_paper.html) / [代码](https://github.com/ziziyao/ALHVR)。用于有大量未标注数据、仅部分标注的设定；SSA 只有 60 例时可作为后续半监督方向，但不能自动认为适用于 BraTS2021 全监督训练。

### C 类：高创新但暂不抢先实施

**C1. PHNet，TMI 2025。**[论文](https://ieeexplore.ieee.org/document/10843792/) / [代码](https://github.com/xiaofang007/PHNet)。MLPP 沿空间轴分解、置换以建立长程依赖；有 MSD BraTS 验证。可在 3D bottleneck 单点试验，是后续最值得做的 3D context 模块。

**C2. SegMamba-V2，TMI 2026。**[论文](https://ieeexplore.ieee.org/abstract/document/11084842) / [代码](https://github.com/ge-xing/SegMamba-V2)。三正交方向空间 Mamba，具有 3D 验证；依赖和显存风险高于 PHNet，暂不放浅层 encoder。

**C3. Mamba Goes HoME，NeurIPS 2025。**[论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/8cdae43c4af3da3f157382f9ebc65c56-Paper-Conference.pdf) / [代码](https://github.com/gmum/MambaHoME)。局部专家与全局专家两级路由，3D CT/MRI/US 有验证，但训练、依赖、调参较重。适合已有轻量路由正结果后再升级。

**C4. DCA，CVPR 2026。**[论文](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_Divide_Conquer_and_Aggregate_Asymmetric_Experts_for_Class-Imbalanced_Semi-Supervised_Medical_CVPR_2026_paper.html)。Head/Medium/Tail 非对称 decoder 与动态融合指向 ET 小目标；但原任务是互斥多器官半监督，BraTS 的 WT/TC/ET 是嵌套区域。直接复刻三个完整 decoder 不符合“少改主体、先看明显提升”。

**C5. PMRNet，CVPR 2026。**[论文](https://openaccess.thecvf.com/content/CVPR2026/html/Kang_PMRNet_Physics-informed_Multi-scale_Refinement_Network_for_Medical_Image_Segmentation_CVPR_2026_paper.html) / [代码](https://github.com/KangBoce/PMRNet)。边界、下采样、伪全局感受野同时改，论文把 3D 作为未来工作；只适合作为局部设计参考。

## 4. 两种优先级要分开

**科研优先级（针对当前 BraTS2021 问题）：**

1. A1 2.5D/跨切片上下文：最直接解释 2D 与 3D 的性能差距；BraTS 同域论文证据强。
2. A3 模态路由：四模态任务特性明确，WT/ET 可能受益于不同模态权重。
3. A2 区域语义 skip：模块级论文潜力高，也是 FADSR 最自然的替代路线。
4. B1 背景细分：若错误分析显示 ET 假阳性或 WT 扩张，可能比加模块更稳。
5. B2 大规模 MRI 预训练：SSA/MEN 迁移潜力大，但与当前 PlainConvUNet 的架构一致性需另行解决。

**代码落地顺序（按依赖和最少训练成本）：**

0. 评估/公平性脚本与基线锁定。
1. 2.5D 的 **3 切片堆叠输入**，暂不引入 Mamba/ConvLSTM。先证明相邻切片本身有用。
2. AD-GBC-lite 单条深层 skip；它只需改模型 wrapper，不需要新数据集。
3. SimMLM-lite 四模态 stem/router；不使用四完整 U-Net。
4. 只有第 1 步有效，才做真正的 M-Net 式顺序传播和 TPS。
5. 只有 2D 至少一条路线达到门槛，再迁移到 3D PHNet/区域语义模块；SSA/MEN 的预训练与微调独立开展。

