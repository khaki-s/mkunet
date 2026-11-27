# 可用于区域融合的专家论文与作者代码

检索日期：2026-10-19。优先2025/2026 CVPR/ICCV，覆盖自动驾驶检测、通用分割、遥感、人识别、图像复原、鲁棒分类。以下是方法依据和可读实现，并不是在本项目上已验证的提升。

六个仓库均查到实际源码及训练入口/配置，已保存固定commit的关键文件；没有安装其依赖或复现训练。预训练权重、数据集和部分自定义算子仍依赖原项目说明。“开源代码存在”不等于“可直接放入3D nnUNet运行”。

## 1. MoME，CVPR 2025：最贴近单模态专家＋联合专家＋传感器缺失

**Resilient Sensor Fusion Under Adverse Sensor Failures via Multi-Modal Expert Fusion**，Konyul Park等。[论文](https://openaccess.thecvf.com/content/CVPR2025/html/Park_Resilient_Sensor_Fusion_Under_Adverse_Sensor_Failures_via_Multi-Modal_Expert_CVPR_2025_paper.html)；[作者代码](https://github.com/konyul/MoME)。

该方法为相机、LiDAR及联合信息设置专家，按object query选择专家解码，在传感器故障下保持可用分支的独立能力。对应本项目可借鉴的是**以当前局部任务/query为单位选专家**，而不是只对整个patch给一组权重。

核对源码：`projects/mmdet3d_plugin/models/utils/multi_expert.py`，`MultiExpert.AQR_with_LAM()` 和 `forward()`；训练路由监督使用 `img_metas['modalmask']` 的交叉熵，不能把它描述成已经实现了本项目的体素质量标签。

适配判断：将检测object query换为joint decoder局部query是3D分割适配，原论文没有证明该替换一定有效。首选阅读。

## 2. Controllable-LPMoE，ICCV 2025：专家信息怎样进入主干特征

**Controllable-LPMoE: Adapting to Challenging Object Segmentation via Dynamic Local Priors from Mixture-of-Experts**，Yanguang Sun等。[论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Sun_Controllable-LPMoE_Adapting_to_Challenging_Object_Segmentation_via_Dynamic_Local_Priors_ICCV_2025_paper.pdf)；[作者代码](https://github.com/CSYSI/Controllable-LPMoE)。

多种卷积专家提取局部先验，双向交互adapter连接先验与冻结视觉骨干；覆盖伪装、显著性等多个对象分割任务。值得借鉴的是**先验/专家特征与主干双向交互**。

核对 `ICCV_25_LPMoE/mmseg_custom/models/backbones/LPMoE_modules.py`：`Module2_1` 使用残差注入，`Module2` 串联两次交互。另一个关键事实是 `MoEModel` 对空间平均特征做门控，其专家权重仍为图像级；不能用它来声称“作者实现了逐体素专家路由”。

适配判断：借鉴注入位置和残差结构；原来的2D deformable attention及冻结基础模型配置需要重写和验证，不直接复制到3D。

## 3. QME，ICCV 2025：按可靠性融合，不把存在等同于可靠

**A Quality-Guided Mixture of Score-Fusion Experts Framework for Human Recognition**，Jie Zhu等。[论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhu_A_Quality-Guided_Mixture_of_Score-Fusion_Experts_Framework_for_Human_Recognition_ICCV_2025_paper.pdf)；[作者代码](https://github.com/jiezhu23/QME_ICCV25)。

研究人脸/步态/人体信息的质量估计和分数融合，可用于思考“模态存在，但当前区域证据不可靠”的情况。已读取 `model.py` 中 `Mod_QE`、`Quality_Estimator` 和 `loss.py` 的 `ScoreTripletLoss`。

适配判断：把质量估计变成局部区域质量头，需要重新定义分割中的监督目标；原识别排名/三元组损失不能原样套到WT/TC/ET。可以先只用现有分割损失训练空间门控，另设质量监督消融，避免同时改变太多因素。

## 4. ReMoE，CVPR 2026：局部与全局专家按区域协作

**ReMoE: Region-Mixture Experts for Adversarially-Robust Vision Transformers**，Qinghao Zhong等。[论文](https://openaccess.thecvf.com/content/CVPR2026/html/Zhong_ReMoE_Region-Mixture_Experts_for_Adversarially-Robust_Vision_Transformers_CVPR_2026_paper.html)；[作者代码](https://github.com/zhongskr0114/ReMoE)。

以不同空间粒度的专家替换ViT的FFN，使用区域级路由，任务是对抗鲁棒分类。读取 `model_for_cifar/vit.py` 中 `Mlp_`、`ProjectedExpert` 和区域拆分，以及 `train.py`。

适配判断：支持“专家分工还可以来自空间尺度，而不只来自模态”的设计动机。但图像中心专家不能直接解释为肿瘤核心专家，固定图像中心也不适合病灶位置变化的MRI。作为第二阶段多尺度区域设计参考，不建议马上增加更多完整UNet。

## 5. SpectralMoE，CVPR 2026：逐token门控与跨模态特征融合

**Local Precise Refinement: A Dual-Gated Mixture-of-Experts for Enhancing Foundation Model Generalization against Spectral Shifts**，Xi Chen等。[论文](https://arxiv.org/abs/2603.13352)；[CVPR官方程序](https://media.eventhosts.cc/Conferences/CVPR2026/CVPR_main_conf_2026_15.pdf)；[作者代码](https://github.com/nudt-sawlab/SpectralMoE-main)。

面向遥感域泛化分割，对视觉/深度token分别路由，再融合结构信息。源码 `SpectralMoE/models/backbones/depthmoe.py` 将 `[B,N,D]` 展平为 `[B*N,D]` 做门控，确实具有token级选择。

**源码适配需谨慎核对数学。** 固定版本中 `einsum('bc,td->bt',...)` 等于两侧通道和的外积，通道索引没有共享；`einsum('bnn,bnc->bnc',...)` 只取attention对角线作缩放。二者都不是通常的通道点积/完整跨位置attention。已用独立数组验证等式，见 [spectral_source_algebra.json](literature/spectral_source_algebra.json)。这属于对当前源码表达式的核查，不能据此判断作者全部实验；迁移时应先确认论文意图并做等价性测试，不能直接把它当成标准attention库。

## 6. MoCE-IR，CVPR 2025：专家异质性来自能力和感受野

**Complexity Experts are Task-Discriminative Learners for Any Image Restoration**，Eduard Zamfir等。[论文](https://openaccess.thecvf.com/content/CVPR2025/html/Zamfir_Complexity_Experts_are_Task-Discriminative_Learners_for_Any_Image_Restoration_CVPR_2025_paper.html)；[作者代码](https://github.com/eduardzamfir/MoCE-IR)。

使用不同复杂度/感受野的专家处理复原任务。读取 `src/net/moce_ir.py` 的 `ModExpert`、`AdapterLayer`、`DecoderBlock` 及 `src/train.py`。

适配判断：为薄边界、小ET、大片区域提供不同感受野的轻量修正，比持续增加同构完整UNet更值得做单独对照。原复原任务损失及复杂度偏置不是本项目的现成分割损失。

## 7. 代码核查版本

| 仓库 | 固定commit前12位 | 重点 |
|---|---|---|
| konyul/MoME | `ddbec03ba05b` | query选专家、模态故障 |
| CSYSI/Controllable-LPMoE | `02c73635fc64` | 双向特征注入；其MoE门控为全局 |
| jiezhu23/QME_ICCV25 | `c80dc4e831d4` | 可学习质量、分数融合 |
| zhongskr0114/ReMoE | `d7b6af2a6cfb` | 区域/多粒度专家 |
| nudt-sawlab/SpectralMoE-main | `6c6a5e749f64` | token门控；attention表达式需复核 |
| eduardzamfir/MoCE-IR | `94203ce86052` | 复杂度与感受野不同的专家 |

每个 `literature/<owner>__<repo>/provenance.json` 包含完整commit、源文件路径和SHA256；对应 `source/` 是只读研究快照。迁移代码前还需遵守原项目许可，例如 MoCE-IR 说明为学术非商业许可。

**优先顺序：MoME 的局部query选专家 → LPMoE 的主干特征注入 → QME 的质量校准。** ReMoE/MoCE-IR用于之后的区域尺度实验；SpectralMoE提供思路及需核查的源码实例。本轮没有把这些方法换名后宣称为已验证的新agent算法。
