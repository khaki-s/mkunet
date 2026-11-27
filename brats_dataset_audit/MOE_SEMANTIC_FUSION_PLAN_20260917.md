# BraTS2021：MoE 日志复核与 300 epoch 改进方案

状态：已按用户要求实现两版 300 轮 trainer。执行与检查说明见 [/root/nnUNet/documentation/brats2021_semantic_moe_300.md](/root/nnUNet/documentation/brats2021_semantic_moe_300.md)。下文日志数字保留原分析快照；未启动正式训练。当前公共入口均为 300 轮，没有新增或恢复 200 轮类。

## 1. 当前日志支持的结论

依据 `nnUNetTrainer_BraTSMoENoPriorLoss200` 的训练日志及 `module_diagnostics.jsonl`，冻结分析到第 64 轮（日志 Epoch 63，2026-09-17 16:11:38）。

| 指标 | 第 10 轮 | 第 25 轮 | 第 50 轮 | 第 64 轮 |
|---|---:|---:|---:|---:|
| Router 梯度 L2 | 2.742e-5 | 4.967e-5 | 5.616e-5 | 2.339e-5 |
| 平均绝对残差系数 tanh(scale) | 0.00686 | 0.01432 | 0.02288 | 0.02414 |
| 特征改变量 RMS / 原特征 RMS | 0.1200% | 0.2256% | 0.3544% | 0.3458% |

第 64 轮 3×5 平均路由矩阵（列为 T1/T1ce/T2/FLAIR/joint）：

```text
q0: 0.199948  0.200088  0.199947  0.199316  0.200693
q1: 0.199983  0.200087  0.199829  0.199701  0.200336
q2: 0.200215  0.200071  0.199826  0.199315  0.200581
```

当前实际为四个单模态专家加一个联合专家，因此均匀值是 0.2。q0/q1/q2 没有独立类别监督，不能当成 WT/TC/ET 或 ED/NCR/ET 的语义权重。统计含背景；均值接近均匀不排除少量局部差异。

旁路贡献是完整模型 Dice 减去旁路模型 Dice，单位为百分点：

| 轮数 | WT | TC | ET | NCR |
|---|---:|---:|---:|---:|
| 25 | +0.00222 | +0.00080 | +0.00140 | 0 |
| 50 | +0.00159 | +0.00009 | -0.00167 | -0.00417 |

每次仅检查一个验证 batch；它们不是完整病例消融。但两次变化都很小，加上第 50 到 64 轮特征扰动基本持平，说明当前分支对这些输出的实际影响很弱。不能继续主要用“早期学习慢”解释。

日志 Epoch 50–59 的在线 pseudo Dice 均值：

| 模型 | WT | TC | ET |
|---|---:|---:|---:|
| Loss200 | 0.94153 | 0.93125 | 0.91240 |
| MoENoPriorLoss200 | 0.94010 | 0.94174 | 0.90795 |

模型总体仍在收敛，TC 有较好的在线趋势；由于验证 patch/增强不逐批配对，且旁路影响很小，不能把这 +1.049 个百分点直接归因于路由，也不能把 TC 的变化等同于 NCR 的变化。当前不建议仅为等待专家权重分化而延长这条结构至 300 轮；它可以保留作小残差特征 MoE 对照。

## 2. SimMLM 的 loss 是否强制专家权重不同

本地核对文件：`reference_code/SimMLM-main/loss/blended_loss.py`、`train/trainer_joint_training.py`、两个 `configs_*.py`、两个 `pipeline_*.py`、`models/dmome.py`、`models/nnunet.py`、`dataset/processors.py`。

MoFe 的本地实现对 Dice loss 和 BCE loss 分别比较多模态与少模态样本，然后取正部：

\[
L_{rank}=\operatorname{mean}[D^+-D^-]_+
+\operatorname{mean}[B^+-B^-]_+.
\]

总目标是成对样本的分割损失加 `0.1 L_rank`。这里没有专家权重差异项、去相关项、熵最小化项或负载均衡项。若多模态损失低于少模态损失，即使权重均匀，排序损失也可以为零。它鼓励性能排序，不能保证每病例的排序总成立。

独立预训练则给每个专家自己的分割损失，这是与当前实现更直接的差异。论文 Fig. 3 是 BraTS2018 官方评估集上按分割任务统计的平均权重；用户给出的数值可作解释参照，不是本数据必须拟合的物理常数。TC 权重也不是 NCR 权重。[论文方法与 Fig. 3](https://arxiv.org/html/2507.19264v2#S3)。

| 本地代码中的实际配置 | SimMLM-main | 当前特征 MoE |
|---|---|---|
| 专家 | 4 个独立单模态 UNet | 4 个单模态浅层卷积 + 1 个浅层联合专家 |
| 单专家通道 | 8/16/32/64/80/80 | 宽度 8，3×3×3 和 1×1×1 卷积 |
| 专家输出 | WT/TC/ET logits | 没有直接语义的特征 |
| 单专家学习 | 独立 Dice+BCE 预训练 | 没有独立分割监督 |
| 融合 | 每样本、每输出区域的 logit 加权和 | 三个 latent query 融合特征，再投影到 skip |
| 主干旁路 | 默认 DMoME 没有另一条原 nnU-Net 主干旁路 | 原 nnU-Net 可独立完成分割 |
| 残差抑制 | 无当前这种 1e-3 skip 残差系数 | 存在 |
| 优化器 | Adam，无显式 weight decay 参数 | SGD，momentum 0.99，weight decay 3e-5 |
| 预训练配置 | 每专家 500 epoch，lr=0.01 | 无 |
| 联合配置 | 300 epoch，lr=0.001 | 200 epoch，初始 lr=0.01，Poly |
| 输入处理 | 随机缺模态成对训练 | 四模态完整 |

以上学习率取自本地可执行配置；不是把论文文本的学习率表述与配置混为一谈。SimMLM 的 epoch 按 DataLoader 遍历定义，不等于这里固定 250 iteration 的 epoch。四个完整结构 UNet 不等于四个原尺寸 nnU-Net：默认通道是原尺寸的四分之一，不能只因“完整专家”便判定不可行。

## 3. 当前结构为什么容易被主干绕过

现有 `F'=F+tanh(alpha) U_theta` 对专家参数的梯度含 `tanh(alpha)`，而对 alpha 的梯度不含同一个小系数。专家没有直接任务监督，只能通过小残差和后续 decoder 收到信号；同时原主干已经能完成任务。因此专家能力、路由分工和主干使用该分支，三者都缺少强约束。

另外，latent query 经任意线性投影混回通道，行名称无法固定其类别语义。仅增大 alpha、降低温度或强迫低熵，可以改变权重外观，但没有解决专家输出是否具备独立分割能力的问题。

语义 logit 融合具有不同的路由信号。对某个区域 c，令 `z_c=sum_m w_cm z_mc`，有：

\[
\frac{\partial z_c}{\partial a_{cm}}=w_{cm}(z_{mc}-z_c).
\]

这里比较的是同一个区域的专家答案。独立监督使这些答案具有共同语义；权重差异应来自预测能力和互补性，而不是预先规定。

## 4. 其他论文对完整四模态任务的启发

| 文献 | 已核对内容 | 本任务的用法 |
|---|---|---|
| [UniME](https://arxiv.org/html/2604.22177v1#S3.S3) | 分割阶段用共享权重 decoder 为各模态 encoder 提供辅助预测与独立梯度；主输出、辅助输出、深监督均有 loss | 优先借鉴独立辅助监督与多尺度模态表示；不必先替换成其 ViT 主干 |
| [PNDC](https://github.com/yansheng-qiu/PNDC) | 官方摘要讨论局部正负贡献；训练代码包含融合、独立分支、中间输出和局部校准损失 | 用同位置的单模态/融合错误定位可靠性问题；不假设更多模态在所有位置必定更好 |
| [REDNet](https://ieeexplore.ieee.org/document/11087642/) | 已核对官方摘要：模态内一致性、跨模态差异、证据折扣融合；含 BraTS2021 | 用作局部质量建模依据；没有取得完整实现，不能把简单 sigmoid gate 称为 REDNet 复现 |
| [VNG-DGNN](https://openaccess.thecvf.com/content/CVPR2026/html/Tao_Virtual_Nodes_Guided_Dynamic_Graph_Neural_Network_for_Brain_Tumor_CVPR_2026_paper.html) | 已核对官方摘要：虚拟节点及随模态可用性变化的图连接 | 当前四模态完整，优先级低于直接专家监督和可靠性融合 |

这些方法不是都通过一个“专家多样性正则”让权重分开。尤其 UniME/PNDC 的独立分支监督，值得比 MoFe 更早引入当前代码。

## 5. 推荐的第一版：有独立监督的语义 MoE

此处为基于现有 nnU-Net 的新适配方案，不称为 SimMLM、UniME 或 PNDC 的完整复现。

1. 保留原四通道 nnU-Net，输出联合模态 logits `z_joint`；这条路径继续处理 NCR 所需的跨模态关系。
2. 四个单模态分支分别输出三个 WT/TC/ET logits `z_m`。优先直接调用本地 SimMLM 的 `UNet` 类，采用其 8/16/32/64/80/80 通道配置。不要继续把两个卷积层的特征称为已有分割能力的专家。
3. 第一版采用每个 patch、每个区域的四专家 softmax 路由：`w` 的维度为 B×3×4，`z_moe,c=sum_m w_cm z_mc`。这四个权重的类别含义由输出头固定。
4. 保留联合输出与 MoE 输出的显式融合：`z_final,c=(1-beta_c)z_joint,c+beta_c z_moe,c`。beta 用 sigmoid 参数化，联合阶段可从 0.2 开始；这是待验证的工程起点，不是论文参数。
5. 关键：MoE 输出和每个专家都直接接受 loss，不让全部梯度再次被 beta 抑制。第一版不加 MoFe、不设论文数值先验、不强制专家权重差异。

建议联合阶段起始目标：

\[
L=L_{ExclusiveHierarchy}(z_{final},y)
+0.25L_{region}(z_{moe},y)
+0.25\frac{1}{4}\sum_m L_{region}(z_m,y).
\]

现有主干低分辨率深监督按原权重保留。上式主输出继续使用现有的互斥/层级损失；辅助项先用 region Dice+BCE。0.25 是新方案的起始超参数，后续只做必要的单项消融。若单模态专家在某类上能力较弱，不要求它追平全模态模型，更不要求所有分支特征正交。

先运行有监督的语义 MoE，再用相同专家、相同辅助损失、相同预热的固定 1/4 融合作对照。这样才能检查学习路由的价值。联合主干占比 beta 与四模态内部权重分别记录；不能把四权重直接当作整个模型的总贡献。

## 6. 第二版再加入局部质量；MoFe 为独立后续消融

局部路由可写成 `w_cm(v)=softmax_m(a_global,cm+r_cm(v))`，local 分支从零输出开始，不修改 MRI 输入强度。不能把低概率熵无条件当成正确性或图像质量。

一个可检验的训练校准方案：从各专家与训练 GT 的局部 BCE 计算 detached 误差 `ell_cm(v)`，构造 `t_cm(v)=softmax_m(-stopgrad(ell_cm(v))/tau)`，再用小权重的 KL(t||w) 监督 router。误差可在局部邻域平均；前景与背景分开归一化以免背景淹没信号。tau 和校准权重先固定一个起始值再验证；不与第一版同时加入。

这是基于错误可靠性的自定义方案，不能称为 PNDC/REDNet 原始公式。误差相近时 t 允许均匀，因而没有“强行让每位专家不同”的要求。GT 仅用于训练监督；推理 router 只能读取影像、特征或专家预测。

若后续需要 MoFe：从同一增强后的训练 patch 构造完整四模态与少一个模态的配对输入；保持标签和位置一致。可直接调用原 `BlendedLoss` 取得 `ranking_loss` 字段，避免把其中已有的分割项再重复相加。原类使用 sigmoid+BCELoss，放在 GPU autocast 外用 FP32 计算，不能直接在 FP16 autocast 中照搬调用。原 `PairedDataset` 两路会独立裁剪/增强，当前适配选择同 patch 配对是明确的改动。

完整四模态是主任务，先保留完整输入训练的主体，不直接照搬覆盖所有 15 种可用模态组合的训练分布。先用不加排名的对照确认语义 MoE有效，再判断 MoFe 是否改善完整模态的结果。

## 7. 300 epoch 与代码职责

按总计 300 epoch 设计一版可执行路线：前 50 轮训练联合主干与四个专家的独立任务损失，router 固定均匀，主输出使用联合分支；后 250 轮启用语义路由及上面的联合目标。第一阶段专家损失系数设为 1（四专家平均），第二阶段设为 0.25。这是预算内的预热方案，不等于官方每专家 500 轮预训练。

这里不再以 epoch 不匹配阻止新实验。Loss300 作为结构增益的直接参照；Baseline300 对应用户已经安排的基线补充。第一版仍沿用现有 SGD/Poly，避免同时更换优化器；若以后测 Adam，应作为另一项独立实验。

| 文件 | 计划修改职责 |
|---|---|
| blocks.py | 新的区域语义 router、四专家融合；以后独立添加局部可靠性校准 |
| network.py | 保留 nnU-Net 联合主干，直接调用四个官方轻量 UNet；训练提供显式辅助输出，验证/推理保持 nnU-Net tensor/list 协议 |
| trainer.py | 300 轮、50/250 阶段切换、辅助 loss、AMP、checkpoint 和阶段记录 |
| 统一注册文件 | 新增独立 300 类名，沿用用户已完成的其他 300 类定义 |
| diagnostics.py | 分支梯度、各专家 Dice、语义路由分布、beta、固定验证样本的专家移除与权重改均匀消融 |

已注册 `nnUNetTrainer_BraTSSemanticMoELoss300` 与 `nnUNetTrainer_BraTSSemanticMoEUniformLoss300`，分别对应启动脚本的 `semantic_moe_loss` 与 `semantic_moe_uniform_loss`。实现采用独立的 `semantic_blocks.py`、`semantic_network.py`、`semantic_trainer.py`；共享的 ExclusiveLoss 公式保留。

300 轮要在 `initialize()` 创建 Poly scheduler 之前设置 `num_epochs=300`；只修改打印数字或运行中的源文件不会自动改变已创建的 scheduler。现有运行按 200 的学习率日程启动，若续到 300，应明确记录阶段变化；新 300 类从头运行最容易保留清晰语义。

复用边界与必要适配：

- 固定 SimMLM `models/nnunet.py` 的 UNet 类并直接调用；唯一文件级改动为将演示用 torchsummary 导入移入 __main__，类本身不变。不用通用 models 包名污染全局 import 路径。
- 四专家输入通道均为 1。下采样 strides 采用当前 plans 的最后一级 `[2,2,1]`，使 128×160×112 的 skip 尺寸匹配；这是构造参数适配。
- 原 `DMoMEOutputLevel` 绑定固定 Linear(256,12)、128³ dummy 输出和 `.cuda()`；不能在当前 patch 上无适配直接使用。当前 router 保留五层卷积设计，按实际 patch 推导 Linear 输入 320；未使用自适应池化，以避免其 CUDA 反向的确定性限制。
- 不搬入 SimMLM 的原始数据转换、0/-1 标签修正、BraTS2018 split 或测试导出映射，继续使用当前 Dataset137 流程。
- 所有阶段状态由当前 epoch 决定并记录；专家权重完整存入当前实验 checkpoint，避免恢复时依赖外部可变文件。
- 已完成 CPU 合成梯度/阶段/恢复检查、实际 plans 的初始化一致性、完整 patch 的 meta 形状以及真实增强 batch 一致性检查。当前无 GPU，完整 patch CUDA/AMP/显存检查留待有卡后执行 semantic_check --gpu；正式训练由用户启动。

