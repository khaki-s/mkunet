# 独立小 Generalist LegacyV2 与 SharedJoint LegacyV2

核对日期：2026-11-11。下述结论来自实际注册类、forward、loss、训练记录，以及两模型各自 `fold_0/test100_15_modalities`。图表都用 **checkpoint_best、相同100例、15种模态组合**，不混用 val80 或其他 checkpoint 的结果。相关模型源码的 SHA256 与对应训练时保存的 `agent_v2_source_hashes.json` 一致。

**两者不是简单地把第五专家缩小或放大。核心区别是：独立 G 提供一个有自己参数、自己监督的多模态估计；SharedJoint 把主干 J 的本次输出和特征再次作为第五通信节点，参数、特征和梯度都与主干共享。**

## 1. 输入：多出来的4通道是什么

MRI 原始通道顺序固定为 `T1, T1ce, T2, FLAIR`。`x_a` 是缺失模态已置零的图像 `[B,4,D,H,W]`。`a` 是每例的四个可用性标志 `[B,4]`。

| 通道 | 小 G 的输入内容 | 是否随空间位置变化 |
|---|---|---|
| 0–3 | T1、T1ce、T2、FLAIR 的 MRI 强度，缺失通道为0 | 是 |
| 4 | `a_T1`，有T1为1，没有为0 | 否，整张图同一值 |
| 5 | `a_T1ce` | 否 |
| 6 | `a_T2` | 否 |
| 7 | `a_FLAIR` | 否 |

`broadcast(a)` 是把每个标志复制到所有体素，不是生成新的影像、标签、GT或mask。

例如只有 T1、T1ce、FLAIR，`a=[1,1,0,1]`。某体素的输入为：

```text
x_a:                [1.2, -0.7, 0.0, 0.4]
broadcast(a):       [1,    1,   0,   1  ]
concat 后8通道:     [1.2, -0.7, 0.0, 0.4, 1, 1, 0, 1]
```

这样模型可区分“某体素恰好强度为0”与“整种模态不可用”。只有 FLAIR 时为 `[0,0,0,x_FLAIR,0,0,0,1]`。**SharedJoint 的 J 只吃前4个 MRI 通道；其可用性信息用于外部缺失屏蔽和路由，没有作为4张常量图输入 J 的卷积。**四个物理专家始终各读自己的单通道 MRI。

## 2. 架构与训练对照

| 对比项 | 独立小 G LegacyV2 | SharedJoint LegacyV2 |
|---|---|---|
| 独立网络 | 主干 J＋4个单模态专家＋G，共6套 | J＋4个单模态专家，共5套 |
| 第五通信节点 | 独立 G 的输出与特征 | J 本次前向的输出与 decoder 特征 |
| 第五节点输入 | 4 MRI＋4可用性图 | J 的4 MRI输入，无第二次J前向 |
| 第五节点宽度 | `[8,16,32,64,80,80]` | J 为 `[32,64,128,256,320,320]` |
| J 是否参与通信 | 不参与 | 参与发送和接收，未 detach |
| raw 第五节点的 local loss | 有，监督 G | 无，raw J 不重复计入 local |
| refined 第五节点的辅助loss | 有，监督通信后的 G | 有，监督通信后的 J |
| 总参数，去除参数别名重复计数 | 40,586,247 | 38,660,696 |
| main深监督 | 高分辨率融合输出＋J粗尺度输出 | 同左 |

小 G 还使用当前 vendor UNet 的 decoder；J 使用官方 PlainConvUNet，不能把它们描述成“除大小外完全一样”。参数数值已通过 CPU 构建核验，见 [parameter_verification.json](parameter_verification.json)。

两模型共享训练日程，均为从头训练、seed0、300轮、250 iterations/轮、batch2、patch `128×160×112`。优化器同为 SGD、lr0.01、momentum0.99、weight decay3e-5。

| epoch（从0计） | 输入与开启模块 | 总损失 |
|---|---|---|
| 0–49 | 完整4模态；各分支预热；路由/beta/通信未训练 | `main + local` |
| 50–99 | 相同规则的模态丢弃；开启路由与beta融合 | `main + 0.25 local + 0.25 fusion` |
| 100–299 | 再开启1轮专家通信 | 上式＋`lambda(t) refined` |

`lambda(t)` 从 epoch100 的0线性升至 epoch119 的0.1，之后保持0.1。“独立分支”指参数与输出独立，**并不是依次单独跑6次训练**；每个 batch 计算一个总loss、一次 backward，由同一个优化器更新本阶段启用的参数。

两个实际 Legacy 入口都设置 `include_self=False、output_gate=False、conditional_beta=False`。不要把基类默认的自注意力/输出门控讲成这两个模型已启用的机制。

## 3. “只监督最高分辨率”究竟指什么

G 和四个单模态专家都只把最终 `[B,3,128,160,112]` 输出与同尺寸 GT 区域图比较，3通道分别是 WT、TC、ET。**这只是没有在它们的粗尺度分割头上另加直接loss；encoder、瓶颈和decoder依然通过链式反传训练。**代码只冻结没有使用的粗尺度 segmentation heads。

主干的 main 则使用多尺度监督：

| 输出网格 | 被监督的输出 | 权重 |
|---|---|---:|
| 128×160×112 | 最高分辨率最终融合输出 | 8/15 |
| 64×80×56 | J 的粗尺度输出 | 4/15 |
| 32×40×28 | J 的粗尺度输出 | 2/15 |
| 16×20×14 | J 的粗尺度输出 | 1/15 |
| 8×10×7 | J 最粗输出 | 0 |

令 `L_R=区域BCE+Dice`。main 每尺度的损失是 `L_R + 0.1 exclusive + 0.05 hierarchy`；local、fusion 使用 `L_R`；refined 使用非负的 `BCE+(1-Dice)`。因此“共同使用分割监督”不等于“每条路径使用完全相同loss”。nnU-Net Dice项的符号/常数也使loss可以为负，不能仅凭绝对loss大小比较训练强度。

有 k 种可用物理模态时，直接 local 监督还存在以下真实差异：

\[
L_{local}^{G}=\frac{\sum_{i=1}^{k}L_R(z_i)+L_R(z_G)}{k+1},\qquad
L_{local}^{SJ}=\frac{\sum_{i=1}^{k}L_R(z_i)}{k}.
\]

例如融合阶段完整模态下，每个物理专家的 local 系数为 **0.25/5=0.05 对 0.25/4=0.0625**；单模态下为 **0.125 对0.25**。这是同名0.25系数下不同的梯度分配，不能称两模型监督预算完全相同。

| 参数 | 独立 G 的梯度来源 | SharedJoint 的梯度来源 |
|---|---|---|
| J | main 高分辨率旁路与粗尺度 | 同左；另有 fusion/refined，以及向其他节点发送消息的间接路径 |
| 四个物理专家 | local；main/fusion/refined 经输出和通信反传 | 同类路径，但local归一化分母不同 |
| 独立G | 自己的local＋main/fusion/refined | 无独立G参数 |
| router w | main最高分辨率＋fusion | 同左 |
| beta | main最高分辨率 | 同左 |
| QKV与通信纠错头 | main最高分辨率＋fusion＋refined | 同类loss，但节点中包含共享J |

训练阶段未开启的模块不收到这些梯度。尚未测量梯度余弦，不能将“多路径反传”直接断言为“发生梯度冲突”。

## 4. 路由权重、beta与实际输出占比

两模型最终都做 **logits加权相加**，不是把五张最终mask cat 后交给主干重新解码：

\[
z_{F,c}=(1-\beta_c)z_{J,c}+\beta_c\sum_m w_{c,m}\tilde z_{m,c}.
\]

- `w`：有效节点内部的路由权重，按 WT/TC/ET 分别归一化，和为1；由 patch MRI 驱动。
- `beta`：三个可学习的全局标量，本次两模型不随病例或缺失组合改变。
- 真正的输出路径系数：专家为 `beta*w`，J旁路为 `1-beta`。
- 通信 QKV 的 `alpha`：表示节点之间消息如何分配，是另一个量；本图不把它混作 `w`。

以下是全模态100例等权平均，百分比保留3位小数。每行未取整前为100%；G/J节点均指通信后的节点。

| 模型/区域 | beta | J旁路 | FLAIR路径 | T1路径 | T1ce路径 | T2路径 | G/J节点路径 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 小G / WT | 61.706% | 38.294% | 31.631% | 4.361% | 4.041% | 13.557% | 8.116% |
| Shared / WT | 84.876% | 15.124% | 32.377% | 7.127% | 7.612% | 14.604% | 23.157% |
| 小G / TC | 54.030% | 45.970% | 5.626% | 3.792% | 40.223% | 2.247% | 2.142% |
| Shared / TC | 85.954% | 14.046% | 12.683% | 9.198% | 27.623% | 8.752% | 27.698% |
| 小G / ET | 55.712% | 44.288% | 5.490% | 2.801% | 42.353% | 1.797% | 3.271% |
| Shared / ET | 83.808% | 16.192% | 11.486% | 8.283% | 31.277% | 7.225% | 25.537% |

**Shared 的两个 J 路径不能当成两个独立模型。**代码中 `z_J_refined=z_J+0.1*delta_J`，因此展开后 raw J 的直接系数为：

\[
1-\beta+\beta w_J.
\]

其 WT 为 `15.124%+23.157%=38.280%`，几乎等于小 G 的 J旁路38.294%。TC为41.744%，ET为41.729%。所以“Shared beta更高→J被忽略→效果变差”是不成立的解释。展开只是输出路径代数；delta和其他专家输出仍依赖J通信，不能将这个系数等同于总梯度或因果贡献。

附件式图已重新由两份各22,500行的原始路由表生成：

![专家内部路由权重](routing_conditional.png)

![包括beta和主干旁路的实际输出路径](routing_effective_paths.png)

横向紧凑汇报图：[全模态路径对比PNG](fullmodality_coefficients.png)。矢量版：[条件路由PDF](routing_conditional.pdf)、[有效路径PDF](routing_effective_paths.pdf)。原始数值：[全部15组合CSV](weights_by_mask.csv)、[全模态CSV](fullmodality_path_coefficients.csv)、[共享J展开CSV](shared_raw_joint_expansion.csv)。

## 5. 可以怎样解释效果，哪些不能当作已证明

真实 test100 对照如下；均为同一组 best-checkpoint 评价，Dice百分比保留3位小数。

| 模型 | 全模态WT | 全模态TC | 全模态ET | 15组合均值WT | 15组合均值TC | 15组合均值ET |
|---|---:|---:|---:|---:|---:|---:|
| 小G | 92.327% | 93.324% | 89.110% | 89.025% | 85.853% | 77.557% |
| SharedJoint | 92.031% | 93.008% | 89.200% | 88.775% | 85.524% | 77.320% |

Shared 并不是每项都更差：全模态ET略高0.090个百分点。因此，应解释观察到的整体趋势，不能挑权重编造每个区域都成立的因果故事。

适合汇报的表述：**小 G 将“直接主干分割”与“参与多模态协商的联合专家”分成两个参数角色。主干保留直接预测和多尺度监督，G 用较小容量、显式缺失信息和独立分割监督提供补充证据；SharedJoint把两个角色压在同一组参数上，减少了独立估计，也增加了主干承担的辅助目标。当前结果更支持角色分离，但还不能证明其优势完全来自正则化。**

权重与这个解释相容：小G的ET/TC输出主要经过J和T1ce，G的直接系数仅3.271%/2.142%，在缺T1ce的若干组合中G占比则变大。G也给其他节点发消息，所以直接系数小不表示没有间接作用。Shared的第五列高并不代表新增了一个更强的独立专家。

“隐式正则化”可作为假说：小容量辅助分支可能限制补充函数的复杂度、减轻一个主干同时完成多个角色的优化压力。**代码没有G专属的熵、KL、专家独立性或多样性正则项**；共同的weight decay/层级loss不能单独解释差异。可用误差混合的协方差公式提供动机，但尚未测量误差相关性，Dice也不是线性目标，不能称为数学性能保证。

若验证这个假说，优先控制：①Shared是否也获得8通道可用性输入；②对齐local监督的总梯度预算；③固定beta对照；④独立G与参数共享G的配对多seed；⑤记录各loss对J的梯度余弦以及分支误差相关性。无需现在修改已有消融类或覆盖已跑结果。

## 6. 代码与可重复核验

输入和通信：[generalist/blocks.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py:23)；独立G融合：[generalist/network.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/network.py:29)；共享J前向：[shared_joint/network.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/shared_joint/network.py:39)；G损失：[generalist/trainer.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/trainer.py:59)；Shared损失：[shared_joint/trainer.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/shared_joint/trainer.py:63)。

重画命令（仅读原始结果，CPU统计，不训练、不重推理）：

```bash
env MPLCONFIGDIR=/tmp/brats_model_plot_cache \
  /database2/chujingyi_env/nninteractive/bin/python \
  /data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/model_comparison/generate_model_comparison.py
```

已检查：相同100例、每模型15组合×3区域×5节点、键唯一、缺失专家权重为0、逐例路由和为1、`effective=beta*w`、逐例总路径系数和为1、beta跨所有病例/组合恒定、完整manifest和实际训练开关。来源和SHA见 [provenance.json](provenance.json)。图为病例内滑窗/TTA汇总后再按病例等权平均，并非所有patch混在一起加权，也不是因果贡献图。
