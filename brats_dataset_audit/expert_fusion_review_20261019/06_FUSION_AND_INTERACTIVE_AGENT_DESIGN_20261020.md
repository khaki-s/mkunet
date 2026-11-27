**五专家融合解释与 LLM／人工交互分割设计建议**

核查日期：2026-10-20。依据用户提供的文献清单、工作区当前源码、10月19日已保存的验证分析，以及在线核对的 RaMA 作者仓库。本文是设计说明；没有新增网络实现、修改 checkpoint、启动训练或调用外部视觉语言模型发送病例影像。附件中的历史实施约定按研究背景理解，不作为本次用户请求之外的指令。

**1．当前实际有几个网络，各自看什么**

当前五专家实现为 `BraTSGeneralistAgentUNet`。第五专家独立于 joint UNet，所以共有一个主干加五个专家分支。

| 分支 | 输入 | 输出 |
|---|---|---|
| Joint UNet | 四通道 MRI；缺失模态先归零 | WT／TC／ET 的 logits；另有低分辨率深监督输出 |
| T1 专家 | T1 一通道 | 同样三个区域 logits，并可提取 decoder 特征 |
| T1ce 专家 | T1ce 一通道 | 同上 |
| T2 专家 | T2 一通道 | 同上 |
| FLAIR 专家 | FLAIR 一通道 | 同上 |
| Generalist 专家 | 四通道已遮蔽 MRI＋四通道广播的可用性标志 | 同样三个区域 logits 和可选 decoder 特征 |

五个专家按输入信息分工，不是五个不同肿瘤类别。四个单模态专家都预测 WT／TC／ET。Generalist 只能使用实际可用的图像；它没有补回缺失的观测。

物理模态 mask 是 `[B,4]`，专家 mask 是 `[B,5]`，后者追加一个有效的 Generalist 位。缺失的单模态专家不执行，路由权重为零。在至少一个物理模态存在的任务设置下，Generalist 可用。

代码：[专家构建及输入](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py:25)、[五专家 forward](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/network.py:31)。

**2．融合的确有加法，但经过两个层次的可学习加权**

设 `c` 为 WT／TC／ET，`v` 为体素，`m` 为专家，`z_J` 为主干 logits，`z̃_m` 为修正后的专家 logits。融合为：

\[
z_{E,c}(v)=\sum_{m=1}^{5}w_{c,m}(x,a)\,\widetilde z_{m,c}(v),
\]
\[
z_{F,c}(v)=(1-\beta_c)z_{J,c}(v)+\beta_c z_{E,c}(v).
\]

第一层：router 从已遮蔽 MRI 提取特征，经线性层产生 `[B,3,5]` 分数，用 expert mask 屏蔽不可用专家，再沿专家轴 softmax。它可学会 WT 多用某个专家、ET 多用另一个专家。当前 router 的特征提取器没有额外拼接四位可用性通道；可用性还通过输入归零和 softmax 屏蔽体现。

第二层：`beta` 决定最终结果中主干与专家集合的混合比例。当前注册的这些 trainer 继承 `conditional_beta=False`，因此 `beta=sigmoid(beta_logit)` 是三个跨病例共享的可训练标量。代码虽然支持条件 beta，但不能把未开启的分支当成当前功能。

数学上是 logits 的加权和，不是拼接后卷积，也不是 sigmoid 概率的平均。不同分支的 logit 尺度仍可能影响结果。`w` 没有 D／H／W 维度，同一个 patch 内同一区域头的专家比例相同；滑窗之间可以变化。

实际代码：

```python
moe = self.semantic.fuse(refined, weights)
blend = beta[:, :, None, None, None]
final = (1-blend)*joint.float() + blend*moe
```

仅最高分辨率输出被换成 `final`，其余深监督输出来自原 joint decoder。依据：[router、beta、fuse](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py:63)、[最终混合](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/network.py:44)、[trainer 默认选项](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v1/trainer.py:24)。

**3．已有 attention 用在专家之间，接收者不是 joint UNet**

通信流程为：每个专家取约 1/8 尺度 decoder 特征 → 各自 1×1×1 投影 → 空间平均产生 Q／K → 按接收专家、区域头、发送专家计算注意力 → 聚合保留空间维度的 V → 与本专家特征、预测分歧一起送入卷积残差头 → 修正该专家自己的 logits。

因此消息和残差可以有局部空间变化，不能说当前完全没有局部信息。但选择发送专家的注意力系数来自池化状态，没有体素维度。joint UNet 没有参与这组 Q／K／V。

还要区分当前源码里的两类设置：

| 注册类 | 消息候选 | 注意力输出 gate |
|---|---|---|
| GeneralistV2Loss300 | 包含自身及可用同伴 | 有 query 相关 sigmoid gate |
| GeneralistLocalV2Loss300 | 仅自身 | 有 |
| GeneralistLegacyV2Loss300 | 仅可用同伴 | 无 |
| GeneralistLegacyLocalV2Loss300 | 消息与分歧输入置零，保留自身特征修正 | 无 |

10月19日分析中的 Comm5／Local5 对应 Legacy 版本。注册了新版本不表示该版本已有相同训练结果。依据：[注册类](/data02/chujingyi/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py:5)、[通信实现](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py:134)。

当前存在三种不同的系数：专家通信 attention 决定接收谁的消息；router 的 `w` 决定采用哪个专家的输出；`beta` 决定采用多少专家集合输出。新版通信另有消息输出 gate，不能把它们都称为同一个融合权重。

**4．专家如何影响主干训练**

目前不存在专家特征进入 joint encoder／skip／decoder 的路径。最终融合损失同时训练这些分支，专家改变最终预测后，会改变 joint 所面对的损失梯度；这属于共同优化。

对最高分辨率损失，当前 `w` 和 `beta` 不读取 joint 特征，因此直接路径为：

\[
\frac{\partial L_0}{\partial z_{J,c}(v)}
=(1-\beta_c)\frac{\partial L_0}{\partial z_{F,c}(v)}.
\]

实际总梯度还包括深监督权重和低分辨率分支。专家辅助损失直接更新专家／相关融合模块，不直接更新独立的 joint 参数。当前也没有专门用专家预测监督 joint 输出的蒸馏项。依据：[实际损失](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/trainer.py:57)。

10月19日保存的 Comm5 全模态验证统计中，WT／TC／ET 的 beta 分别约为 0.6169／0.5403／0.5570；专家集合内，WT 给 FLAIR 的平均权重约 0.5109，TC／ET 给 T1ce 的平均权重约 0.7419／0.7534。这说明学到了区域头之间的分工，但权重不是因果贡献，也不能证明局部预测正确。依据：[原统计](/data02/chujingyi/brats_dataset_audit/expert_fusion_review_20261019/analysis/validation_routing.csv)。

**5．参考附件论文，对自动分割代码的修改顺序**

优先做两个独立实验，先确定哪个环节有效。

| 优先级 | 修改 | 解决的问题 | 文献依据与适配边界 |
|---|---|---|---|
| 1 | 空间变化的专家权重和 joint／expert beta | 同 patch 内某专家在病灶中心可信、在边缘或假阳性处不可信 | [MoME](https://arxiv.org/abs/2503.19776) 是按 object query 选专家；本项目改为 3D 局部选择，需要独立验证 |
| 2 | joint decoder 接收专家特征的残差 adapter | 让专家证据实际参与主干解码 | [LPMoE](https://arxiv.org/abs/2510.21114) 使用双向特征交互；其 2D 模块不能直接等同本文的 3D 实现 |
| 3 | 局部质量估计和校准 | 可用模态或高置信预测仍可能错误 | [QME](https://arxiv.org/abs/2508.00053) 提供质量引导融合思路；分割质量标签和损失需重新设计 |

第一步可在约 1/8 尺度使用 joint 特征／粗预测、专家特征／粗预测和可用性标志，预测局部分数增量：

\[
\alpha_{c,m}(v)=\operatorname{maskedSoftmax}_m[s_{c,m}+\delta s_{c,m}(v)],
\quad \beta_c(v)=\sigma[b_c+\delta b_c(v)].
\]

先分别测试只改 alpha、只改 beta，再组合。新增输出层零初始化，复用旧分数而不是对已有零权重取 log。上采样后保持权重非负、专家轴归一化；缺失专家仍严格屏蔽。第一轮保持现有分割损失，质量监督另做消融。

第二步让 joint 局部特征为 query，专家特征为 key／value，在同一位置的专家轴上聚合：

\[
A_{m,c}(v)=\operatorname{maskedSoftmax}_m
\left(\frac{(W^Q_ch_J(v))^T(W^K_ch_m(v))}{\sqrt d}\right),
\]
\[
h'_J(v)=h_J(v)+\lambda W_O\operatorname{Concat}_c
\left[\sum_m A_{m,c}(v)W^V_ch_m(v)\right].
\]

首先只接一个 decoder stage；该 attention 沿专家轴计算，避免全体积两两位置 attention。独立投影／归一化各网络特征。输出投影零初始化，残差尺度固定为非零，避免两个串乘因子同时为零导致不学习。需要暴露主干 decoder 的中间 stage，在继续解码前注入，不应完整解码两遍。

ReMoE／MoCE-IR 的多粒度或不同感受野适合后续轻量修正器实验。SpectralMoE 的源码表达式核查已在附件说明；其代码不宜未经数学核对直接移植。目前还没有证据要求继续增加完整 UNet 专家数量。

10月19日验证分析中 Comm5−Local5 的 missing14 平均差为 +0.1192 个百分点，病例配对区间跨零；这支持优先改造局部融合，而不是预设通信已经是提升的主要来源。这是历史验证分析，本文没有重新运行完整评估，也不把它表述为当前最终测试结论。依据：[失败分析](/data02/chujingyi/brats_dataset_audit/expert_fusion_review_20261019/02_FAILURE_CASES.md)。

**6．RaMA 应借鉴的闭环**

RaMA 的作者仓库将流程组织为：源模型预测 → 多模态 LLM 检查原图／预测叠加图，输出评分和疑似 FP／FN 点 → SAM 变体修正、投票 → 修正伪标签指导目标模型适配。它的核心用途是伪标签改进与域适配；用户的 3D 多模态脑肿瘤交互任务需要额外设计。[作者仓库](https://github.com/TianyuZhang-hdu/RaMA)、[官方论文页面](https://papers.miccai.org/miccai-2026/0975-Paper4948.html)。

源码中 `fn_points` 被送成正点，`fp_points` 被送成负点；三个 SAM 的掩码逐像素多数投票。[修正源码](https://github.com/TianyuZhang-hdu/RaMA/blob/main/src/refinement/sam_refine.py)。微调代码把每个器官的 LLM 总分除以 100，作为样本／器官级 Dice 加权因子；它不是逐体素可靠性校准。[微调源码](https://github.com/TianyuZhang-hdu/RaMA/blob/main/src/finetune_target.py)。

这些是可参考的接口和流程，不保证三个相似工具投票优于原模型；一致错误仍可能出现。LLM 自报分数也不能直接当作正确率。RaMA 本身以切片心脏任务为背景，不能把二维投票原样用于 ET／TC／WT 嵌套的三维结果。

**7．推荐的项目结构：自动分割器＋交互修正器＋控制器＋反馈训练**

```mermaid
flowchart TD
    X[可用 MRI 与物理 mask] --> S[现有 joint 与五专家自动分割]
    S --> P[初始预测 分歧与候选 ROI]
    P --> C[控制器 接收文字与人工提示]
    H[正负点 框 画笔] --> C
    C --> R[带提示的 3D 修正器]
    X --> R
    P --> R
    R --> V[更新局部预测并检查约束]
    V --> C
    V --> D[人工确认的修正及标注范围]
    D --> T[离线增量训练和独立验证]
```

先让已有五专家提供自动分割及错误候选，不需要把五个 UNet 改成五个 LLM。候选区域可以来自专家分歧、预测熵、连通域、层级冲突等信号；这些是疑似错误线索，不是真实错误标签。低分歧也不代表正确，空预测时还应允许人工框选新病灶。

控制器负责理解意图、绑定位置、选择工具、保存历史、决定下一轮动作。没有图像输入的文本 LLM 只能处理文字和结构化信息；要自动看 MRI／叠加图找疑似错误，需要具备图像输入能力的模型，并保留视图坐标和模态信息。

工具动作限定为 `inspect_roi`、`refine_with_prompts`、`request_spatial_prompt`、`accept`、`undo`、`stop`。这是本项目拟议接口。停止条件包括用户接受、达到轮数预算、没有有效变化，或证据不足需人工补充。超时或非法输出不提交修改。

**8．正负提示如何真正进入网络**

第一版训练一个独立的轻量 3D ROI 修正器。输入建议包括：可用 MRI、四位可用性、上一轮三个区域概率、当前目标类别、ROI、按类别区分的正负提示图。可选读取缓存的 joint／专家特征，不必每次完整重跑六个分支。

正负点可以变成按物理距离计算的高斯图或距离图；使用 spacing，使不同体素尺寸下提示半径具有一致含义。画笔直接提供稀疏标签和有效范围，框给出空间约束，不等于框内全部是前景。

\[
\Delta z_t=R_\phi(x_a,a,p_t,E(P_t^+,P_t^-,B_t),e_{class},e_{text}),
\]
\[
z_{t+1}(v)=z_t(v)+\mathbf1_{\Omega_t}(v)g_t(v)\Delta z_t(v).
\]

其中 `Omega` 是明确的 ROI 加必要过渡带；支持范围外不提交改动，内部可平滑混合以避免接缝。无提示时输出为原预测；这个恒等行为需要实现为明确的旁路或约束并验证，不能指望网络自动学到。历史正负提示都参与下一轮。

这个模块会学习“怎样根据原图、旧预测和提示改边界／类别”。单纯提高某位专家的全局权重无法稳定实现这种纠错，因为该专家在同一区域也可能出错。

另一条工程基线是外接 [nnInteractive 作者后端](https://github.com/MIC-DKFZ/nnInteractive)，它支持 3D 的点、画笔、框和 lasso。其输入／checkpoint 契约必须适配，不能假定任意预训练模型天然接受四模态、缺失 mask 和当前三个语义头。先作为单目标交互工具比较，再决定自训多模态修正器。

**9．文本的三种接法，按需要递进**

| 路线 | 文字影响哪里 | 所需训练 |
|---|---|---|
| A．工具控制，建议先做 | 文字转目标类别、动作、已有 ROI／点击等结构化约束，调用提示修正器 | 修正器训练；控制器先用规则／提示基线，不要求 UNet—LLM 特征对齐 |
| B．文本直接调制修正器 | 文本向量通过 FiLM 或 cross-attention 影响局部 decoder | 图像—指令—修正目标监督，训练文本连接模块及修正器 |
| C．UNet—MLLM 特征连接 | 三维 ROI 特征压缩为带位置的视觉 token；语言隐藏状态返回分割提示 | 视觉连接器、提示 decoder 的对齐训练；必要时再微调语言模型 |

路线 A 的“框内 ET 漏分”可以解析为目标 ET、补充分割、绑定用户 ROI、调用修正器。“这里不对”必须依赖正在看的切片／光标／ROI；如果没有定位信息，控制器需要用户补一个空间提示。

路线 B 可用 `h'=(1+gamma(e_text))*h+delta(e_text)`；文字决定语义和操作，点／框／画笔决定位置，图像特征决定具体边界。相同提示如果模型完全不看文本也能完成，不能据此证明开放文本理解。训练中应加入区域、方向、保留／删除／重新分类等可区分的指令，并测试同位置不同指令。

路线 C 的连接器即使输出维度与 LLM 相同，也没有自动完成 MRI 语义对齐。只压缩 ROI 为少量带 xyz／模态标记的 token，分割 decoder 继续保留高分辨率空间特征；需要成对训练数据。当前阶段先做 A，再比较 B；C 的训练成本和对齐风险更大。

文本也可作为空间专家 gate 的条件输入，但它只增加专家偏好条件。要满足用户点击后修改具体边界的需求，仍需要能学习空间纠错的模块。

**10．标签语义与几何必须在接口中明确**

项目内部互斥类为 BG／ED／NCR／ET；区域头为 WT／TC／ET。类对应区域成员关系为：

| 互斥类别 | WT | TC | ET |
|---|---:|---:|---:|
| BG | 0 | 0 | 0 |
| ED | 1 | 0 | 0 |
| NCR | 1 | 1 | 0 |
| ET | 1 | 1 | 1 |

必须区分“不是 ET”和“背景”。ET 负点仅约束该点 ET=0；若未指定，WT／TC 不能都当作0。若用户明确“ET 改为 NCR”，才得到 (1,1,0) 的完整目标。正 ET 可推出 TC／WT 为正；正 WT 不能推出 ET 为正。

每次动作至少保存 `case_id`、`mask_version`、`target`、`operation`、`ROI`、正负点及坐标系、提示来源、可用模态、变换版本。可用结构化动作示例：

```json
{
  "target": "ET",
  "operation": "exclude_from_target",
  "replacement_class": null,
  "roi_id": "user_roi_3",
  "negative_point_ids": ["click_7"],
  "positive_point_ids": [],
  "mask_version": 2
}
```

这里的 ID 来自会话已有几何对象，便于避免 LLM 无依据编造三维坐标。自动生成新点时必须给出视图、坐标系和可逆变换，校验后再执行。二维框还需定义厚度或三维范围。

坐标链应覆盖显示像素 → 切片轴／索引 → 原始体素 → 世界坐标 → 预处理体素／ROI；记录 spacing、affine、裁剪、重采样及方向。交互时使用翻转／TTA，还必须同步变换提示并逆变换输出。每次保留旧 mask，允许撤回。保证 ET⊆TC⊆WT 时，不能静默违反已有人工约束；冲突应回到控制器处理。

**11．点击后立即修正，与反馈后重新训练，是两个过程**

即时交互：固定分割器和修正器权重，只更新提示、ROI 与预测状态。每次点击运行局部推理即可。该行为改善当前病例，不自动保证模型以后分得更好。

离线反馈学习：积累经过确认的点／画笔／完整 ROI 标注、对应图像、旧预测和指令；先更新修正器。若希望自动分割也改善，再混合原训练数据微调空间 gate、adapter 或主干 decoder，输出新版本，独立验证后使用。人工确认的稀疏点只提供稀疏监督，其余区域仍是未知或伪标签。

监督范围应显式为 `K[c,v]`，只在已知的区域头／体素上计算人工标签损失：

\[
L_{human}=\frac{\sum_{c,v}K_{c,v}\,BCE(z_{c,v},y_{c,v})}
{\max(1,\sum_{c,v}K_{c,v})}.
\]

完整 GT 或经完整复核的 ROI 可额外用区域 Dice／BCE；未复核的扩散结果只能作为伪标签，采用另设的可靠性 mask／权重。完整训练目标可组合原标注监督、人工反馈监督、伪标签损失和保持项，但应按阶段加入并消融，不先设一个未经验证的统一系数。

把所有未点击位置设成背景会造成错误监督；把用户只确认一个点的整幅修正 mask 当成真值也会放大模型错误。LLM 的质量分数可作候选信号，需要在验证集校准，不能压过已确认的人工约束。

如果确实研究测试时梯度更新，应另列实验：每病例复制并恢复初始权重，记录更新参数、步数、时延及是否跨病例保留状态。测试病例经修正进入训练后，就不再属于原来的未见测试集。

**12．训练数据怎样准备，实验怎样证明有效**

第一阶段固定自动分割器，在训练集内部生成预测；尽量使用病例外折预测或独立训练子集预测，减少只见容易训练样本的偏差。按15种可用模态组合采样；训练模拟交互时只把这些可用模态作为视觉输入。

对每个目标区域，从当前预测的 FN 选择正点、从 FP 选择负点，包含内部大错、边界、小 ET、空目标假阳性和完全漏检。模拟一轮修正后，下一点应根据新预测选择。加入无提示样本、不同点击位置／画笔／框，避免只学固定中心点击。GT 仅用于训练时模拟和评估；真实 agent 推理不读取 GT。

先训练点／框修正器，再加入自然语言指令与同位置不同意图样本。真实人工提示和 GT 模拟提示应分别报告，GT 模拟是 oracle 交互协议。

| 对照 | 能回答的问题 |
|---|---|
| 原自动五专家 | 初始分割质量 |
| 人工点／框＋同一个修正器 | 几何提示本身能带来多少收益 |
| 规则控制器＋修正器 | 有限词汇和结构化动作是否已经足够 |
| LLM 控制器＋相同修正器 | LLM 在相同动作／工具预算下有无额外价值 |
| 文本调制＋修正器 | 可训练语义条件是否改善指令遵循 |
| 修正数据再训练后的自动模型 | 经验是否传递到新的未见病例 |

报告 WT／TC／ET 和 ED／NCR 错误、1／3／5 次提示后的 Dice、HD95、点击满足率、ROI外变化、退步率、时延；达到阈值所需提示数属于另一指标。按患者划分所有切片、模态组合和交互轨迹；固定病例与预算做配对比较。自动找点不能被称为真实 FP／FN，也不能把多轮人工结果与零交互模型称为同预算自动精度提升。

**13．建议落地顺序与文件接口**

自动分割改造和交互分割可以分别推进，不必等所有融合实验完成才实现点击修正。

1. 保留现有五专家权重与结果，先实现独立的空间门控对照；主干特征注入另做实验。
2. 实现不依赖 LLM 的交互会话、坐标变换、类别正负提示、撤回和修正器；训练并验证点击后确实能修正。
3. 用有限规则将文字转同一动作接口，再增加可选 MLLM 控制器，公平比较。
4. 积累人工确认反馈，先迭代修正器，再验证反馈是否提高未来自动分割。
5. 有足够指令监督和明确研究问题后，探索直接文本调制或 UNet—MLLM 特征连接。

建议在 `nnunetv2/utilities/brats2021_audit_v2/interactive_v1/` 另建模块。下面均为待实现名称：

| 文件 | 职责 |
|---|---|
| `session.py` | 病例状态、mask 版本、历史、撤回 |
| `geometry.py` | 显示／体素／世界／预处理坐标变换 |
| `prompt_schema.py` | 目标类、稀疏标签有效范围、动作验证 |
| `refiner.py` | 自训 3D 修正器与外接工具的统一接口 |
| `prompt_encoder.py` | 类别提示、正负点、框、画笔 |
| `controller.py` | 规则基线及可选 LLM 控制器 |
| `quality.py` | 分歧／质量候选与校准 |
| `simulate_interactions.py` | 训练集交互轨迹生成 |
| `feedback_dataset.py` | 已确认监督、伪标签、未知范围分别保存 |
| `trainer.py` | 交互修正器训练与反馈学习 |
| `evaluate_interactive.py` | 多轮提示预算、准确率、局部变化及时延 |

最先应验收：点坐标往返正确；ET负点不变成全背景标签；无提示保持原预测；提示外不提交修改；缺失图像不被读取；多轮提示和撤回可重放；同一个点击在不同目标类下含义正确；未复核区域不会自动变成真值。现有自动分割的四位物理 mask 与五位专家 mask 继续分开管理。
