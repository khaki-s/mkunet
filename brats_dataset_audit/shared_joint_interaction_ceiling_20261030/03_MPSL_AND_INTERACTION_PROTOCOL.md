# MPSL 文献核查与高 Dice 下的交互上限（2026-10-30）

本文件说明用户指定论文可借鉴什么，以及“上限”应如何定义。实际 test100 数值由同目录的数据分析报告给出；本文不根据血管论文的增益猜测 BraTS 的可达成绩。未下载权重、未执行外部模型训练或推理。

## 1. 论文身份和核心区别

**Multimodal Prompt Sequence Learning for Interactive Segmentation of Vascular Structures**，Jongsoo Lim、Soochahn Lee，MICCAI 2025，LNCS 15963，337–347。会议页可确认题目、作者、年份及正式论文；作者实验室确认官方代码在2026年4月发布。[会议正式页面](https://papers.miccai.org/miccai-2025/0610-Paper5230.html)；[作者发布说明](https://kookmin-ee-ailab.github.io/posts/2026/04/MICCAI-2025-multimodal-prompt-seq-code/)；[用户指定的官方仓库](https://github.com/kmu-ee-ailab/mpsl-vessel-seg)。

**这篇不是调用 Qwen/GPT 进行自由语言推理的 LLM agent。** 它将 SAM 的图像、点与 mask 表示，CLIP 的文本表示，以及 Prompt Sequence Module（PSM）结合，再由 SAM-HQ 解码器修正分割。文本是有限的任务操作类别：变细、变粗、连接、延伸、移除；TPP 是操作类别预测器，而非开放式聊天模型。可借鉴“操作语义＋空间位置＋历史提示”的配合，不应把该论文称为已经验证了通用 LLM 的脑肿瘤纠错能力。[作者方法介绍](https://kookmin-ee-ailab.github.io/publications/2025-09-01-multimodal-prompt-sequence-learning-for/)

## 2. 训练与测试分别做什么

作者 README 的训练流程为三步：

| 阶段 | 输入与监督 | 更新什么 |
|---|---|---|
| 初始分割模型适配 | 图像、扰动 mask、点、操作类别；GT mask监督 | 图像编码器与HQ decoder |
| TPP | 图像、当前 mask、点；操作类别监督 | 编码器冻结，训练操作预测模块 |
| PSM | 当前图像、上轮mask、当前点、文本及提示历史；GT mask监督 | 编码器冻结，训练序列模块并微调HQ decoder |

训练序列可由已有自动分割结果与GT构建，不必人工为每幅训练图逐轮点击。初始分割可以来自nnUNet；真实使用时用户指出错误位置、给操作意图，TPP也可提供预定义操作类别。README明确的下载项是原SAM ViT-L与mask decoder初始权重及数据；没有据此确认可直接下载“完整最终TPP＋PSM血管模型”，更不能视为BraTS权重。[作者训练与权重说明](https://github.com/kmu-ee-ailab/mpsl-vessel-seg#-training-pipeline)

对你的划分：train320生成训练提示、更新纠错模块；val80选择策略与模型；test100只按冻结协议评价。若测试程序借助GT选点，应称为 **oracle用户模拟**，不是模型无GT自动发现错误。训练过提示模型后，提示所承担的定位功能仍然需要用户或另一个已验证的视觉模块提供。

## 3. 已核对的源码位置与边界

| 源码 | 已核对事实 | 对本项目的意义 |
|---|---|---|
| [train.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/train.py) | 通过train_backbone、train_tpp、train_psm分派训练入口，载入前阶段模型 | 是明确的分阶段优化，不能只下载SAM就等同于最终交互模型 |
| [function_psm.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/function_psm.py) | validation_sam读取GT；交替预测操作类别和解码mask；传递上一轮结果并累积点击；prompt_encoder调用中boxes=None | 这是点＋文本协议，不是现成的框提示实验；三维MRI需要适配 |
| [eval.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/eval.py) | 载入权重后调用上述validation_sam，不会因此变成无需GT选点的部署界面 | 需把评价模拟器与真实人工交互接口分开 |
| [utils.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/utils.py) | get_next_click比较最大FN/FP连通域，决定正负点；return_text映射有限操作类 | 可参考错误类型到提示的契约，不宜原样移植二维坐标和血管语义 |
| [cfg.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/cfg.py) | 默认num_clicks=10、image_size=1024、out_size=256、num_cls=5 | 这些不是已验证的BraTS三维设置 |

进一步的实现差异：当前main的validation_sam调用 `get_next_click(..., random_click=True)`；utils默认False时取质心，开启时在误差连通域内随机选点。不要只读“中心点”文字说明就宣称严格复现。该helper在FP/FN都空时返回原点负点；你的高Dice病例应停止交互，不应制造额外负点。上述结论来自已打开的函数，不代表已运行完整仓库。

## 4. 不能照搬论文的提升百分点

论文在最大错误区域附近裁剪256×256图像，比较10次模拟提示后的mIoU和clDice。表1的平均mIoU为：nnUNet 68.19、点＋文本但无PSM 73.61、含PSM 73.68；后两者只差0.07个百分点。相应平均clDice为84.96和84.94，序列模块并非各指标都提高。[论文§3.2–3.4、表1](https://papers.miccai.org/miccai-2025/paper/5230_paper.pdf)

这些是二维血管错误裁剪区指标，不是你完整三维病例的WT/TC/ET Dice。mIoU与Dice也不能把跨病例平均值直接代入公式相互转换。因此论文支持先测“有限点击能否修正”，不支持先假定训练更大的模型就能得到某个固定增益。PSM结构复杂度是否必要，应通过点、点＋操作语义、再加序列模块的消融回答。

## 5. 用户问题中的“上限”要分三层

以下为本项目分析定义，不是MPSL声称的理论保证。

### 5.1 全部体素都正确：数学最大值

如果所有错误都被纠正、没有引入新错误，则每个非空目标的Dice为1；宏平均最大增益为 `1－当前宏平均`。这是任何完美方法共享的绝对上界，与用了LLM还是点击无关。空GT处理和平均分母必须沿用原评价规则；不能悄悄把原本被排除的空病例加入均值。

### 5.2 仅修正少数差病例：病例预算下的理想增益

若对选定病例集合S，把目标区域完全修正，其他病例保持原样，则固定评价分母N下：

\[
\Delta\bar D=\frac{1}{N}\sum_{i\in S}(1-D_i).
\]

按GT已知的Dice排序取最差k例，是事后oracle病例选择，不是临床自动筛查算法。一个病例从0变1、N=100时贡献1个百分点；从0.9变1贡献0.1个百分点。统计最差1/5/10例的理想收益，能判断大部分提升空间是否集中在少数失败病例。

### 5.3 固定点击／空间修改范围：更接近可行性

先约定点数和允许修改范围，再计算以下对照，最好先在val80确定协议：

| 条件 | 能回答什么 | 不能说明什么 |
|---|---|---|
| 每次只改点所在体素为GT | 单点硬约束本身的收益 | 周围区域学会了修正 |
| 每次完美修复所选错误连通域 | 一次提示能理想定位整块错误时的空间潜力 | 真实模型能识别该连通域边界 |
| 每次将固定ROI内的目标预测替换成GT，ROI外不变 | 该修改范围允许的条件上限 | 一次人工点击就获得整ROI真值 |
| 同样提示运行冻结nnInteractive／训练纠错器 | 真实模型在该预算下的表现 | 大于实测预算、其他数据集的表现 |

提示选取规则固定后得到的是**指定协议的oracle潜力曲线**，不一定是所有可能提示位置中的全局最优。不能把“完美修复最差5个病例”与“5次点击”混为一谈。0/1/3/5/10轮评价应同时报告实际点击数、整病例Dice、FP/FN体积、HD95、退步病例数和时间，而不只报告被修正ROI的Dice。

ET二值修复还要与嵌套区域区分：若强制WT/TC完全不变，则WT/TC外的漏ET不可能全部补齐而仍满足ET⊆TC⊆WT。可另报“独立ET二值oracle”与“允许提升父区域的层级一致修正”，不要将独立区域上限假装成一张合法四类分割必然同时可达的成绩。

## 6. 对现有交互模块的具体建议

当前本地 `TorchPromptCorrector` 是21通道MRI／可用性／上轮概率／目标／正负点／框输入，Qwen只把语言转换为受约束动作；没有CLIP文本embedding，也没有学到MPSL的PSM。保留已完成LegacyV2作为固定初始预测，再依次做：

1. 用本次test100回顾性统计确认绝对缺口和差病例贡献，不据此反复挑超参数；后续策略选择回到val80。
2. 首先验证ET点纠错：同一初始概率，点预算0/1/3/5/10，记录GT模拟与人工交互来源。没有错误就停止；每步重新计算当前误差，避免只给最初的错误点。
3. 对严重漏分、小ET、完全漏掉ET和明显FP分别报告；显著错误少不意味着全部可由少数点修复。
4. 只有实测点纠错有收益，再比较同点预算下“点＋明确ET操作语义”；保持同一后端，区分语义作用与换模型作用。
5. 最后才研究CLIP/领域文本编码和提示历史模块。血管连接、变细等操作不能机械地当作肿瘤GT规则；可先用区域类别＋添加／排除这类已定义语义。

本次没有为估算上限另训大模型。完美纠错上限是数据可计算的理想条件；有限提示后真实模型能达到多少，仍需独立训练与固定协议的实验。
