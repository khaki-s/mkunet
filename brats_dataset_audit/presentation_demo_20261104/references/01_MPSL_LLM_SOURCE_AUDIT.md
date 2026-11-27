# MPSL、LLM 与交互分割：论文和源码核查（2026-11-04）

核查来源是正式论文、作者库与当前源码；本次没有训练外部模型或下载权重。MPSL 源码版本为 `463bff759a8065093317a584d6384d518bef7f39`。精读文件保存于 `source_snapshot/`，原项目 GPL-3.0 LICENSE 一并保留。此文件纠正之前文档中照搬 README 的概括，后续汇报优先采用本次核查。

## 1. 直接回答训练和测试是否使用 GT

| 场景 | 模型实际接收 | GT 的用途 | 输出 |
|---|---|---|---|
| MPSL 第1阶段训练 | 二维图像、人工构造的错误 mask、模拟点、五类操作文本 | 构造错误 mask／模拟点；监督修正后的 mask | 修正 logits |
| 第2阶段 TPP 训练 | 图像、错误 mask、模拟点 | 编辑类别标签监督；当前代码另有 GT mask 辅助监督 | 五类操作 logits＋辅助 mask |
| 第3阶段 PSM 训练 | 图像、当前 mask、累积点、当前操作文本 | 比较预测与 GT 来产生下一点；监督每轮 mask | 下一轮 mask |
| 作者 `eval.py` | 图像、初始 mask、由 GT 模拟出的点、TPP 文本 | 模拟用户选点＋计算指标；不反向传播 | 多轮 mask 与 mIoU／Dice／clDice |
| 真正无 GT 部署 | 图像、初始 mask、人工点／操作文本，或额外视觉 Agent 提供的提示 | 不需要 GT；也不能计算真实 Dice | 修正 mask，供人检查 |

**“测试脚本用 GT 模拟点击”不等于“分割网络直接把 GT 当输入”。** 但是 GT 提供了错误位置这一额外信息，必须把它称为模拟用户交互评价，不能与零提示自动分割混成同一条性能结论。模拟点击中不应把完整 GT、FP/FN 真值图或 GT 边界直接传给纠错网络。

[MPSL 正式论文](https://papers.miccai.org/miccai-2025/paper/5230_paper.pdf)；[作者库](https://github.com/kmu-ee-ailab/mpsl-vessel-seg)。

## 2. MPSL 的输入输出与实际实现

论文中的一轮是 `d_k={I,M_k,p_k,t_k}`：图像、当前预测、点、操作文本；输出下一轮预测。初始预测可以来自另训的 nnUNet。编码器来自 SAM，文本采用 CLIP 风格编码，解码器采用 SAM-HQ，PSM 汇总提示序列。论文比较过 LSTM／self-attention 等配置；当前库的 `TwoWayTransformer_PSM` 为提示 self-attention 版本，不能概括为已经实现所有论文变体。

默认二维配置：

| 数据 | 进入网络时的代表形状 | 语义 |
|---|---|---|
| 图像 I | float `[B,3,1024,1024]` | 由二维 RGB 裁块 resize；不是四通道三维 MRI |
| GT | `[B,1,256,256]` | 二值血管标签 |
| 当前 mask | `[B,1,256,256]` | mask prompt 输入，随轮次更新 |
| 点坐标 | `[B,N,2]` | 坐标缩放到 image_size；点序列累积 |
| 点标签 | `[B,N]` | 1 正点，0 负点 |
| 文本 | 五种有限操作字符串 | 非自由聊天；CLIP pooler 512维经 Linear→256维 |
| 输出 | `[B,1,256,256]` logits | sigmoid 后二值血管概率 |
| TPP 类别输出 | `[B,5]` | 操作类型分类；ARCADE 为4类 |

默认 `B=1,image_size=1024,out_size=256,num_clicks=10`；ARCADE 作者要求 out_size=512、num_cls=4。源码虽然有切片式 `--thd` 分支，但不是经过本项目验证的原生 3D 四模态修正器。

**该论文实际是点＋文本。** 三阶段和评估的 `prompt_encoder(...,boxes=None,...)` 都不使用框；SAM 能接受框，不代表 MPSL 论文已经实验了框。当前 PSM 保留累积点和上一轮 mask；训练／验证循环里的 `text_list.append` 被注释，不能声称当前库完整保存所有历史文本 token。

依据：[cfg.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/cfg.py)、[function_psm.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/function_psm.py)、[transformer.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/models/sam/modeling/transformer.py)。

## 3. 三个训练阶段：论文意图与当前代码

### 阶段1：先学习五类编辑，而非每个训练 step 在线运行 nnUNet

`dataset/chase.py` 等读取 Image、Mask、Thick、Thin、Branching、disconn_thick、disconn_thin、res_pred 等预处理目录，随机选择编辑类别与局部范围。通过 GT 与改造 mask 构成训练对：

- 当前分得过厚 → 负点＋“Make thinner”；
- 当前分得过薄 → 正点＋“Make thicker”；
- 删掉分支 → 正点＋“Extend”；
- 加入假阳性 → 负点＋“Remove”；
- 在分叉处制造断开 → 正点＋“Make a connection”。

由构造过程已知操作类别，因此不需要人逐张输入训练文本。GT 用于制造错误、选点及监督，错误 mask 可来自合成；论文最终评估初始 mask 来自 nnUNet，但训练合成样本不能等同于全部是真实 nnUNet 错误。

论文§2.2和 README 写“微调 image encoder＋HQ decoder”；**当前 `function.py` 实际把全部 image_encoder 参数设置为 False，只明确解冻 HQ decoder**。损失是 `BCEWithLogitsLoss(pos_weight=2)`。文本投影可能通过 decoder 文本路径获得梯度；CLIP主体被冻结。

### 阶段2：训练 TPP 操作预测器

输入 I、错误 mask、点，输出编辑类别。当前 `function_tpp.py` 实际损失：

`L_TPP = CrossEntropy(pred_cls, class_label) + BCEWithLogits(pred_mask, GT; pos_weight=2)`。

因此论文的“类别监督”概述没有包括源码附加的 mask 辅助监督。默认冻结 image encoder，训练 text_predictor。TPP 的 mask 是辅助输出；其主要作用是建议操作类型，**不会独自给出正确点击位置**。

### 阶段3：训练多轮修正

从当前 mask 与 GT 的差异获得 FP/FN，选下一点击；TPP 产生操作类别；HQ＋PSM 解码后用 GT 监督。图像编码在 `no_grad` 内，TPP 也在 `no_grad` 内，训练 HQ／PSM。循环 `num_clicks*2` 交替“预测操作”和“解码 mask”；不能把20次内部循环误写成20次人工点击。每轮 mask 更新后再重新选点。

源码：[dataset/chase.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/dataset/chase.py)、[function.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/function.py)、[function_tpp.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/function_tpp.py)、[train.py](https://github.com/kmu-ee-ailab/mpsl-vessel-seg/blob/main/train.py)。

## 4. 测试怎样模拟人工；没有 GT 怎样做

论文按“最大错误连通域中心”自动产生点；当前 `validation_sam` 实际调用 `get_next_click(...,random_click=True)`，在最大的 FP 或 FN 连通域内随机选点。训练默认 False 走质心；源码注释与实际调用不完全一致。每次纠正后重新计算误差，然后继续。全部错误消失时 helper 仍返回原点负点，这不适合高 Dice 病例；本项目应停止交互。

无 GT 的真实部署中：人观察 MRI＋预测覆盖图，给出正点／负点／位置；文本可由人选编辑意图，或由 TPP 建议。**没有人或视觉定位模块提供位置时，普通文本 LLM 不会自动知道错误在哪里。** 无 GT 可以生成修正结果与检查提示是否满足，但无法报告真实 Dice。

MPSL 评估前围绕最大错误区裁剪256×256、交互10轮，指标为二维错误区域 mIoU／clDice；不等于 BraTS 全病例三维 Dice。论文表1无PSM平均mIoU73.61、含PSM73.68，序列模块增益有限，支持先验证“点＋操作”的简单版本。

## 5. 源码复现中需要显式处理的问题

| 核查点 | 当前源码 | 对复现的影响 |
|---|---|---|
| CLIP 权重 | `CLIPTextModel(CLIPTextConfig())` 随机建模并冻结；只有 tokenizer 调 from_pretrained | 默认配置目录只有词表／配置，不等于预训练文本权重；完整checkpoint如含CLIP权重可覆盖，但从SAM起训不能假设已有 |
| 训练轮数 | `train.py:range(settings.EPOCH)`；settings.EPOCH=5000 | `--epoch100` 当前不控制主循环 |
| 学习率调度 | 建立StepLR，但train.py未调用scheduler.step | 不能宣称源码按论文每10步减半 |
| 阶段1冻结 | image_encoder requires_grad=False | 与论文／README阶段1描述不同 |
| 阶段2损失 | CE＋mask BCE | 比论文概述多辅助项 |
| 历史文本 | text_list append被注释 | 当前库没有显式完整文本历史列表 |
| 最终权重 | README明确SAM ViT-L及maskdecoder初始权重 | 未核实公开最终TPP＋PSM checkpoint，不能只下载SAM就称MPSL推理完成 |
| 环境 | 官方environment.yml含CPU mutex、未固定torch等大量旧包 | 建议独立环境，先preflight，不能污染现有训练环境 |

已提供 `mpsl_source_helper.py`，默认只审查；用户显式参数可修复 CLI epoch、将CLIP改为实际加载预训练权重、从官方SAM提取decoder初始权重。修改保留备份和记录，属于**明示适配**，不是未经改变的论文复现。没有为本项目直接移植整套血管数据合成器。

## 6. nnInteractive＋Qwen：本项目中实际承担什么

当前简单路线可表示为：

`LegacyV2 MRI自动分割 → 当前WT/TC/ET → 用户点/框与文字 → Qwen解析结构化动作 → nnInteractive二值修正 → 嵌套区域合并 → 新分割`。

Qwen 输入文字、目标类别、已有ROI／提示对象的标识，输出受约束 JSON 动作。普通文本 Qwen 没有读取 MRI，不可声称自主识别漏分。nnInteractive 输入单幅三维标量图像、初始目标mask与空间提示，输出一个三维二值目标；适配层将其映射回WT/TC/ET。不是把四模态MRI直接输入原生nnInteractive，也不是LLM直接生成3D mask。

使用已下载的预训练Qwen和nnInteractive时，第一步可以冻结二者直接推理；无需再训练LegacyV2。若训练自有21通道纠错器，则GT用作train320监督、val80选方案；test100仅评价。GT模拟器只负责生成有限点／框，并明确标记oracle用户模拟。真实无GT使用人工提示。同一语义动作、同一位置经过规则解析或Qwen后应调用相同后端：由此可单独验证语言解析是否有效，不能把全部交互提升归功于LLM。

ET负点只表示该点不属于ET；不能直接改成全背景。ET正点必要时应提升TC、WT，以保持ET⊆TC⊆WT。框要明确“目标框”还是“允许编辑ROI”，两者不能混用。

## 7. 有哪些论文和开源库支持不同路线

| 方法／发表 | 真实机制 | 训练是否用GT | 部署输入／输出 | 对本项目可借鉴什么 |
|---|---|---|---|---|
| **SegAgent，CVPR2025** | 视觉MLLM看图和当前mask，输出正负点击坐标，调用SimpleClick迭代 | 标注轨迹来自有监督数据，用于训练动作策略 | 图像＋语言目标＋当前mask→点击→工具mask；不需GT给下一点击 | 最接近“LLM操作分割工具”的顶会依据；不是简单文本解析 |
| **RaMA，MICCAI2026** | MLLM语义审核＋空间约束→多个SAM共识伪标签→可靠性加权适配 | 源域监督；目标适配使用伪标签，评价GT独立 | 目标图像／当前预测→约束与评分→伪标签／适配模型 | 可参考审查与反馈训练，不等同于即时人工纠错 |
| **SegLLM，ICLR2025** | mask-aware MLLM保留多轮文字与分割历史 | 图像—多轮指代表达—mask配对监督 | 图像＋对话＋先前mask→新mask | 可参考多轮语义记忆，不是必须点选的工具控制 |
| **F-LMM，CVPR2025** | 冻结LMM，从词—像素注意力训练小CNN，再用SAM refine | mask监督训练连接／修正部分 | 图像＋文本→mask | 可参考真正文本—视觉对齐，与JSON控制不同 |
| **MPSL，MICCAI2025** | SAM／CLIP式文本／提示序列→HQdecoder | GT合成提示并监督修正 | 图像＋当前mask＋点＋有限编辑语义→mask | 先实现简单点＋操作，再判断序列模块价值 |
| **nnInteractive Agent，2026-10-22 arXiv** | 通用视觉agent通过MCP调用nnInteractive、看切片／3D图、再提示 | 公开方案不额外训练agent；benchmark用GT评分及oracle对照 | 图像＋文字请求／已有分割→空间提示→3Dmask | 当前最直接的官方现成工具集；**不是已核实顶会论文** |
| **nnInteractive，2025 arXiv** | 三维交互分割后端，支持点、涂鸦、框、lasso | 作者多数据集监督训练；本项目可用现成权重 | 三维标量影像＋空间提示→二值3Dmask | 交互后端；官方CVPR2025挑战结果不能写成CVPR主会论文 |

逐项依据：

1. SegAgent：[CVPR论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_SegAgent_Exploring_Pixel_Understanding_Capabilities_in_MLLMs_by_Imitating_Human_CVPR_2025_paper.pdf)；[作者库、推理与权重](https://github.com/aim-uofa/SegAgent)。仓库提供推理、轨迹和权重；训练说明建议转LLaMA-Factory，不宜称其提供一条完整自包含训练命令。
2. RaMA：[MICCAI会议页](https://papers.miccai.org/miccai-2026/0975-Paper4948.html)；[作者库](https://github.com/TianyuZhang-hdu/RaMA)。作者README显示“LLM＋多SAM直接修正”并非在所有目标域优于源模型；不能预设工具组合总能提升。
3. SegLLM：[ICLR2025论文页](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8e125fb53198f2143716d969584d0a28-Abstract-Conference.html)；[作者库](https://github.com/berkeley-hipie/segllm)；[发布权重](https://huggingface.co/Marlo-Z/SegLLM/tree/main)。
4. F-LMM：[CVPR2025论文页](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_F-LMM_Grounding_Frozen_Large_Multimodal_Models_CVPR_2025_paper.html)；[作者库](https://github.com/wusize/F-LMM)。该库有训练、评价、checkpoint，交互demo的TODO尚未完成。
5. nnInteractive Agent：[arXiv2610.31080](https://arxiv.org/abs/2610.31080)；[作者库](https://github.com/MIC-DKFZ/nninteractive-agent)。已支持导入已有标签后修改；代理必须能看图且能调用工具；目前本项目文本Qwen不能等同于这种视觉代理。
6. nnInteractive：[原论文](https://arxiv.org/abs/2503.08373)；[官方后端](https://github.com/MIC-DKFZ/nnInteractive)。

上述论文支持各自机制，没有一篇直接证明“本项目Qwen文本解析＋nnInteractive＋BraTS三嵌套区域”必然有效。第一版应报告冻结后端的实测结果，之后再决定是否值得训练文本视觉对齐模块。

