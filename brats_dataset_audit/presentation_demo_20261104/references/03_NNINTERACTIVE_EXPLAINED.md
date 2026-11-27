# nnInteractive 到底是什么：架构、预训练、提示与本项目接口

核查日期：2026-11-04。证据同时来自论文、官方推理源码，以及用户已下载的 `/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0`。本次只在CPU读取checkpoint结构，未启动模型推理或训练。

## 1. 可以怎样向老师介绍

**nnInteractive 是一个已经训练好的、通用三维交互分割模型及软件框架。** 它能够在图像上接收正负点、二维切片框、涂鸦、lasso，并预测完整三维目标。可将其称为“预训练三维交互分割基础模型／通用后端”；“基础模型”描述预训练规模和适用范围，不意味着它是LLM或Transformer。

它采用 **nnU-Net 的 Residual Encoder UNet（ResEnc-L）**，通过输入端增加空间提示和历史分割通道，使网络从第一层卷积开始利用提示。论文强调系统设计、提示种类、多轮模拟训练和AutoZoom；不是在普通nnUNet后面接一句文本就能获得交互能力。[论文§2.1–2.3](https://arxiv.org/html/2503.08373v1#S2)

作者在120多个三维数据集上预训练，包含CT、MRI等多种影像。你下载的checkpoint已经具有交互能力，因此第一版demo可冻结它直接推理，不必先在train320重新训练。跨任务预训练不保证每次修正都会提升你的高Dice ET结果，需要实际评价。[官方说明](https://github.com/MIC-DKFZ/nnInteractive)

## 2. 与你普通nnUNet的主要区别

| 项目 | 当前BraTS LegacyV2自动模型 | 下载的nnInteractive v1.0 |
|---|---|---|
| 任务 | 四模态及缺失模态的WT/TC/ET自动预测 | 根据空间提示选择并修正一个二值三维目标 |
| 网络 | 本项目主干＋四单模态专家＋独立小Generalist | nnU-Net ResEnc-L，ResidualEncoderUNet |
| 图像输入 | 四通道MRI，缺失置零并配mask | 官方接口一幅标量三维图像 `[1,D,H,W]` |
| 附加提示 | 自动模型没有点击接口 | 历史mask＋正负点／框／涂鸦通道 |
| 输出 | 三个嵌套区域logits | 背景／当前目标两个logits，返回二值mask |
| 训练 | **train320 更新参数；val80 只验证和选 checkpoint** | 作者多数据集预训练＋模拟多轮交互；本项目当前冻结其权重 |
| 推理是否需GT | 不需 | 不需；但要有空间提示或初始目标 |
| 原生文字 | 无 | **无text encoder，无文本prompt API** |

## 3. 已从你的本地权重确认的具体架构

本地plans：

`dynamic_network_architectures.architectures.unet.ResidualEncoderUNet`

- 六层编码尺度，特征数 `[32,64,128,256,320,320]`。
- 编码器残差块数量 `[1,3,4,6,6,6]`，decoder每级1个卷积块配置。
- 基本patch `192×192×192`，大目标通过AutoZoom和后续细化处理。
- checkpoint 第一层权重 `encoder.stem.convs.0.conv.weight=[32,8,3,3,3]`，确认8个输入通道。
- checkpoint 分割头为2输出，例如 `decoder.seg_layers.0.weight=[2,320,1,1,1]`。

8通道构成：

```text
1 幅图像
+ 1 历史／初始分割
+ 2 正负点编码
+ 2 正负涂鸦编码
+ 2 正负框／lasso编码（框和lasso共用）
= 8 个网络输入通道
```

这是当前本地v1.0及官方legacy映射，不应推断所有未来checkpoint均为8通道。原论文采用输入端early prompting；推理源码按模型能力表组织输入。它不是SAM的ViT＋独立prompt encoder结构。

本地可核查：[plans.json](/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0/plans.json)；官方映射：[inference_session.py](https://github.com/MIC-DKFZ/nnInteractive/blob/master/nnInteractive/inference/inference_session.py)，`_legacy_default_capability`。本地dataset.json的`numTraining=1`只是推理打包元数据，不能拿它解释为作者只训练过1个病例。

## 4. 多轮交互为何有效，训练时GT在哪里

作者训练时先从目标GT模拟初始空间提示，网络预测后根据FP/FN模拟下一次提示；新提示、已有提示、当前预测一起进入下一轮。GT既用于监督，也用于模拟用户；它不是部署时必需的网络输入。正负提示被编码成空间图，旧提示可以衰减，网络据此区分当前纠错重点。软件同时处理坐标、图像裁剪、历史状态与AutoZoom。

使用已训练checkpoint时不再更新模型参数。你对当前病例点击后，运行的是条件推理；这与“把当前测试病例拿去再训练”不同。若你用测试GT自动挑点，属于oracle用户模拟评价；实际人工demo不读取GT。

## 5. LegacyV2的初始mask怎样进入nnInteractive

现有适配器 `interactive/backends.py` 中：

```python
engine.set_image(crop)                         # 一幅可用MRI的三维ROI
engine.set_target_buffer(output)               # 当前目标的二值输出缓冲区
engine.add_initial_seg_interaction(
    initial, run_prediction=False)            # LegacyV2当前ET/TC/WT二值mask
engine.add_point_interaction(
    coordinates, include_interaction=True)    # 或add_bbox_interaction
```

`initial` 来自选择区域的 `old_logits>0`，不是GT。`add_initial_seg_interaction` 将它放入历史分割通道并初始化输出；之后点／框触发预测。本项目适配器一次修正一个目标，在允许ROI内将结果合回三嵌套区域，并维护ET⊆TC⊆WT约束。

当前后端每轮根据外部会话状态重建初始mask与确认过的点，避免撤回后残留未来提示。nnInteractive v1.0默认支持二维切片框，框的一条轴厚度为1；三维“允许修改ROI”与真正发送的“二维框prompt”是两个不同对象。

因此真正的连接方式是 **LegacyV2 mask→nnInteractive的历史分割输入**；不是复制LegacyV2主干权重给nnInteractive，也不是让两个UNet之间做QKV通信。

## 6. Qwen如何让它“支持文字”

第一版采用工具控制：

```text
用户文字：框内ET分多了，去掉这个负点附近的ET
                         ↓
Qwen：将意图转成target=ET、operation=exclude、
      negative_point_ids、roi_id等结构化字段
                         ↓
适配器：取已有点/框坐标，选择ET二值目标，调用nnInteractive
                         ↓
修正mask → 合回WT/TC/ET → 显示修改，接受或撤回
```

**nnInteractive接收到的是图像、mask和空间编码，不接收这句话或Qwen隐藏向量。** 文本通过控制“修哪一类、加还是减、用哪个已标记位置”影响结果；它可实现语言控制demo，但不等于已经训练了文字—MRI特征对齐。

纯文本Qwen不能看MRI。若希望它自己发现错误并选择点击位置，需要视觉MLLM读取MRI切片／覆盖图，以及经过验证的坐标与工具接口。新官方 [nnInteractive Agent（2026 arXiv）](https://arxiv.org/abs/2610.31080) 与 [作者库](https://github.com/MIC-DKFZ/nninteractive-agent) 正是这种视觉工具代理路线；它不是当前文本JSON解析器的同义词。

若想让“补ET”“保留水肿”等文本embedding直接调制decoder，可参考MPSL的CLIP投影或F-LMM式连接模块，但需要重新设计输入接口、配对数据和训练；现成nnInteractive权重不会自动理解新增文本embedding。这属于下一阶段研究，不影响第一版工具控制demo。

## 7. 建议增加到汇报PPT的四页

1. **nnInteractive是什么**：预训练3D交互后端；ResidualEncoderUNet；多数据集预训练；不是LLM；无原生文字。
2. **八通道如何输入**：MRI＋历史mask＋三组正负空间提示；early prompting；输出二值mask；本地checkpoint shape作为证据。
3. **LegacyV2如何接入**：选择T1ce与ET；Legacy mask进入prev_seg；点／二维框；局部修改和嵌套合并。
4. **Qwen的职责与GT位置**：文字→结构化动作；GT仅训练监督／模拟点击／评分；真实交互无需GT、需要人工空间提示；视觉Agent是另一层能力。

