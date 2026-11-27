# LegacyV2 上的语言与空间提示：论文依据、训练输入和测试输入

核查日期：2026-10-26。以 `BraTSAgentGeneralistLegacyV2Loss300` 作为自动分割起点；本文件区分已经存在的代码、可直接调用的外部后端以及需要另行训练的研究路线。文献依据来自会议官网、论文和作者仓库；未在本机复现这些外部模型的论文指标。

## 1. 先回答三个关键问题

**不是所有 LLM 分割都是“先自动分割，再修改 mask”。** LISA、OMG-LLaVA、Sa2VA 等可以把图像和文字一起输入，通过对齐后的语言隐藏状态生成分割；不需要先由你的 UNet 生成一张 mask。它们内部仍有视觉编码器、语言模型和分割解码器，但“有多个组件”不等于“先自动预测、后人工纠错”。

**测试是否需要点/框，取决于任务和所训练的接口，不是 nnInteractive 强加的普遍规定。** 点击式交互模型需要空间提示；文字指代分割可以只需要文字；自动分割可以由固定类别查询或自动提示生成器驱动。训练过带提示模型，并不意味着测试时去掉提示仍能完成同样任务。需要显式训练并验证无人工提示的分支。

**也不是每个样本必须同时有文字、点和框。** 当前文字控制路线里，Qwen 负责将“ET 分多了”解释成 ET 排除操作；点或框提供位置，二者可以互补。Qwen 冻结时无需先给320例都补写自然语言标注。只有要微调语言模型、训练文字调制器或视觉—语言对齐模块时，才需要相应图像—文字—目标/动作配对监督。

| 容易混淆的“阶段” | 实际含义 | 例子 |
|---|---|---|
| 系统由两个/多个组件组成 | 模块分工，未规定训练次数或是否人工纠错 | MLLM + SAM 解码器 |
| 优化分阶段 | 先对齐，再指令微调/自训练 | PAM；RaMA |
| 自动分割后交互修正 | 初始预测已有，再给新提示修改当前病例 | 当前 LegacyV2 + nnInteractive |
| 端到端文字条件分割 | 图像和查询一起决定 mask | LISA；OMG-LLaVA；Sa2VA |

下面的“端到端”描述训练/计算链路可对齐，不等于所有组件都更新参数，也不保证只有一次前向或一次优化阶段。

## 2. 八篇 LLM 相关论文：训练与测试分别输入什么

### 2.1 F-LMM — CVPR 2025

**F-LMM: Grounding Frozen Large Multimodal Models**。冻结已有视觉语言模型，从词—图像注意力得到定位先验，经可训练 U-Net mask head 和 SAM refiner 生成 mask。不是无需训练的完整分割模型。

- 训练：图像、文字/短语、对应 mask；冻结 LMM，训练分割侧组件。
- 测试：图像与文字查询/对话；不必人工点框，不需要你的 UNet 初始 mask。
- 对本项目：支持“固定强主干，只训练小适配模块”的取舍；不能把纯文本 Qwen 的注意力直接当 MRI 空间定位。
- [CVPR 正式论文](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_F-LMM_Grounding_Frozen_Large_Multimodal_Models_CVPR_2025_paper.html)；[作者代码与训练/测试说明](https://github.com/wusize/F-LMM)；[mask decoder](https://github.com/wusize/F-LMM/blob/main/flmm/models/mask_head/mask_decoder.py)；[mask refiner](https://github.com/wusize/F-LMM/blob/main/flmm/models/mask_head/mask_refiner.py)；[实际训练配置和损失](https://github.com/wusize/F-LMM/blob/main/configs/deepseek_vl/frozen_deepseek_vl_1_3b_chat_unet_sam_l_refcoco_png.py)。

### 2.2 PAM — NeurIPS 2025

**Perceive Anything: Recognize, Explain, Caption, and Segment Anything in Images and Videos**。SAM2 的区域信息经 Semantic Perceiver 和 projector 进入语言模型，输出区域描述等语义。它更适合作为“选中区域后解释”的参考，不能视为已经验证的脑肿瘤纠错器。

- 训练：图像/视频、框或 mask 区域标注、区域语义文本；冻结 SAM2；先训练 perceiver/projector，后加入语言侧 SFT。
- 测试：图像/视频、点/框/mask 等区域提示及任务指令。
- 对本项目：后续可做“选中疑似 ET 区域→解释/核查”；仍需要医学对齐数据。
- [NeurIPS 正式论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8a7495d84596b831dbdd938453bd3697-Abstract-Conference.html)；[方法与训练阶段](https://arxiv.org/html/2506.05302v1#S3)；[作者仓库](https://github.com/Perceive-Anything/PAM)；[图像推理 notebook](https://github.com/Perceive-Anything/PAM/blob/main/notebooks/image_infer_example.ipynb)；[训练脚本目录](https://github.com/Perceive-Anything/PAM/tree/main/scripts/train)；[公开权重](https://huggingface.co/Perceive-Anything/PAM-3B)。

### 2.3 VideoGLaMM — CVPR 2025

**VideoGLaMM: A Large Multimodal Model for Pixel-Level Visual Grounding in Videos**。通过视觉→语言和语言→视觉适配器，将视频问答与像素 grounding 对齐。

- 训练：视频/图像、问答或指代文本、mask；分初始训练和视频 GCG 微调；官方示例冻结 SAM mask decoder、训练适配组件。
- 测试：视频/图像和自然语言查询，不要求用户提供每一帧的正负点。
- 对本项目：可参考对齐数据组织；视频时序不能直接当 MRI 的空间轴，不能将自然视频权重默认等价于四模态3D分割。
- [CVPR 正式论文](https://openaccess.thecvf.com/content/CVPR2025/html/Munasinghe_VideoGLaMM__A_Large_Multimodal_Model_for_Pixel-Level_Visual_Grounding_CVPR_2025_paper.html)；[作者仓库](https://github.com/mbzuai-oryx/VideoGLaMM)；[训练参数](https://github.com/mbzuai-oryx/VideoGLaMM/blob/main/Training.md)；[推理和权重入口](https://github.com/mbzuai-oryx/VideoGLaMM/blob/main/RUN_VideoGLaMM.md)。

### 2.4 RaMA — MICCAI 2026

**Source-Free Domain Adaptation for Medical Image Segmentation via LLM-Agent Collaboration**。MLLM 检查源模型伪标签，产生空间约束和可靠性分数，多 SAM 修正伪标签，再训练目标模型。重点是域适配，而非只对测试病例做一次后处理。

- 训练/适配：源模型、目标域训练图像、自动生成的约束/伪标签；作者命令明确用 `--split train`。
- 最终测试：评估适配后的分割网络；不能据此说每个病例都必须人工点击。
- 对本项目：以后可研究“纠正训练集→提高未来无提示分割”；LLM 分数是伪标签质量线索，不是真值。
- [MICCAI 正式页面](https://papers.miccai.org/miccai-2026/0975-Paper4948.html)；[正式论文 PDF](https://papers.miccai.org/miccai-2026/paper/4948_paper.pdf)；[作者仓库与流程](https://github.com/TianyuZhang-hdu/RaMA)；[目标网络微调源码](https://github.com/TianyuZhang-hdu/RaMA/blob/main/src/finetune_target.py)。

作者 README 的直接修正与完整适配结果不同，不能将完整 RaMA 的提升归因于“加 LLM 后 mask 立刻更好”。移植时也不能照搬心脏类别、二维 PNG 和外部 API 默认配置。

你的train320已有人工GT，不符合RaMA“目标域无标签适配”的全部假设；在已有标签位置应继续使用真实GT，不用LLM伪标签取代它。可借鉴离线质量检查、难例筛选与反馈训练的流程，但应单独验证这些模块比直接用GT训练增加了什么。

### 2.5 Sa2VA — 2025 预印本，作者仓库标注 TPAMI 2026

**Sa2VA: Marrying SAM2 with MLLM for Dense Grounded Understanding of Images and Videos**。MLLM 输出 `[SEG]`，其隐藏状态映射到 SAM2 提示空间。它不是必须先运行自动 UNet 再纠错的框架。

- 训练：图像/视频与文字、mask；作者微调示例明确要求 `image/mask/text` 对齐，支持 LLM LoRA 和分割解码器训练配置。
- 测试：图像/视频和指代文字；视觉提示为任务选项，不是每次必须人工点框。
- 对本项目：适合研究文字隐藏状态→3D mask decoder，但需要新对齐数据、接口和训练。
- [论文](https://arxiv.org/abs/2501.04001)；[作者项目与发布状态](https://github.com/bytedance/Sa2VA/tree/main/projects/sa2va)；[IEEE 出版链接](https://ieeexplore.ieee.org/document/11640960)；[微调数据格式](https://github.com/bytedance/Sa2VA/blob/main/projects/sa2va/docs/finetune.md)；[微调配置](https://github.com/bytedance/Sa2VA/blob/main/projects/sa2va/configs/sa2va_finetune.py)；[权重](https://huggingface.co/ByteDance/Sa2VA-4B)。

状态限定：本次 IEEE 页面触发浏览器验证，TPAMI 2026 信息来自作者当前仓库及其出版链接，未独立读取 IEEE 元数据。不能写作 ICCV 2025 主会论文；相关 SaSaSa2VA 是 ICCV 2025 挑战赛工作。

### 2.6 LISA — CVPR 2024，基础路线

**LISA: Reasoning Segmentation via Large Language Model**。用特殊分割 token 的隐藏表示驱动 mask 解码，图像与推理文字直接产生 mask。

- 训练：图像、查询/回答、mask；包含语言与分割监督，利用 LoRA 等适配。
- 测试：图像和问题/指令；不必输入人工点框，不需要预先得到一张 UNet mask。
- 对本项目：是理解“LLM 怎么产生像素结果”的清晰起点，但自然图像训练不等于理解 MRI 的 ET 边界。
- [CVPR 正式论文](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html)；[作者仓库](https://github.com/JIA-Lab-research/LISA)；[训练入口](https://github.com/JIA-Lab-research/LISA/blob/main/train_ds.py)；[推理入口](https://github.com/JIA-Lab-research/LISA/blob/main/chat.py)；[权重](https://huggingface.co/xinlai/LISA-7B-v1)。

不要将2023年预印本日期误写为 ICCV 2023。

### 2.7 OMG-LLaVA — NeurIPS 2024，统一模型路线

**OMG-LLaVA: Bridging Image-level, Object-level, Pixel-level Reasoning and Understanding**。使用统一分割视觉编码器，将感知先验和提示变为视觉 token，联合语言与像素理解；支持文字和视觉提示。

- 训练：图像、多粒度指令、区域/像素标签，做多任务对齐。
- 测试：图像和文字；需要指向区域时可提供视觉提示；不要求先有独立 UNet 的初始分割。
- 对本项目：是“用分割网络的特征进入 LLM”的参考，而不是随意 Linear 后就完成对齐。
- [NeurIPS 正式论文](https://papers.nips.cc/paper_files/paper/2024/hash/83eb86be3e2f9fd66c44d9073c51ba4d-Abstract-Conference.html)；[作者代码](https://github.com/lxtGH/OMG-Seg)；[专用训练/推理说明](https://github.com/lxtGH/OMG-Seg/blob/main/omg_llava/OMG_LLaVA_README.md)；[权重](https://huggingface.co/zhangtao-whu/OMG-LLaVA)。

注意：同仓库 OMG-Seg 是 CVPR 2024，OMG-LLaVA 是 NeurIPS 2024，不能混成 CVPR 2025。

### 2.8 SAM4MLLM — ECCV 2024，自动生成空间提示路线

**SAM4MLLM: Enhance Multi-Modal Large Language Model for Referring Expression Segmentation**。训练 MLLM 学习像素位置、产生 SAM 可用的提示。系统仍有语言模型和分割模型，但用户可以只给文字，空间提示由模型生成。

- 训练：图像、指代文字、从标注得到的位置/提示监督。
- 测试：图像与指代文字；MLLM 提供空间提示给 SAM，不必人工点击每个位置。
- 对本项目：若想取消人工点，必须补视觉定位能力/训练数据，纯文本 Qwen 控制器不能直接替代。
- [ECCV 正式论文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10570.pdf)；[作者代码与权重入口](https://github.com/AI-Application-and-Integration-Lab/SAM4MLLM)；[训练入口](https://github.com/AI-Application-and-Integration-Lab/SAM4MLLM/blob/main/sam4mllm_train.py)；[推理 notebook](https://github.com/AI-Application-and-Integration-Lab/SAM4MLLM/blob/main/simple_infer.ipynb)。

这篇虽早于2025年，但对“测试时谁提供空间 prompt”最直接，不应为了年份将其误标。

## 3. 非 LLM、但对本项目交互实现更直接的依据

### 3.1 SAM 2 — ICLR 2025：有公开训练代码

论文和作者源码支持从 GT 模拟初始框/点，后续依据当前预测误差追加点，并把上一轮 mask logits 输入下一轮。这解释了为什么训练不需要人工为320例逐轮点击。[ICLR 正式论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/45c1f6a8cbf2da59ebf2c802b4f742cd-Paper-Conference.pdf)；[官方仓库](https://github.com/facebookresearch/sam2)。

可直接定位的实现依据：

- [`sam2/modeling/sam2_utils.py`](https://github.com/facebookresearch/sam2/blob/main/sam2/modeling/sam2_utils.py)：`sample_box_points` 从 mask 提取框并扰动；`get_next_point` 选择误差区随机点或距离变换中心点。
- [`training/model/sam2.py`](https://github.com/facebookresearch/sam2/blob/main/training/model/sam2.py)：`prepare_prompt_inputs` 选择初始提示；`_iter_correct_pt_sampling` 累积后续点击，将上轮低分辨率 logits 送回 decoder。

二维函数不能不改坐标直接用于三维 MRI；本项目若采用三维 EDT/ROI 是明确适配，不是 SAM2 原代码的原样复现。

### 3.2 nnInteractive — 2025 方法与官方推理后端

原论文 §2.3 使用 GT 初始化提示、后续用 FP/FN 误差区模拟交互；支持点、切片框、涂画、lasso。本文作为3D交互的工程依据，不冒充已核实的 CVPR/ICCV 主会论文。[论文](https://arxiv.org/html/2503.08373v1)；[官方推理代码](https://github.com/MIC-DKFZ/nnInteractive)。

公开 [`nnInteractiveTrainer.py`](https://github.com/MIC-DKFZ/nnInteractive/blob/master/nnInteractive/trainer/nnInteractiveTrainer.py) 是加载架构用的 stub，不能将本地 `train_corrector.py` 称为复用了作者完整训练流程。

**实际兼容性：** 已下载 v1 checkpoint 的默认能力不支持3D框。当前官方 [`inference_session.py`](https://github.com/MIC-DKFZ/nnInteractive/blob/master/nnInteractive/inference/inference_session.py) 中 `_legacy_default_capability()` 给出 `bbox3d=False`；`add_bbox_interaction` 会拒绝三维厚度都大于1的框。因此编辑范围的3D ROI必须与真正的2D切片框提示分开；不能直接把64³ ROI当成v1框提示。点框修改仍是3D分割输出。

### 3.3 DC-TTA — ICCV 2025：交互也可以更新参数，但必须单独评估

根据用户点击，在单病例上做测试时适配；将点击划分子集以缓解冲突，再合并。它不是 LLM 方法，也不是普通冻结推理。[ICCV 正式论文](https://openaccess.thecvf.com/content/ICCV2025/html/Kim_DC-TTA_Divide-and-Conquer_Framework_for_Test-Time_Adaptation_of_Interactive_Segmentation_ICCV_2025_paper.html)；[作者代码](https://github.com/jihun1998/DCTTA)；[运行入口](https://github.com/jihun1998/DCTTA/blob/main/run_colseg_sam.py)。

若以后尝试，只能使用已经获取的用户稀疏提示做适配，不能将完整 test GT 用于梯度更新。每个病例从同一模型状态开始并报告更新步数/时延；与本次固定权重交互分表。

## 4. 回到320训练、80验证、100测试：怎么做才一致

| 路线 | train320 | val80 | test100 | 会自动提高以后无点击分割吗 |
|---|---|---|---|---|
| 已下载 nnInteractive + 冻结 Qwen | 无需新训练 | 选提示策略、ROI、预算 | 人工/模拟提示后冻结推理 | 不会 |
| 训练本项目纠错器 + 冻结 Qwen | 当前 CLI 用 GT 模拟点、多轮修正；框训练课程需另行补充 | 选 checkpoint/设置，不更新 | 与训练覆盖相符的用户提示或明确标注的模拟提示 | 不会改变原主干 |
| 类 LISA/Sa2VA 的文字条件模型 | 图像—文字—mask 对齐训练 | 验证词义、定位、分割 | 图像+文字；点框可选 | 是否提高取决于新模型训练和验证 |
| 自动视觉提示生成器 | 训练视觉定位与错误判断 | 定阈值和工具预算 | 图像+初始分割/固定任务，不能读 GT | 可能改善自动推理流程，尚需实验 |
| 类 RaMA 的反馈适配 | 从训练病例产生/审核纠正监督，再训主干/adapter | 选择模型 | 更新后的模型自动推理 | 这是直接研究该问题的路线 |

### 4.1 当前纠错器训练是否要文字标注

当前 `TorchPromptCorrector` 接收目标区域、正负空间编码和上一轮概率；它不接收 Qwen hidden states。因此训练它时需要的是正确的结构化动作和空间提示，不必对每例写一段影像报告。可以由 `ET漏分→include`、`ET多分→exclude` 模板组织文本用于控制器回放检查。

实现边界：当前自定义训练 CLI 只生成误差点；本次补充 `--targets ET` 以匹配 ET 评价，未声称已经完成自定义网络的框提示训练。已下载的官方 nnInteractive 可以走作者训练好的切片框接口；它与自定义纠错器的权重不可混用。

如果以后接入 text embedding/FiLM/cross-attention，应另建 `(MRI, previous_mask, instruction, spatial_prompt, desired_mask)` 训练对，并设置同义改写、目标类别冲突、仅文字/仅空间等对照。这时才是在学习文字与分割边界的联系。固定两句模板能测试指令通路，不能证明通用语言推理。

### 4.2 训练时的提示由谁生成

固定主干得到 $z_0=f_\theta(x)$，从 train320 的 GT 和当前预测计算目标类别的 FN/FP，再生成正/负提示，训练纠错器 $g_\phi$：

\[
z_{t+1}=z_t+\mathbf1_{\Omega_t}g_t\,g_\phi(x,\sigma(z_t),c_t,p_t).
\]

这里修改的是纠错器参数 $\phi$；初始主干参数 $\theta$ 固定。$p_t$ 是用户模拟器产生的点/框，$c_t$ 是目标与操作。框里并不是每个体素都属于前景；负ET点也不等于背景。

有训练 GT 的模拟病例可以对目标区域使用稠密监督；真实人工反馈只有已确认位置可以监督。若用同一320训练出的主干在320上生成起始预测，错误会偏容易：建议先记录这点，必要时在320内部产生 out-of-fold 起始预测，不能拿val80或test100标签补训练错误。

### 4.3 测试时的提示由谁生成

有三种不同实验，必须分别标注：

1. **真实人工交互**：人看 MRI/当前 mask，指定目标与点/框/文字；网络不读取 GT。
2. **oracle 用户模拟**：评估程序用 test GT 生成有限预算的点击，模型只收到点击/框，GT另用于评分。这是交互算法评估，不是自动找错。
3. **自动提示**：视觉模型/规则根据图像与预测生成提示，不读取 GT。需要单独报告选点错误、无改进和拒绝操作；不能在结果差时换成GT点后仍称自动。

纯文本 Qwen 可以解析“ET分多了，保留水肿”，但只知道这句话时无法知道哪一处的 ET 错了。需要真实位置对象，或者具备视觉输入能力且经过验证的定位模型。文字提示可以成为唯一人工输入，但其背后的空间定位工作不会凭空消失。

## 5. 建议的实施顺序与消融

现阶段保留最佳 LegacyV2，先完成以下可归因的对照；Generalist扩容与交互实验分开，避免同时改两部分。

| 编号 | 初始分割 | 纠正方式 | 主要回答 |
|---|---|---|---|
| I0 | 同一 LegacyV2 checkpoint | 无提示 | 自动预测基线 |
| I1 | 同上 | 点/切片框 + nnInteractive | 外部预训练交互后端能否修正 ET |
| I2 | 同上 | 完全相同空间提示 + Qwen文字解析 + 同后端 | 语言接口是否正确，是否引入退步 |
| I3 | 同上 | 只在train320训练的纠错器 | 自有领域适配是否有效 |
| I4 | 同上 | 真实多样指令、同工具预算 | 是否比规则控制器更能理解意图 |
| I5 | 同上 | 可选视觉自动提示、不读GT | 能否减少人工选点 |

固定相同初始概率、病例与提示预算，报告0/1/3/5提示后的ET Dice、HD95、FP/FN体积、WT/TC退步、失败率和时间。点与框的操作量不同，应分组或给等价操作预算；不能把一个精确框与一个点默认为等信息量。固定提示回放衡量控制器，逐轮依据各方法当前错误重新模拟提示衡量闭环交互，两种协议也应分开。

公开 nnInteractive 训练数据包含 BraTS系列；本项目500例与其预训练病例是否重叠尚未逐例核对。严格独立测试声明需要额外查重，本次外部预训练实验应注明这一限制。[训练数据表](https://arxiv.org/html/2503.08373v1#A3)

## 6. 给老师的阅读顺序与表述

建议优先读 **LISA → SAM4MLLM → F-LMM → PAM → RaMA**，分别对应“语言 token 产生 mask”“语言模型自动产生空间提示”“固定 LMM 学小分割模块”“区域特征对齐语言”“纠正伪标签后适配主干”。想了解统一端到端模型，再读 **OMG-LLaVA、Sa2VA**。SAM2/nnInteractive用于理解提示模拟和3D交互工程。

可用于汇报的表述：

> 当前工作以已验证的五专家自动分割为起点，将交互意图与边界修正分开：文字确定改什么，点或切片框确定改哪里，3D纠错模型利用MRI和当前分割确定怎么改。训练提示由训练集GT模拟；测试提示来自用户或明确标注的用户模拟器。若目标转为无人点击的自动改进，将另行训练视觉提示生成器或利用训练反馈适配主干。

旧清单中本次明确核实的修正：F-LMM并非完整系统无需训练；PAM为NeurIPS2025；LISA为CVPR2024；SAM4MLLM为ECCV2024；OMG-LLaVA为NeurIPS2024；Sa2VA当前作者标注TPAMI2026。其余旧清单条目不能因为存在于附件就视为全部已经核实。
