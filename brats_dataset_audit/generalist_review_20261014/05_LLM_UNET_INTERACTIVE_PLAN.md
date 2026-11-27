# LLM、视觉特征与交互修正：可选研究路线与代码计划

本部分只有文献分析和计划，**没有实现LLM接口、没有调用外部模型发送影像，也没有改变现有训练类**。文字、框、画笔只是可能的交互方式；LLM不是当前缺失模态分割的必要组件。

## 1. 先确定研究问题

如果目标仍是“无需人工的15种缺失输入都尽量分得好”，先做五专家2×2消融，并考虑[非LLM方向](07_NEXT_DIRECTIONS_AND_DECISIONS.md)。如果目标新增为“用户能以低交互成本修正预测”，再单列交互式分割任务。自动Dice与用户纠正后的Dice不能放在同一列声称纯网络泛化提升。

最容易验证的第一版是：保留已训练分割器，用户点/框/画笔→独立的提示式3D修正器；随后再检验LLM是否能把自然语言转为更有效的修正操作。只有确实需要开放语义、复杂关系或多轮推理时，再做可训练的UNet↔LLM特征连接。

## 2. 可靠参考与源码

| 工作 | 出处/作者库 | 已核查的实现 | 可迁移内容与限制 |
|---|---|---|---|
| RaMA | [MICCAI 2026](https://papers.miccai.org/miccai-2026/0975-Paper4948.html)；[代码](https://github.com/TianyuZhang-hdu/RaMA/tree/9431d2f992a32ee9766fa744cf17ef6f7c7d287e) | LLM看原图/预测叠加图；输出评分、正负点；SAM修正、伪标签自训练 | 最贴近纠错闭环；其2D心脏域适配设置不能直接等同当前3D交互推理 |
| Sa2VA: Marrying SAM2 with MLLM for Dense Grounded Understanding of Images and Videos | 2025预印本，作者当前仓库标注TPAMI 2026；[作者代码](https://github.com/bytedance/Sa2VA/tree/b6fed1a7928ad4adfa124f1fe79031c1f58ec7a1) | 视觉到LLM的MLP；`[SEG]`隐藏状态到SAM2提示维度的MLP；文本loss与mask BCE/Dice | 直接支持双向投影思路；换成nnU-Net特征后仍必须重新训练对齐 |
| STAMP: Better, Stronger, Faster: Tackling the Trilemma in MLLM-based Segmentation with Simultaneous Textual Mask Prediction | [作者CVPR 2026项目](https://github.com/HKUST-LongGroup/STAMP/tree/891b8587eb4dfd3f0aa539937c0c527a946d31ba) | `model/modeling_qwen2_vl.py`及推理脚本；并行mask预测与语言生成分开 | 自然图像任务证明mask不必逐像素自回归生成；3D体素体量更应避免文本逐体素输出 |
| Text4Seg: Reimagining Image Segmentation as Text Generation | [ICLR 2025论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/04d8c25cbf0d5e1b70d64e672ac92637-Paper-Conference.pdf)；[作者库](https://github.com/mc-lan/Text4Seg) | 公开模型/训练与分割序列化路线；本轮未逐文件下载核查 | 是另一种视觉语言分割范式，不是3D项目的优先实现；语言序列长度及几何精度需要验证 |
| nnInteractive: Redefining 3D Promptable Segmentation | [2025预印本](https://arxiv.org/abs/2503.08373)；[作者后端](https://github.com/MIC-DKFZ/nnInteractive/tree/bb29d26b90211162d9b3c8fe5ef2cdf2d4941581) | `nnInteractive/inference/inference_session.py`有points、scribble、lasso、bbox接口；不同checkpoint支持的交互类型需读取配置 | 强的3D提示分割参照，不需要LLM；本轮未核实到可据以标成CVPR/ICCV主会论文的出处 |
| MultiverSeg | [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Wong_MultiverSeg_Scalable_Interactive_Segmentation_of_Biomedical_Imaging_Datasets_with_In-Context_ICCV_2025_paper.pdf)；[作者库](https://github.com/halleewong/MultiverSeg) | 发布模型权重、交互推理示例与Slicer扩展；本轮核查仓库页面 | 说明利用已标样本与交互上下文也是替代路线；Slicer插件不等于模型天然是原生3D UNet |

## 3. 路线A：LLM作为纠错控制器，不训练UNet→LLM映射

参考RaMA/FetalAgents的工具协作方式。用户看到预测后输入“框内ET漏分”或给一个负点；系统保持病例、区域、物理模态、上一轮mask和坐标变换的一致状态。

```text
原自动分割mask + 可用模态 + 用户文字/点/框/画笔
  → 可选MLLM查看局部切片及叠加图
  → 受约束动作：target_region / add_or_remove / ROI / points / stop
  → 3D提示修正器（nnInteractive基线或单独训练的prompt decoder）
  → 新mask + 局部变化 + 用户再次确认/补充
```

MLLM输出可验证的结构化动作。框必须来自用户或经坐标检查的模型输出；“这里”要绑定正在看的切片/ROI，不能让语言模型猜一个无依据的3D位置。修正器的输入包含原图、原mask、正负提示和区域类别。现有普通nnU-Net没有prompt条件接口，不能仅给它多传一个字符串或bbox就期待它修正。

首先冻结模型权重，只迭代提示与输出。测试时微调是另一个实验条件，必须报告每病例更新步数、额外时间、是否跨病例保留状态；不能与零更新推理混为一项。

## 4. 路线B：真正的UNet特征→LLM token→分割提示

**维度对齐不等于语义对齐。** 把C维张量用Linear映射成LLM隐藏维度，只解决张量尺寸；预训练LLM并不会因此理解MRI、WT/TC/ET或缺失模态状态。需要训练集中的图像—指令—目标mask/修正动作对应关系。

参考Sa2VA已核查的两个连接：

* [视觉MLP与分割MLP](https://github.com/bytedance/Sa2VA/blob/b6fed1a7928ad4adfa124f1fe79031c1f58ec7a1/projects/sa2va/hf/models/modeling_sa2va_chat.py#L144)：视觉特征经LayerNorm/Linear/GELU/Linear进入LLM；`text_hidden_fcs`把LLM特征投影到SAM2提示维度。
* [训练模型](https://github.com/bytedance/Sa2VA/blob/b6fed1a7928ad4adfa124f1fe79031c1f58ec7a1/projects/sa2va/models/sa2va.py#L239)：取`[SEG]`隐藏状态，结合视觉分割分支；返回语言loss、mask BCE和Dice。

拟议3D适配（尚未实现）：

\[
F=E_{3D}(x,a)\in\mathbb R^{B\times C\times D'\times H'\times W'},\quad
T_v=P_v(\operatorname{ROIResample}(F))+P_{xyz}+P_{modality},
\]
\[
h_{seg}=\operatorname{MLLM}(T_v,T_{text},T_{history})_{[SEG]},\quad
t_{seg}=P_s(h_{seg}),\quad
\widehat M=D_{prompt}(F_{multi-scale},t_{seg},P_{box/point},M_{previous}).
\]

ROIResample先用固定大小的三维网格或少量query汇聚token，保留xyz位置；先尝试几十至约百个ROI token，由验证集和显存决定。不能把128×160×112体素全部作为LLM token，也不能只做全局平均后要求模型给出精确边界。分割decoder仍读取带空间信息的多尺度特征，LLM承担语义与动作条件。

这是**参考Sa2VA接口的拟议适配**，不是Sa2VA已经实现的nnU-Net版本。若采用图像切片MLLM而非直接UNet token，则应另列2.5D基线，不能把两个接口写成同一个已经完成的方法。

训练分步：

1. 冻结当前自动分割器，生成训练集内部的预测与误差样本；模拟框/点/画笔和明确的目标区域指令。不要用test100难例生成训练指令。
2. 先训练prompt decoder和投影模块，让纯几何提示能够可靠纠错。固定缺失模态策略，训练与交互推理均传入mask。
3. 冻结视觉主干和LLM，训练连接模块；确有足够语义数据再给LLM加LoRA。单靠320例病例与重复模板，未必足够支持自由文本泛化。
4. 只在有明确监督目标时使用语言token交叉熵；mask部分用已核查的BCE+Dice。若增加ROI外保持、层次约束或指令一致性loss，逐项列为本项目新增假设并消融，不能笼统声称论文使用了同一总loss。

## 5. 几何与标签是交互实现的关键接口

屏幕像素→切片轴/索引→原始体素→世界坐标→预处理体素/ROI，每一步保存可逆变换，含spacing、origin、direction、裁剪和重采样。2D框不自动等于3D框，应明确厚度或要求用户再给一个空间约束。

操作分别指向WT/TC/ET或互斥类ED/NCR/ET；输出满足ET⊆TC⊆WT。“删除ET”还需说明是变为NCR还是背景，不能无声猜测。语言控制器不得把缺失模态的内容当观测证据。

每次交互保存原始提示、结构化动作、变换、旧/新mask、实际可用模态、模型版本、时延和停止原因。可撤回到上一轮，修改默认限定在明确ROI及其必要边界带；这些是可复核的产品行为，不是新论文loss。

## 6. 拟建目录与验收

未来另建`interactive_v1/`，不在当前300轮trainer中硬塞LLM依赖：

| 文件/模块 | 职责 |
|---|---|
| `session.py` | 病例、历史提示、mask版本和撤回 |
| `geometry.py` | 切片/体素/世界坐标往返与ROI变换 |
| `prompt_schema.py` | 区域、正负点、框、操作类型及验证 |
| `controller.py` | 无LLM规则基线；可选MLLM结构化动作 |
| `refiner.py` | 提示式3D分割后端接口 |
| `feature_projector.py` | 仅路线B：UNet token与LLM映射 |
| `prompt_decoder.py` | 仅路线B：文字/几何/旧mask条件修正 |
| `simulate_interactions.py` | 仅训练集生成纠错序列 |
| `evaluate_interactive.py` | 固定提示预算、交互次数、Dice变化与时延 |

先做三条基线：原自动预测；纯框/点修正器；同一修正器+LLM控制器。再比较直接特征对齐。每轮报告Dice、HD95、达到目标Dice所需交互次数、提示外变化、失败率、时延和显存。人工提示与GT模拟oracle提示分开；不能把自动分割与多轮人工纠错当同预算比较。

Sa2VA/TSegAgent等依赖与当前torch2.0.1训练环境不同，未来用独立环境或进程接口连接；本轮没有安装它们到训练环境。
