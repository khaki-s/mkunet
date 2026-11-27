# 论文、现成代码与本轮实现逐项对照

检索/核对：2026-10-20。此前六篇专家论文见 [2026-10-19清单](/data02/chujingyi/brats_dataset_audit/expert_fusion_review_20261019/04_EXPERT_PAPERS_AND_CODE.md)。以下重点回答“具体复用了什么”。

| 来源 | 原任务/方法 | 本轮实际采用 | 不应混淆的范围 |
|---|---|---|---|
| [Controllable-LPMoE，ICCV2025](https://github.com/CSYSI/Controllable-LPMoE) | 挑战性对象分割，局部先验与骨干交互 | 主干作为接收者，特征残差注入 | 同位置3D标准MHA是适配，不是原2D deformable模块复现 |
| [MoME，CVPR2025](https://github.com/konyul/MoME) | 相机/LiDAR失效下的query级专家融合 | 局部query决定专家选择、缺失屏蔽 | 没照搬检测几何投影或路由分类loss |
| [QME，ICCV2025](https://github.com/jiezhu23/QME_ICCV25) | 人脸/步态/人体质量引导融合 | 作为后续质量估计设计依据 | 本轮没有加入其识别三元组loss |
| [RaMA，MICCAI2026](https://papers.miccai.org/miccai-2026/0975-Paper4948.html) / [代码](https://github.com/TianyuZhang-hdu/RaMA) | 心脏MRI域适应：MLLM纠错提示、多SAM修正、可靠性加权自训练 | 文字/视觉控制器与分割工具分离；保存反馈后离线训练 | 没有实现多SAM投票、论文评分加权或声称复现其域适应收益 |
| [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) / [论文](https://arxiv.org/abs/2503.08373) | 三维交互分割，点/框/涂画等 | `NNInteractiveBackend` **直接调用**官方`nnInteractiveInferenceSession` | 官方checkpoint是一通道、单目标接口，不自动成为四模态三头模型；仓库所述CVPR2025挑战赛成绩不写成主会论文 |
| [AgentTrek，ICLR2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/c681fb2bf1d785fbc766f3ea14758aab-Paper-Conference.pdf) / [代码](https://github.com/xlang-ai/AgentTrek) | GUI/text agent；Qwen2.5-7B/32B学习结构化动作 | 为选择Qwen2.5开放权重文本控制器提供顶会先例 | 没有把网页agent权重称为医学分割模型 |
| [ShowUI，CVPR2025](https://github.com/showlab/ShowUI) | 视觉-语言-动作GUI agent | 参考视觉观察→结构化动作接口；作者库支持Qwen2.5-VL | 本轮不调用GUI自动点击，不声称已完成MRI语义对齐 |

## 直接复用的类

1. `torch.nn.MultiheadAttention`：特征注入的QKV、mask、softmax、多头合并。
2. `dynamic_network_architectures.UNetDecoder`：复用原解码层，新增一个注入位置；附原库许可。
3. `dynamic_network_architectures.PlainConvUNet`：四模态局部修正器的网络主体；输入/输出适配为本项目新增，需要训练。
4. `nnInteractive.inference.inference_session.nnInteractiveInferenceSession`：本地官方权重后端，调用 `set_image`、`set_target_buffer`、`add_initial_seg_interaction`、`add_point_interaction`、`add_bbox_interaction`。
5. Hugging Face `AutoModelForCausalLM` / `Qwen2_5_VLForConditionalGeneration` 与官方chat template：可选本地LLM/VLM加载和生成。

没有复制不适用的2D算子、器官类别或识别loss；新3D适配与新交互数据契约有单独测试。复用成熟类不能代替本任务上的训练和消融。

## LLM具体选择

**文字指令优先**：[Qwen2.5-7B-Instruct官方权重](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)。它只需解释“ET分多了/补ET/改成NCR”，输出受限动作JSON；AgentTrek已经在非医学agent任务中采用该基座。

**可选视觉输入**：[Qwen2.5-VL-7B-Instruct官方权重](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)。接口允许提供本地ROI切片/overlay图，但只允许引用已有点击和ROI ID，不让生成坐标直接修改体素。没有默认声称VLM能可靠判断MRI错分。

特别核查：[RaMA当前config.py](https://github.com/TianyuZhang-hdu/RaMA/blob/main/src/config.py) 默认是在线 `qwen3-vl-plus` 服务。**本轮的本地Qwen2.5替代不是RaMA原LLM的完全复现**。用户要求开放权重，因此提供可替换的本地接口。加载时 `local_files_only=True`、`trust_remote_code=False`；不下载权重、不修改当前训练环境。

## 为什么暂不把UNet特征直接送进LLM

本版的文字进入路径为“文字→受限动作→提示修正器”。MRI边界由视觉修正器判断，LLM不直接输出三维mask。

Linear仅能改变张量维度，不能证明MRI特征与语言词义对齐。后续文本FiLM、视觉token到MLLM都需要图像—指令—纠错目标配对训练及独立实验；不能靠接一个线性层宣称已经完成。

## 来源固定与许可

专家源码固定版本/文件哈希在2026-10-19报告的 `literature/`；RaMA和nnInteractive已核对本地阅读快照：

- RaMA：`9431d2f992a32ee9766fa744cf17ef6f7c7d287e`，MIT。
- nnInteractive：`bb29d26b90211162d9b3c8fe5ef2cdf2d4941581`，代码Apache-2.0，官方checkpoint另有CC BY-NC-SA 4.0许可。

快照位于 `/data02/chujingyi/brats_dataset_audit/generalist_review_20261014/literature/repositories/`。本轮直接调用可选库，没有执行下载的作者训练脚本。Qwen模型许可及依赖按官方模型卡；当前lightmunet没有安装transformers/nnInteractive，真实权重推理尚未验证，功能测试使用明确标注的接口替身。
