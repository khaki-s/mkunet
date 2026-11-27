# PromptMoE 与本地 SAM 3 源码核验（2026-11-13）

**实测更新：** 后续已建立独立环境 `/data02/chujingyi/.venvs/brats_foundation_prompt`，保持原 nninteractive 环境不变，在物理 GPU1 成功加载真实 SAM3 与 nnInteractive；完成一例 val 的真实自动点修正、前四例 train 的候选反馈收集与 2 epoch router 接口测试。结果包含负收益，不能宣称已经实现提升。详见 [真实GPU验证说明](../verification/真实GPU验证说明.md)。下文第 4 节保留安装前审计与最小依赖分析，用户现在可直接使用已经建立的新环境。

## 1. PromptMoE 的正确文献与可复用部分

Stephen Price, Danielle L. Cote, Elke A. Rundensteiner. **PromptMoE: A Segmentation Refinement Framework Leveraging Mixture of Experts for Improved Prompting**. CVPR 2026, pp. 6325–6335。CVF 正式会议页已确认录用；作者 README 尚写 Submitted，不能据旧 README 降格为未录用，也不能混淆同名 AAAI 2026 异常检测文章。

- [CVF 正式论文页](https://openaccess.thecvf.com/content/CVPR2026/html/Price_PromptMoE_A_Segmentation_Refinement_Framework_Leveraging_Mixture_of_Experts_for_CVPR_2026_paper.html)
- [作者仓库](https://github.com/sprice134/PromptMoE)
- [作者完整核心源码](https://github.com/sprice134/PromptMoE/blob/66d61d66238b372a5e38859864a1590260628ed4/PromptMoE.py)
- [补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Price_PromptMoE_A_Segmentation_CVPR_2026_supplemental.pdf)

实际流水线是 **图像与原 mask → 专家提示图 → DES 选择与融合 → PPE 自动放点 → 冻结 SAM 修正**。适用的研究思想是学习选择有效提示，不重新训练整个分割模型；它并不是直接将 GT 错误中心训练成另一套分割网络。

`PromptMoE.py` 的 `PairRouter`（约第 41 行）是真正的可训练网络。给 context g 和专家 embedding v_i，先得到 h=MLP(g)，再计算：

\[
U_i=\mathrm{MLP}_U([h\odot v_i,h,v_i]),\quad
I_{ij}=\mathrm{sym}\{\mathrm{MLP}_I([v_i+v_j,v_i\odot v_j,|v_i-v_j|,h])\},
\quad S_{ij}=U_i+U_j+I_{ij}.
\]

源码 `forward_scores(g)` 返回 U[B,E]、I[B,E,E]、S[B,E,E]。对角线清零；**源码没有给这些输出加 sigmoid**，不能把它们写成严格在 [0,1] 内的概率。`gating_weights` 再做 pair-marginal 的 logsumexp、softmax 与 top-k。参数 `cfg` 需要 `E,d_ctx,d_hidden,n_layers,dropout`。

专家列表为距离、深度、颜色、超像素、对比度、亮度、纹理、SAM 区域等；它们多数是固定图像算子。`strat_topk_saliency_suppressed`、`extract_points` 是固定采点算法。预训练 SAM 特征提供图像上下文，作者不是从零训练另一套完整 UNet 来预测提示。

源码 `build_context_g` 拼接 SAM 全图池化、mask 区域池化与形状统计。它会根据 cfg 截断或补零；本次适配显式固定新维度，不沿用自然图像 router 权重或静默截断。作者 checkpoint `DES_ROUTER.pt` 不能直接视为 BraTS 的效用模型。

公开根目录有核心推理源码、demo、DES_ROUTER.pt 与结果，但未发现 DES 专用优化器／损失／训练循环。嵌套 `sam-hq/train` 属于 SAM-HQ，不是 DES 训练代码。因此，本次将真实 nnInteractive 后 Dice 增益作为回归监督的训练循环，必须标为 **BraTS 适配实现**，不能声称复制了作者未公开的训练程序。数学依据来自固定执行器的候选效用回归：监督的是“该提示执行后是否更好”，而非把分歧直接当错误真值。

本地原样源码位于 `../third_party/PromptMoE/`，commit 为 `66d61d66238b372a5e38859864a1590260628ed4`。未找到作者根目录许可证；嵌套 SAM 的许可证不能自动覆盖 PromptMoE 作者代码。此处保留本地研究快照与来源，公开再分发前需核实许可。

## 2. 本地 SAM 3 的实际接口

源码 `/data02/chujingyi/sam3-main`，权重 `/data02/chujingyi/model/sam3/master/sam3.pt`（约 3.3 GB）。无需再下载同一权重；safetensors 是另一种打包格式，官方本地 builder 这里使用 `.pt`。

直接复用：

```python
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
model = build_sam3_image_model(
    checkpoint_path='/data02/chujingyi/model/sam3/master/sam3.pt',
    load_from_HF=False, device='cpu', eval_mode=True,
    enable_inst_interactivity=True, compile=False,
).to(device).eval().requires_grad_(False)
processor = Sam3Processor(model, device=device)
state = processor.set_image(pil_rgb_slice)
masks, quality, lowres = model.predict_inst(
    state, point_coords=xy_points, point_labels=point_labels,
    box=xyxy_box, mask_input=lowres_old_mask_logits,
    multimask_output=True, normalize_coords=True)
```

- builder：`sam3/model_builder.py:573`。`load_from_HF=False` 禁止自动下载；SAM 1 风格交互需要 `enable_inst_interactivity=True`。
- 图像编码：`Sam3Processor.set_image`（约第 40 行）→ `model.backbone.forward_image`，`vision_features` 为 [B,256,Hf,Wf]。
- 点／框／旧 mask：`sam3/model/sam3_image.py:628` 的 `predict_inst` → `sam1_task_predictor.py:234`。点是 SAM 像素 `(x,y)`，不是 NIfTI 的 `(X,Y,Z)`。
- `Sam3Processor.set_text_prompt` 是文字概念检测接口；`add_geometric_prompt` 是归一化 cxcywh 正负框。它们与 instance predictor 不是同一个 API，不能把文字、四模态 MRI、三类 logits 原样塞进一个统一调用。
- SAM 3 的 mask 输入分辨率从运行时 `sam_prompt_encoder.mask_input_size` 读取，不能照搬 SAM 1 文档硬编码 256。

四模态必须分别作为切片输入，而非伪称 pretrained RGB 三通道模型直接接受 MRI 四通道。每模态使用相同固定归一化，灰度复制为 RGB。此做法仍有自然图像到 MRI 域差距；SAM 的质量分数不等于 BraTS Dice，更不代表临床错误置信度。

## 3. 新候选模块与证据边界

实现 `foundation_prompt_v2/sam3_candidates.py`，仅生成候选，不直接覆盖最终 mask：

1. 当前 WT／TC／ET 选固定数量的已有目标切片；默认每 head 1 张。
2. 四模态分别走冻结 SAM 3，用旧 mask 的内部点、框与低分辨率 mask logit 作为初始条件。
3. SAM 候选与当前 head 的差异，产生待验证正／负点或 2D 框；最大差异连通域内部放点，历史位置按物理距离抑制。
4. 六槽输出为 WT+、WT−、TC+、TC−、ET+、ET−；不存在有效候选时槽为 None。
5. context 固定 2620 维：四模态各 256 维全图特征池化 + 三 head 各四个状态统计（1036 维），再加六槽各 256 维候选差异区域池化与 8 个几何／状态量（1584 维）。区域池化直接复用预训练 SAM 特征，采用面积下采样避免小区域在特征网格上完全消失。8 个量依次为 present、归一化 x/y/z、SAM score、差异面积占切片比、差异区域对其 bbox 的填充比、模态编号/3。空槽全零且 present=0。后续效用 router 因此能看到具体候选位置、大小和局部图像证据，再决定选哪项或 STOP。

`targets` 仅是 WT/TC/ET 的结构化筛选，**没有伪装为实际 SAM 文本提示**。ED/NCR 不是唯一一个 nested head：需由想纠正的边界决定操作。完全没有旧 mask 的目标不会被本版凭空发现，metadata 显式记录这一局限。自然图像 SAM 分歧不是 GT；不能保证任一提示提升。

CPU fake-API 测试覆盖固定维度、坐标反转、冻结、正负方向、box 信息预算、重复抑制、缺失模态、空目标与输入验证。通过 4 项测试；真实权重与 MRI 执行另有上述 GPU1 验证，不把 fake 测试混作真实模型证据。

## 4. 安装前的环境检查

`SAM3_preflight.json` 记录不加载模型的只读检查。nninteractive 环境 Python 3.11。递归检查 model_builder 的导入链后，确认缺少 `ftfy`、`iopath`、`regex`、`psutil`、`pycocotools` 与 `pkg_resources`；sam3 未安装。原 README 推荐 Python >=3.12，pyproject 的 >=3.8 则较宽松，不能凭后者保证所有依赖在 3.11 成功。

最初考虑将 SAM 3 特征／候选导出放在专用环境，nnInteractive 保持现有环境；两者也可通过磁盘候选和 embedding 交换。实际后续选择继承原环境的独立 venv，补齐依赖后已经在同一进程验证真实 checkpoint 推理；原环境未改变，未启动正式训练。


### 4.1 现环境的最小补依赖候选命令（未执行）

```bash
/database2/chujingyi_env/nninteractive/bin/python -m pip install 'setuptools<81' ftfy==6.1.1 iopath regex psutil pycocotools
env PYTHONPATH=/data02/chujingyi/sam3-main PYTHONNOUSERSITE=1 /database2/chujingyi_env/nninteractive/bin/python -c "from sam3.model_builder import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor; print('SAM3 import OK; no checkpoint loaded')"
```

这是按照实际源码导入链提出的**最小导入修复尝试**，不是官方环境复现保证。`pkg_resources` 已在当前 setuptools 84.2.1 中移除，旧 SAM3 源码仍直接导入它；`setuptools<81` 用于恢复这一接口。也不需要单独安装旧 PromptMoE 的 segment-anything、cv2、Marigold，新的候选生成器调用本地 SAM3，router 从保留源码选择原类。

当前 torch 2.7.1+cu118、torchvision 0.22.1+cu118、numpy 2.2.6；分别与 SAM3 README 的 CUDA>=12.6 和 pyproject 的 NumPy<2 不一致。不要把“import 成功”写成“真实模型兼容”。如果最小补依赖仍失败，应建立独立的官方推荐 SAM3 环境，再执行源代码导入、权重加载和一病例 smoke test。未验证前不在原 nnInteractive 环境盲目升级 torch/CUDA/NumPy。

`cv2`、`decord`、`torchcodec` 是当前图像分支不走的延迟视频相关依赖；`flash_attn_interface`、`torch_generic_nms`、`cc_torch`、`xformers` 在源码有可选 fallback，不为第一版强行要求。`triton` 是部分导入链直接依赖，当前已安装。

### 4.2 候选覆盖率必须先检查

原 mask 通过 ±2 logit 给 SAM，是初始条件而不是强制输出真值；仍可能因其过强或模型倾向保持原结果而几乎不产生差异。metadata 导出 `sam_predict_calls`、`empty_disagreement_calls`、`valid_slots`、`valid_action_count`、`missing_region_limitation`。train320 导出后先统计每个槽的有效覆盖率、正收益／负收益／零收益数量，以及“所有候选为空”的比例，再开始 router 训练。

有局部 SAM 特征也不等于知道真实错误：global/region pooling 会丢掉一部分边界细节，二维切片无法替代完整三维结构；六槽每槽仅保留一项会丢失其他潜在优质候选。若 GT 只在训练阶段评分时发现候选上限也不优于原 mask，应改候选来源而非强迫 router 选一个。STOP 必须始终可用。
