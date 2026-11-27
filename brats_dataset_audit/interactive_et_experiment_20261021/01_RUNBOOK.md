# 在已有 LegacyV2 五专家上开展交互实验：操作步骤

已下载 nnInteractive + Qwen 的当前执行教程见 [03_PRETRAINED_READY_TO_RUN.md](03_PRETRAINED_READY_TO_RUN.md)。本文件保留自定义纠错器训练及手动交互接口的详细说明；其中训练和下载步骤不是当前预训练推理路线的必需步骤。

## 0. 哪些要训练，哪些不用

| 组件 | 现在怎么处理 | 是否需要新权重 |
|---|---|---|
| BraTSAgentGeneralistLegacyV2Loss300 | 固定现有 checkpoint_best.pth，生成初始预测 | 已有，不重训 |
| 本项目 TorchPromptCorrector | 用原 train320 的预测、GT 和模拟点击训练 | 需要训练，没有可直接下载的本项目预训练权重 |
| Qwen2.5-7B-Instruct | 固定参数，将文字转成受约束的修正动作 | 下载官方权重，不微调 |
| nnInteractive 可选对照 | 用官方预训练权重执行单通道、二值 ET 交互 | 下载即可试验，不要求在本项目重训 |
| Qwen2.5-VL-7B-Instruct | 后续可选，输入已绑定 ROI 的切片图 | 第一阶段不需要下载 |

**推荐顺序：四模态完整输入 → 正负点纠错 → 加文字控制 → 扩展缺失模态。**

不用先训练 FeatureLocal/FeatureComm，也不用重新训练当前最佳五专家。初始分割和后续修正之间通过导出的 WT/TC/ET 概率衔接。当前没有读取 LegacyV2 中间特征的必要条件。

~~~mermaid
flowchart LR
    A[可用 MRI] --> B[冻结 LegacyV2 五专家]
    B --> C[初始 WT/TC/ET 概率]
    A --> D[独立 3D 局部纠错器]
    C --> D
    E[人工选 ROI 和 ET 正负点] --> D
    E --> F[已注册的位置对象]
    G[人工文字指令] --> H[规则解析或冻结 Qwen]
    F --> H
    H --> I[目标 ET 与 include / exclude 动作]
    I --> D
    D --> J[当前病例修正结果]
~~~

当前文字分支是工具控制，不是 LLM hidden states 进入 UNet 的特征对齐。下载 Qwen 不会自动学会 MRI 边界，也不会自动更新主干参数。

## 1. 固定目录与环境

以下命令由你手动执行。本次未执行下载、GPU 推理或训练。

~~~bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results

RUN=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021
BASE=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres
SPLIT=/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json
RAW=/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021
OLDPY=/database2/chujingyi_env/lightmunet/bin/python
~~~

原 lightmunet 实测 torch=2.0.1+cu118、torchvision=0.15.2、nnunetv2=2.8.0、dynamic_network_architectures=0.4.4；未装 transformers/nnInteractive。原模型导出和本项目纠错器先沿用这个环境。部分非激活终端需要在单次命令前添加：

~~~bash
env LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib "$OLDPY" --version
~~~

后面的新环境不要强制指向旧环境的库路径；建议另外开一个终端、激活对应环境。

## 2. 补导出概率：只做推理

现有 test100_15_modalities 完成 100×15，validation_15m 完成 80×15，但两者 manifest 中 save_probabilities=false。硬标签不能恢复网络置信度，不能拿硬标签假装原概率图。

旧 test100 使用 checkpoint_best.pth，其文件 SHA256 已核对一致。旧 validation_15m 记录 stage_epoch=299，不应将旧验证分数直接当成 best checkpoint 的逐例起点。本流程统一重导出 best，保留 TTA。

先导出 32 个训练病例：

~~~bash
CUDA_VISIBLE_DEVICES=2 "$OLDPY" scripts/brats2021_audit_v2/predict_generalist_missing_modalities.py \
  --manifest "$RUN/manifests/train32_full.json" \
  --model-folder "$BASE" --checkpoint checkpoint_best.pth --fold 0 \
  --output "$RUN/predictions/train32" --device cuda --save-probabilities
~~~

再导出 8 个验证调试病例：

~~~bash
CUDA_VISIBLE_DEVICES=2 "$OLDPY" scripts/brats2021_audit_v2/predict_generalist_missing_modalities.py \
  --manifest "$RUN/manifests/val8_full.json" \
  --model-folder "$BASE" --checkpoint checkpoint_best.pth --fold 0 \
  --output "$RUN/predictions/val8" --device cuda --save-probabilities
~~~

每例应得到 NIfTI 分割、NPZ 概率和路由记录。概率必须是恢复到原始完整体积的三通道 WT/TC/ET。保持默认 TTA，不加 --disable-tta。输出目录须为空；发生中断后不要直接重跑到非空目录，另建目录并相应修改准备路径。

## 3. 准备交互输入

批量包装使用固定清单，将预测与同一病例的原 MRI 对齐；train32 添加原训练 GT，val8 不向纠错器提供 GT：

~~~bash
"$OLDPY" "$RUN/prepare_group.py" --group train32 --execute
"$OLDPY" "$RUN/prepare_group.py" --group val8 --execute
~~~

输出分别在 prepared/train32 与 prepared/val8。包装脚本默认不加 --execute 时只打印命令。它不会覆盖已准备文件。

检查单例的形状与身份：

~~~bash
"$OLDPY" - <<'PY'
from pathlib import Path
import numpy as np
folder = Path("/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/prepared/val8")
with np.load(folder / "BraTS2021_00380.npz", allow_pickle=False) as d:
    print(d["case_id"].item(), d["split"].item())
    print("MRI", d["mri"].shape, "logits", d["logits"].shape)
    print("available", d["modality_mask"])
    assert d["mri"].shape[0] == 4 and d["logits"].shape[0] == 3
    assert d["mri"].shape[1:] == d["logits"].shape[1:]
    assert "atomic_labels" not in d.files
PY
~~~

当前 plans 是 SimpleITKIO，导出概率 C,Z,Y,X；prepare_case.py 的 zyx 参数会转成 nibabel 原始数组 C,X,Y,Z。点击坐标遵循这个原始数组索引，不能直接套用屏幕像素或重采样后的坐标。

标签只接受本项目内部编码：0=BG、1=ED、2=NCR、3=ET。不是原始 BraTS 标签表。MRI 会在全病例层面标准化一次，并保留 raw MRI 给可选 nnInteractive 后端。

## 4. 先训练独立纠错器

~~~bash
CUDA_VISIBLE_DEVICES=2 "$OLDPY" scripts/brats2021_audit_v2/interactive/train_corrector.py \
  --manifest "$RUN/manifests/corrector_train32.json" \
  --splits-file "$SPLIT" --fold 0 \
  --steps 1000 --rounds-per-case 3 --roi-size 64 64 64 \
  --features 16 32 64 --learning-rate 0.001 --seed 0 \
  --device cuda:0 --output "$RUN/checkpoints/corrector_pilot32_s0.pth"
~~~

这里的 1000 是优化步数，不是 epoch；32 例与 1000 步是功能试跑预算，不代表收敛或正式实验结论。输出父目录由保存函数创建。

实际训练过程：

1. 从原 train 病例的自动预测与 GT 比较得到 FN/FP。
2. FN 内部生成正点，FP 内部生成负点；取一个局部 ROI。
3. 纠错器接收 MRI、可用性、上轮概率、目标类别、点图，预测 logits 增量。
4. 标准 BCEWithLogits 只监督本次目标头的已知条目。模拟交互有原训练 GT，可监督 ROI；真实点反馈只有已确认点的部分监督。
5. 执行本轮修正，再从修正后状态生成下一轮点击。

**现有训练 CLI 在 WT/TC/ET 中随机选择有错误的目标，并非 ET 专项训练；没有 --target ET、ET 采样权重或自动保存 best 的参数。** 第一轮可以直接使用它训练通用修正器，在推理时只发 ET 动作。ET 定向采样、少量目标体素的损失平衡属于后续需单独实现和消融的改动。

主干、五个专家和 Qwen 均不在此优化器中。初始化为零增量的 --demo-untrained 只能做接口演示，不可作为已训练修正器的替代。

此外，当前单轮增量上限为 8；对绝对值大于 8 的高置信错误，未点击体素可能无法单轮翻转。先看 [ET 实验说明第 4 节](02_ET_EXPERIMENT_AND_REFERENCES.md)，试跑验证后再扩大训练，不把未验证的纠错器当作必然提升 ET 的方法。

## 5. 在一个验证病例上做真正的正负点修正

先在现有影像查看器中打开 MRI、初始预测；确定 ROI 和真实点击位置。当前仓库是 JSON/命令行后端，**没有接好的网页或 3D Slicer 点击 GUI**。可以先从查看器记录 native voxel 坐标，或记录 RAS 毫米世界坐标后用 world_mm 字段。LPS 坐标须先转换；数组下标、RAS/LPS 和切片显示方向不能混用。

下面是文件格式示例，数字只是示例坐标，不是 BraTS2021_00380 的真实标注。务必改成该病例实际位置，再保存为：

**$RUN/interactions/00380_round1.json**

~~~json
{
  "rois": {
    "roi_et_1": {"start": [60, 60, 30], "stop": [124, 124, 94]}
  },
  "points": [
    {"point_id": "et_pos_1", "voxel": [92, 92, 62], "target": "ET", "positive": true}
  ],
  "commands": [
    {
      "text": "ET漏分了，补上这个正点附近的ET",
      "target": "ET",
      "roi_id": "roi_et_1",
      "point_ids": ["et_pos_1"]
    }
  ]
}
~~~

漏分用正点；过分割则设置 positive=false、换成负点 ID，文字使用“ET分多了，保留周围水肿”。ROI 为半开区间，start 包含而 stop 不包含，点击须在 ROI 内，尽量远离过渡边界。默认 ROI 仅限定可修改范围；它不自动表示“框内全是 ET”。

先用规则控制器，隔离分割纠错能力：

~~~bash
CUDA_VISIBLE_DEVICES=2 "$OLDPY" scripts/brats2021_audit_v2/interactive/correct_case.py \
  --case "$RUN/prepared/val8/BraTS2021_00380.npz" \
  --interactions "$RUN/interactions/00380_round1.json" \
  --corrector-checkpoint "$RUN/checkpoints/corrector_pilot32_s0.pth" \
  --controller rule --device cuda:0 \
  --output "$RUN/corrections/00380_rule_round1"
~~~

若文字不被简单规则支持，commands 可改为显式动作，省去文本歧义：

~~~json
{
  "action": {
    "target": "ET",
    "operation": "include",
    "roi_id": "roi_et_1",
    "positive_point_ids": ["et_pos_1"],
    "replacement_class": null
  }
}
~~~

注意：显式 action 会绕过文字解析，不能用它评估 LLM。当前 operation 的名字是 include/exclude/replace，不是 exclude_from_target。

检查 corrected_internal_labels.nii.gz、state.npz、session.json：

- 不仅点击本身要改变，其附近错误边界也应有改善；以 GT 的 ET Dice、FN/FP 体积验证。
- session.json 同时有硬约束前、后的提示满足率；只看硬约束后的 100% 不能证明网络学会修正。
- ET 负点仅表示“不是 ET”，不能改成全背景。ET 正点必要时使 TC/WT 在该点也为正；因此“保护 WT”要实际统计，不能宣称任何时候 WT 都完全不变。
- 普通 ET 动作主要修改 ET 头；显式 replace=NCR 才具有完整 (WT,TC,ET)=(1,1,0) 类别语义。

补点：在输出 replay.json 基础上加入新点和命令，仍对**最初 prepared/val8 的同一病例 NPZ**运行到新目录；不要将上轮 state.npz 当起点又重放全部旧命令。commands 中 {"undo":true} 撤回。规则与 LLM 对照使用原始 text 交互文件，不能使用已规范成 action 的 replay 文件。

## 6. 下载和接入 Qwen：不重新训练分割模型

第一版只需 [Qwen2.5-7B-Instruct 官方权重](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)。本地代码使用官方 Transformers 的 AutoTokenizer、AutoModelForCausalLM 与 chat template；它不是从论文里复制出的医学专用 LLM。

保留 lightmunet，新建独立环境。在新的、已初始化 conda 的终端运行：

~~~bash
conda create -p /data02/chujingyi/envs/brats_prompt_llm \
  --clone /database2/chujingyi_env/lightmunet
conda activate /data02/chujingyi/envs/brats_prompt_llm
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet

python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install "transformers==4.51.3" "huggingface_hub[cli]>=0.34,<1.0" safetensors pillow
python -m pip check
~~~

PyTorch/CUDA wheel 配对来自 [PyTorch 官方版本表](https://docs.pytorch.org/get-started/previous-versions/)。上述是与现有 CUDA 11.8 环境衔接的安装起点，不是本机已验收的新环境；以驱动、pip check 和实际导入为准，不要将失败的安装覆盖到原训练环境。

下载：

~~~bash
hf download Qwen/Qwen2.5-7B-Instruct \
  --local-dir /data02/chujingyi/model/Qwen2.5-7B-Instruct
~~~

此命令包含 tokenizer、配置和模型分片，不要只下载一个 safetensors 文件。下载接口参考 [HF CLI](https://huggingface.co/docs/huggingface_hub/v0.34.0/guides/cli)。正式实验记录下载 revision 与 pip freeze，避免未来 main 版本变化。

只导入、不加载大权重的预检：

~~~bash
python - <<'PY'
import torch, nnunetv2
from transformers import AutoTokenizer, AutoModelForCausalLM
from nnunetv2.utilities.brats2021_audit_v2.interactive.model import TorchPromptCorrector
print(torch.__version__, torch.cuda.is_available(), nnunetv2.__file__)
PY
~~~

实际加入 LLM，使用**同一纠错器、同一初始病例、同一点击和原始 text JSON**：

~~~bash
RUN=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021
CUDA_VISIBLE_DEVICES=2,3 python scripts/brats2021_audit_v2/interactive/correct_case.py \
  --case "$RUN/prepared/val8/BraTS2021_00380.npz" \
  --interactions "$RUN/interactions/00380_round1.json" \
  --corrector-checkpoint "$RUN/checkpoints/corrector_pilot32_s0.pth" \
  --controller qwen-text \
  --llm-path /data02/chujingyi/model/Qwen2.5-7B-Instruct \
  --device cuda:0 --llm-device cuda:1 \
  --output "$RUN/corrections/00380_qwen_round1"
~~~

这里进程中的 cuda:0 对应物理 GPU 2，cuda:1 对应物理 GPU 3。代码目前按 FP16 加载整个 LLM，没有 4bit 量化或自动多卡切分；7B 级权重本身约十几 GB，再预留推理内存。只有一张卡且放不下时，--llm-device cpu 可作为慢速功能验证，实际所需 RAM 以模型加载为准。

第一次对比建议在新环境中也用 --controller rule 跑一次，以免将 PyTorch 版本差异算作 LLM 效果。

LLM 从“补充 ET / 删除多余 ET / 明确替换成 NCR”等文字中产生结构化动作；坐标由你提供。相同动作与相同纠错器应产生相同或数值容差内一致的分割，不能要求换成 Qwen 后同一动作自动多涨 Dice。

## 7. 可选：先用官方 nnInteractive 验证交互，无需先训练本项目纠错器

这是单通道二值 ET 对照，和四模态纠错器分别报告。它可以让你先确认真实点击流程是否有效。

在新环境安装官方后端并下载权重：

~~~bash
python -m pip install "nnInteractive==2.6.0"
hf download MIC-DKFZ/nnInteractive --include "nnInteractive_v1.0/*" \
  --local-dir /data02/chujingyi/model/nnInteractive
python -c "from nnInteractive.inference.inference_session import nnInteractiveInferenceSession; print('backend import OK')"
~~~

版本号与依赖核对于 [官方 pyproject](https://github.com/MIC-DKFZ/nnInteractive/blob/master/pyproject.toml)；模型子目录来自 [官方模型清单](https://huggingface.co/MIC-DKFZ/nnInteractive/blob/main/models.json)。模型约 400 MB；这是可选下载，不是 Qwen 的依赖。下载后首次真实病例推理仍需验证，本项目此前只验证过适配接口与合成测试。

将纠错器 checkpoint 参数替换为官方模型目录：

~~~bash
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/interactive/correct_case.py \
  --case "$RUN/prepared/val8/BraTS2021_00380.npz" \
  --interactions "$RUN/interactions/00380_round1.json" \
  --nninteractive-model /data02/chujingyi/model/nnInteractive/nnInteractive_v1.0 \
  --nninteractive-modality 1 --controller rule --device cuda:0 \
  --output "$RUN/corrections/00380_nninteractive_round1"
~~~

1 表示选择 T1ce；0=T1、2=T2、3=FLAIR。只能选该病例实际可用的通道。传模型根目录，不要传 fold_0 或某个 pth。当前适配器支持 include/exclude，不支持三头原子类 replace。不保证这个通用权重在你的 ET 上优于已训练纠错器。

## 8. 从试跑扩大到正式实验

1. 用 train320_full.json 替换第 2 步训练清单，输出 predictions/train320；用 val80_full.json 导出 predictions/val80。
2. 分别执行 prepare_group.py --group train320 --execute 和 --group val80 --execute。
3. 训练命令换成 corrector_train320.json、新输出路径；可从 10000 步预算开始，在验证集比较预先安排的训练预算。它是待验证起点，不是已调优值。
4. 当前入口只在结束保存，不会自动验证/挑 best。--initialize-from 只加载权重并重建优化器，不能声称精确恢复训练状态。记录每段优化步数和初始化来源。
5. 先评估所有 80 例的 ET 正负点，固定 1/3/5 次交互预算；设置确定后，再用 test100_full.json 和 prepared/test100 做最终评价。
6. 后续若做缺失模态，必须为每个组合重新生成对应缺失输入下的主干概率，并按相同可用性准备纠错输入。仅把 full 模态纠错 NPZ 的 MRI 置零、继续保留 full 模态旧概率，会泄漏被移除模态的信息。

当前 train_corrector.py 没有内置模态随机丢弃。覆盖 15 种组合时，应建立“病例×组合”的独立 NPZ 及训练 manifest，仍使用原 case_id 核验 train 身份，文件路径区分组合。先完成 full 模态 ET 对照，再扩展具有/缺少 T1ce 的组合，最后报告全部 15 组合。

即时修正只改善当前病例。若要改善以后无点击的自动分割，需要另做基于原 train 病例的反馈再训练/蒸馏；本次纠错器训练不会使 LegacyV2 的无提示输出自动提升。validation/test 的点击可用于交互评估，但不能写入当前训练 manifest。
