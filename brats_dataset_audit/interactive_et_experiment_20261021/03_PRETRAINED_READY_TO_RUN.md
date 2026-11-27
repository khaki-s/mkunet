# 已下载 nnInteractive + Qwen：可直接执行的教程

本教程按 2026-10-21 实际目录编写。当前优先采用这个流程；前面的 train320 自定义纠错器教程是另一条可选训练路线，不是使用官方预训练模型的前置步骤。

## 1. 先明确 320 / 80 / 100 各做什么

| 数据 | 冻结官方 nnInteractive + Qwen 路线（本教程） | 如果以后训练自己的纠错器 |
|---|---|---|
| train320 | 此次无需再次导出或训练；你的 LegacyV2 已经在它上面训练过 | 用这里的图像与 GT 更新参数 |
| val80 | 检查流程、比较提示策略、确定 ROI 与提示预算；不更新参数 | 验证 train320 训练的模型、选择 checkpoint/配置；不反向传播 |
| test100 | 设置确定后，用冻结模型报告最终交互表现 | 同样只用于最终评估，不用于优化 |

“调优”要分清两件事：梯度更新用 train；选训练轮数、ROI、提示策略等设置用 val；最终成绩用 test。**test100 可以做交互推理和评分，不是永远不能用；不能拿它的结果反复挑设置，或用它的标签训练网络。**

参考官方做法：

- nnU-Net 通过 splits_final.json 明确 train/val 病例列表。[官方文档](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/manual_data_splits.md)
- nnInteractive 论文分别描述模型训练和 held-out 测试，交互测试中使用模拟提示。使用作者预训练 checkpoint 做推理，不要求你先在自己的训练集再次训练。[论文 §3、§4](https://arxiv.org/html/2503.08373v1)
- RaMA 作者仓库的伪标签生成命令使用目标域 split=train，随后进行 finetune/self-training；那是参数适配路线，和本教程的冻结模型交互推理不同。[作者仓库](https://github.com/TianyuZhang-hdu/RaMA)

## 2. 实际用到的权重

已检查配置、Qwen 权重索引引用的四个分片均存在，以及 nnInteractive checkpoint 文件存在；未声称已经完成真实模型载入或病例质量验证。

~~~text
/data02/chujingyi/model/Qwen2.5-7B-Instruct/
    config.json
    tokenizer_config.json
    model.safetensors.index.json
    model-00001-of-00004.safetensors ... model-00004-of-00004.safetensors

/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0/
    dataset.json
    plans.json
    fold_0/checkpoint_final.pth
~~~

**不用训练 train_corrector.py，不用先得到 corrector_train320_s0_10k.pth，也不用重新 nnUNetv2_train。**

当前流水线是：

~~~text
MRI四模态 → 冻结 LegacyV2 → 初始 WT/TC/ET
                                    ↓
可用T1ce + 初始ET + 正点/负点 → 官方 nnInteractive → 局部ET修正
                                    ↑
文字 → 冻结 Qwen → include / exclude 操作
~~~

下载的 Qwen 是文本模型，不会读取 MRI 自行找错。这里 Qwen 解析文字和已注册的点/ROI。纠错视觉后端只选 T1ce，一个二值 ET 目标；起始 LegacyV2 仍使用四模态。

## 3. 运行前检查

激活你配置好依赖的环境。脚本使用当前环境的 python，并自动设置本项目 PYTHONPATH 和 nnUNet 路径；不安装、不下载、不训练。

~~~bash
FLOW=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/run_pretrained_interaction.sh
bash "$FLOW" check
~~~

检查会导入 torch、Transformers、官方 nnInteractive 类，验证本地模型文件与 API。它不会载入大模型权重或启动推理。如果提示 ImportError，先在当前环境补齐相应依赖，再继续。每个新终端重新设置 FLOW。

下面命令均为前台运行，等当前命令成功结束后再执行下一条。

## 4. 先只处理 val80

### 4.1 导出已有 LegacyV2 的 val80 概率

~~~bash
CUDA_VISIBLE_DEVICES=2 bash "$FLOW" predict-val
~~~

调用现有 predict_generalist_missing_modalities.py，固定 checkpoint_best.pth、fold 0、TTA，并保存概率。输出：

~~~text
/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/predictions/val80/
~~~

它只做 80 例完整四模态推理，不做 15 组合，不更新模型。若之前已按本目录同名清单完整导出且 manifest.status=complete，直接使用现有结果，不重复向非空目录运行。

### 4.2 准备交互输入

~~~bash
bash "$FLOW" prepare-val
~~~

调用 prepare_group.py → prepare_case.py，将 MRI、初始概率和原始坐标绑定为：

~~~text
/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/prepared/val80/病例ID.npz
~~~

val80 NPZ 不包含训练 GT。未标注区域不会当成背景。若已完整准备同一批文件，跳过此步；脚本拒绝覆盖文件。

### 4.3 官方 nnInteractive：模拟 ET 正负点，评估 val80

~~~bash
CUDA_VISIBLE_DEVICES=2 bash "$FLOW" points-val
~~~

调用扩展后的 validate_corrector.py：

- 从初始 ET 开始，在 FN 内模拟正点、FP 内模拟负点；
- 调用官方 nnInteractiveInferenceSession，加载你下载的权重；
- 每个病例最多 5 次点击，保存 0/1/3/5 次结果；
- 不训练任何网络；GT 仅用于模拟用户点击及评分；
- 缺少 ET 错误的病例保留零点击，不制造错误；
- 记录 WT/TC 是否退步，以及点击硬约束前后的满足率。

输出目录：

~~~text
.../interactive_et_experiment_20261021/pretrained/val80_nninteractive_points/
    manifest.json
    summary.csv
    summary.json
    per_case_metrics.csv
    cases/病例ID/
        clicks_00.nii.gz
        clicks_01.nii.gz
        clicks_03.nii.gz
        clicks_05.nii.gz
        prompt_sequence.json
        interactions_01.json
        rounds.json
~~~

这是模拟用户已知道错误位置的 oracle 交互实验，不能写成“模型自动发现并修复错误”，也不能与无提示自动分割混为同一任务。

### 4.4 接入 Qwen，重放完全相同的点击与文字

~~~bash
CUDA_VISIBLE_DEVICES=2,3 bash "$FLOW" llm-val
~~~

物理 GPU 2 用于 nnInteractive，物理 GPU 3 用于 Qwen；可以修改为你的空闲卡。整个进程只载入一次 Qwen。单卡放不下两个模型时，可在足够系统内存下用以下慢速方案：

~~~bash
CUDA_VISIBLE_DEVICES=2 BRATS_LLM_DEVICE=cpu bash "$FLOW" llm-val
~~~

两条 llm-val 命令择一执行，不能向同一输出目录重复运行。

Qwen 读取固定文字、目标、已注册点，不读取 GT。重放点来自上一组已保存记录，不重新根据 Qwen 输出挑点。输出：

~~~text
.../interactive_et_experiment_20261021/pretrained/val80_nninteractive_qwen/
~~~

相同动作应得到相同或数值容差内相同的分割。这一对照首先检查语言接口正确性。要证明更复杂的语言收益，需要单独的真实指令与人工点击评估。

## 5. 看结果，再决定是否换设置

~~~bash
python - <<'PY'
import csv
from pathlib import Path
root = Path("/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/pretrained")
for group in ("val80_nninteractive_points", "val80_nninteractive_qwen"):
    print(group)
    with (root / group / "summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["region"] == "ET":
                print("clicks=", row["click_budget"], "Dice=", row["mean_dice"],
                      "delta=", row["mean_paired_delta"], "worse=", row["n_worse"],
                      "FP=", row["mean_fp_mm3"], "FN=", row["mean_fn_mm3"])
PY
~~~

同时查看 WT/TC 的 mean_paired_delta、ET 的 n_worse、极小 ET 的逐例结果。先在 val80 决定设置，固定后再执行下一节。

包装脚本默认 T1ce、64³ ROI、1/3/5 次点击、seed=0。这些是起始设置，不保证最优。另一个设置必须用新输出目录，不能覆盖现有实验；可以直接调用 Python 入口并指定参数。本文的局部裁剪、初始 mask 合并和层级约束属于项目适配，不声称完整复现作者的原始 benchmark。

## 6. 方案固定以后，用 test100 做最终评估

这一步是应该做的最终测试，不用于训练或选参数。先确认 val80 的两组 manifest.status 都为 complete。

~~~bash
CUDA_VISIBLE_DEVICES=2 bash "$FLOW" predict-test
bash "$FLOW" prepare-test
CUDA_VISIBLE_DEVICES=2 bash "$FLOW" points-test
CUDA_VISIBLE_DEVICES=2,3 bash "$FLOW" llm-test
~~~

脚本将自动：

1. 使用 test100_full.json，对 imagesTs 做冻结 LegacyV2 推理，保存初始概率。
2. 将 NPZ 标成 split=test。
3. 从 labelsTs 读取标签，仅用于模拟用户提示与评分。
4. 检查 test 病例不在原 train320/val80 中。
5. 检查交互后端权重、ROI、点击预算、seed、controller 和 LLM 路径与已完成的验证协议相同。

输出：

~~~text
.../pretrained/test100_nninteractive_points/summary.csv
.../pretrained/test100_nninteractive_qwen/summary.csv
~~~

这是你这个 500 例划分上的最终交互评价。使用 test GT 生成模拟点击时，要明确报告 oracle 用户模拟；若改成人工点击，就记录真实人工提示预算。二者都不能使用整张 GT 作为模型输入，不能做梯度更新。

## 7. 真正人工点击一个病例

当前是命令行/JSON 后端，没有接好的 GUI。先打开 val80 的 MRI、clicks_00.nii.gz 和交互后的结果；复制该病例 interactions_01.json 为一个新文件。按真实 native voxel 坐标修改 points、rois、text、正负极性，并把 prompt_source 改成人工来源。

以已生成的模拟点击文件做一次单例重放，可直接执行：

~~~bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
RUN=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021
CUDA_VISIBLE_DEVICES=2,3 python scripts/brats2021_audit_v2/interactive/correct_case.py \
  --case "$RUN/prepared/val80/BraTS2021_00380.npz" \
  --interactions "$RUN/pretrained/val80_nninteractive_points/cases/BraTS2021_00380/interactions_01.json" \
  --nninteractive-model /data02/chujingyi/model/nnInteractive/nnInteractive_v1.0 \
  --nninteractive-modality 1 \
  --controller qwen-text \
  --llm-path /data02/chujingyi/model/Qwen2.5-7B-Instruct \
  --device cuda:0 --llm-device cuda:1 \
  --output "$RUN/pretrained/manual_00380_replay"
~~~

真实交互时，将 --interactions 换成人工修改后的文件。若该病例没有 ET 错误，模拟文件 commands 为空，应换一例有实际点击的病例。再次补点/撤回的方法沿用 01_RUNBOOK.md 的会话说明。

## 8. 公平性与结果表述

**公开预训练数据重叠尚未排除。** nnInteractive 论文训练表 A1 包含 BraTS24（1251 例），并引用 BraTS2021 等来源；还明确讨论了 BraTS 的训练标签组合。目前未拿到与你这 500 例对应的官方训练病例名单逐例查重，因此不能把本项目 test100 直接称为“对 nnInteractive 完全未见”。[论文训练数据表与标签说明](https://arxiv.org/html/2503.08373v1#A3)

可以先做流程和交互效率研究，并如实标明外部预训练；若要声称严格跨病例泛化或与只用 train320 的模型公平比较，需要进一步核对预训练重叠，或增加确认未重叠的数据/不使用重叠预训练权重的对照。当前不能断言全部 100 例都重叠，也不能断言都没有重叠。

此外，过去已经反复观察过 test100 的自动分割结果；新实验应记录这一历史并避免继续根据 test 选设置，不把它描述为从未查看过的全新盲测集。

若后续要让未点击新病例的自动分割也提高，再考虑使用 train320 的人工/模拟反馈训练自己的纠错器，或另做主干适配。仅运行本教程，不会改变 LegacyV2 的自动预测能力。
