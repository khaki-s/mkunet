# LegacyV2 的交互模块：本次修改与运行

## 1. 先选清楚研究目标

| 目标 | 训练阶段 | 测试阶段 |
|---|---|---|
| 使用已下载官方权重修正当前病例 | LegacyV2、nnInteractive、Qwen均冻结，无新训练 | 人工点/切片框＋可选文字；或明确报告GT模拟点击 |
| 训练自己的ET纠错器 | train320 GT生成误差点、多轮训练纠错器；Qwen保持冻结 | 仍需点提示/位置，val80选设置后test100评价 |
| 让未来病例无需提示也提高 | 在train320内训练视觉提示模型，或用审核反馈更新主干/adapter | 自动推理，不读GT；这是下一项独立实现 |
| 图像＋文字直接输出mask | 另训MLLM到分割解码器的对齐模块 | 可以只给文字而不人工点框；非当前纯文本Qwen控制接口 |

以上第三、四行是后续路线，未在本次实现。当前两阶段里的修正后端也读MRI，不是仅对二值mask做形态学修改。Qwen主要理解指令，具体边界由视觉模型决定。

## 2. 本次实际完成的交互改动

1. **文字＋真实框贯通**：RuleController与LLMController接受显式 `box_prompt` 和 `box_id`；LLM不能发明坐标、换框、换ROI或偷偷取消框。
2. **二维提示框与三维修改范围分离**：新增 `BoxPrompt` 和 `session.register_box`；框是某切片上厚度1的区域，编辑ROI仍可为64³。输入通道20只编码真实框内部。
3. **官方v1兼容性检查**：`NNInteractiveBackend` 在调用官方engine之前拒绝没有已注册框ID的旧整ROI框；不支持bbox3d时拒绝三维厚框。空间坐标转换为ROI局部坐标再调用作者API。
4. **多轮回放**：`correct_case.py` 保存boxes及动作的box_id，继续/撤回不会丢失提示对象。
5. **ET训练对齐**：自定义 `train_corrector.py` 增加 `--targets ET`。默认仍是WT/TC/ET，旧命令行为保留。
6. **显式残差范围**：新纠错器可指定 `--max-delta`，恢复训练则必须使用checkpoint自带配置。默认8保持不变。若旧logit绝对值大于8，单次有界残差无法翻转它；prepare阶段截断概率产生的logit约±11.51，因此可在val对照16，但不是论文推荐值或保证有效的值。

没有新增未经验证的LLM损失，也没有把LLM评分或框内所有体素当作GT。自定义训练脚本当前**只生成误差点**；框接口已打通不等于自定义网络已经学会用框。现阶段框实验使用作者已经训练过相应提示的nnInteractive后端。

## 3. 沿用官方权重的点实验

不需要重新训练LegacyV2，也不依赖新FullSize类。可继续原分步教程：

```bash
FLOW=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/run_pretrained_interaction.sh
bash "$FLOW" check
CUDA_VISIBLE_DEVICES=2 bash "$FLOW" predict-val
bash "$FLOW" prepare-val
CUDA_VISIBLE_DEVICES=2 bash "$FLOW" points-val
CUDA_VISIBLE_DEVICES=2,3 bash "$FLOW" llm-val
```

已经完整生成过的同名阶段不要重复向非空目录运行。完整路径与test100执行见[既有教程](../interactive_et_experiment_20261021/03_PRETRAINED_READY_TO_RUN.md)。自动评价仍是点提示0/1/3/5轮；本次未将框与点混为同一个点击预算。

## 4. 真实文字＋切片框的数据格式

以下是**坐标格式示例，不是已经定位好的真实错分**。人工根据当前病例修改这些native voxel坐标；stop为不包含的上界。`z=70:71` 表示一张切片，三维ROI仍覆盖上下文。

```json
{
  "rois": {"edit_1": {"start": [60, 60, 40], "stop": [124, 124, 104]}},
  "points": [],
  "boxes": [{"box_id": "slice_box_1", "start": [78, 80, 70],
             "stop": [98, 102, 71], "target": "ET", "positive": false}],
  "commands": [{"text": "框内ET分多了，保留周围水肿", "target": "ET",
                "roi_id": "edit_1", "point_ids": [],
                "box_prompt": true, "box_id": "slice_box_1"}]
}
```

将真实人工编辑文件保存为下面的 `human_00380.json`，确保它对应当前病例。之后可执行（这一步不生成虚构的人为标注文件）：

```bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
RUN=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021
REVIEW=/data02/chujingyi/brats_dataset_audit/legacy_generalist_interaction_20261026
CUDA_VISIBLE_DEVICES=2,3 python scripts/brats2021_audit_v2/interactive/correct_case.py \
  --case "$RUN/prepared/val80/BraTS2021_00380.npz" \
  --interactions "$REVIEW/human_00380.json" \
  --nninteractive-model /data02/chujingyi/model/nnInteractive/nnInteractive_v1.0 \
  --nninteractive-modality 1 \
  --controller qwen-text --llm-path /data02/chujingyi/model/Qwen2.5-7B-Instruct \
  --device cuda:0 --llm-device cuda:1 --output "$REVIEW/manual_00380_box_run1"
```

只用规则控制器时，将controller改为rule并省去llm参数。同一份空间标注和指令可比较规则/LLM，但两次使用不同输出目录。模型修正的是当前ET；负ET不等同于背景。框没有稠密真值含义；仅框的反馈不能作为有完整GT的训练样本。

## 5. 可选：训练只针对ET的本项目纠错器

这不是调用nnInteractive的前置条件，也不是nnInteractive官方微调脚本。先按[320训练输入准备命令](../interactive_et_experiment_20261021/00_TRAIN320_VAL80_COMMANDS.md)导出并准备train320，再运行：

```bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
RUN=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021
REVIEW=/data02/chujingyi/brats_dataset_audit/legacy_generalist_interaction_20261026
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/interactive/train_corrector.py \
  --manifest "$RUN/manifests/corrector_train320.json" \
  --splits-file /data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json \
  --fold 0 --targets ET --max-delta 16 --steps 10000 --rounds-per-case 3 \
  --roi-size 64 64 64 --device cuda \
  --output "$REVIEW/corrector_et_train320_s0_delta16_10k.pth"
```

10000步及delta16是待验证的起始配置，不是已经选择好的最优设置。整个训练只更新纠错器，语言模型不参与loss；不需要逐例人工编写文字。当前模拟点遵循从当前FP/FN误差内取点的范式，三维版本是本项目适配；不是完整复制SAM2或nnInteractive训练。

训练后val命令：

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/interactive/validate_corrector.py \
  --manifest "$RUN/manifests/val80_full.json" --prepared "$RUN/prepared/val80" \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTr \
  --splits-file /data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json \
  --fold 0 --corrector-checkpoint "$REVIEW/corrector_et_train320_s0_delta16_10k.pth" \
  --click-budgets 1 3 5 --roi-size 64 64 64 --device cuda \
  --output "$REVIEW/val80_corrector_et_delta16_10k"
```

同数据自训练主干的训练集预测可能过于容易；有需要可在train320内部生成out-of-fold初始概率，不能改用val或test GT补纠错器训练。严格实验还需在同等提示预算和初始概率下比较外部预训练后端与自训后端，并注明外部模型可能的BraTS预训练重叠。

## 6. 核查边界

已检查新类15组合CPU前/反向、独立初始化、checkpoint/predictor，以及交互核心15项、提示控制器10项、ET训练优化/重载和val/test协议回归。没有真实Qwen生成、官方nnInteractive GPU推理或患者训练；不能用这些接口测试代替质量实验。
