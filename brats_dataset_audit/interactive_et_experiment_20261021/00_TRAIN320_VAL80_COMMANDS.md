# 可选路线：训练自己的纠错器，train320 → val80 → LLM

如果使用已经下载的 nnInteractive 和 Qwen，先执行 [03_PRETRAINED_READY_TO_RUN.md](03_PRETRAINED_READY_TO_RUN.md)，无需先跑本文件的训练步骤。本文件保留给后续训练自定义纠错器使用。

以下使用完整 320 例训练和 80 例验证，不要求先做 train32/val8。依赖环境由用户配置；本文件只给代码执行顺序。所有长任务由用户启动。

| 数据 | 当前用途 |
|---|---|
| train320 | 冻结 LegacyV2 导出概率；使用原训练 GT 模拟提示；更新纠错器 |
| val80 | 冻结 LegacyV2 导出概率；独立评价纠错器与 LLM；不更新参数 |
| test100 | 本阶段不使用；方案固定后另做最终交互测试 |

原 LegacyV2 主干和五个专家不重训。生成概率是推理，不是再次训练。当前先做完整四模态组合，不是 400×15 组合。

## 1. 原训练环境中设置路径

在已经能够正常运行原 nnUNet 的环境执行。后续切换到 LLM 环境时，重新设置这些变量与 PYTHONPATH。

~~~bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results

RUN=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021
BASE=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres
SPLIT=/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json
GT=/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTr
~~~

train320/val80 两个清单已与 splits_final.json 的 fold 0 严格核对。它们的 MRI 都在 imagesTr，但病例归属由 splits_final.json 区分；val 的 GT 也在 labelsTr，这不意味着 val 可以用于优化。

## 2. 导出 train320 概率

~~~bash
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/predict_generalist_missing_modalities.py \
  --manifest "$RUN/manifests/train320_full.json" \
  --model-folder "$BASE" --checkpoint checkpoint_best.pth --fold 0 \
  --output "$RUN/predictions/train320" \
  --device cuda --save-probabilities
~~~

## 3. 导出 val80 概率

上一条完成后执行；两条都使用同一 best checkpoint 和默认 TTA：

~~~bash
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/predict_generalist_missing_modalities.py \
  --manifest "$RUN/manifests/val80_full.json" \
  --model-folder "$BASE" --checkpoint checkpoint_best.pth --fold 0 \
  --output "$RUN/predictions/val80" \
  --device cuda --save-probabilities
~~~

两条导出命令要求新目录或空目录。中断后不会自动跳过已完成病例；不要直接向非空目录重跑或随意删除原结果。现有旧 validation_15m 不代替本次输入，因为其来源是 epoch 299 且没有保存概率。

## 4. 准备 train320 / val80 交互 NPZ

~~~bash
python "$RUN/prepare_group.py" --group train320 --execute
python "$RUN/prepare_group.py" --group val80 --execute
~~~

train320 会加入训练 GT，val80 不把 GT 装入纠错器输入。GT 留在外部用于后续验证和模拟用户点击。

核对文件是否齐全：

~~~bash
python - <<'PY'
import json
from pathlib import Path
root = Path("/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021")
for group in ("train320", "val80"):
    cases = json.loads((root / "manifests" / (group + "_full.json")).read_text())["cases"]
    for folder in ("predictions", "prepared"):
        missing = [c["case_id"] for c in cases
                   if not (root / folder / group / (c["case_id"] + ".npz")).is_file()]
        print(group, folder, "expected", len(cases), "missing", len(missing))
        assert not missing, missing[:5]
PY
~~~

## 5. 只训练纠错器

~~~bash
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/interactive/train_corrector.py \
  --manifest "$RUN/manifests/corrector_train320.json" \
  --splits-file "$SPLIT" --fold 0 \
  --steps 10000 --rounds-per-case 3 --roi-size 64 64 64 \
  --features 16 32 64 --learning-rate 0.001 --seed 0 \
  --device cuda:0 \
  --output "$RUN/checkpoints/corrector_train320_s0_10k.pth"
~~~

10000 是初始优化步数预算，不是 epoch，也不是已验证的最佳训练长度。该脚本仅在结束时保存，不自动做验证或挑 best。训练随机选择 WT/TC/ET 中的错误目标，验证入口下面只测试 ET；不要把它称为已经实现了 ET 专项采样。

不用 nnUNetv2_train，不会更新 LegacyV2。纠错器初始预测来自主干见过的原训练病例；这是当前直接可用的方案，不声称这些预测是 out-of-fold。

## 6. 自动验证 val80 的 ET 正负点效果

新入口 validate_corrector.py 复用现有 CorrectionSession、simulate_error_click 和 score_case。它先模拟最多 5 次用户点击，按预算保存 0/1/3/5 次结果，不创建优化器：

~~~bash
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/interactive/validate_corrector.py \
  --manifest "$RUN/manifests/val80_full.json" \
  --prepared "$RUN/prepared/val80" --gt "$GT" \
  --splits-file "$SPLIT" --fold 0 \
  --corrector-checkpoint "$RUN/checkpoints/corrector_train320_s0_10k.pth" \
  --click-budgets 1 3 5 --roi-size 64 64 64 --seed 0 \
  --controller rule --device cuda:0 \
  --output "$RUN/validation/val80_rule_10k"
~~~

**这是 GT 模拟的 oracle 用户交互评估。** GT 只用于模拟提示及最终打分，不进入纠错器或 LLM，也不用于参数更新。不是 LLM 自主发现错误的实验。完全没有 ET 错误的病例不强行加点，报告实际点击数；全部 80 例仍保留在汇总中。

查看：

- validation/val80_rule_10k/summary.csv：各点击预算下的 WT/TC/ET/ED/NCR Dice、配对提升、退步例数、FP/FN、HD95。
- per_case_metrics.csv：逐例指标。
- cases/病例ID/clicks_00.nii.gz、clicks_01.nii.gz、clicks_03.nii.gz、clicks_05.nii.gz。
- cases/病例ID/rounds.json：硬约束前后的提示满足率。
- cases/病例ID/prompt_sequence.json：完整点序列和文字。
- cases/病例ID/interactions_01.json 等：可直接交给现有 correct_case.py。

## 7. 加入 Qwen，在 val80 重放同一组提示

切换到你配置好 Transformers 和 Qwen 权重的环境，重新运行第 1 节路径设置。已下载权重目录为 /data02/chujingyi/model/Qwen2.5-7B-Instruct：

~~~bash
CUDA_VISIBLE_DEVICES=2,3 python scripts/brats2021_audit_v2/interactive/validate_corrector.py \
  --manifest "$RUN/manifests/val80_full.json" \
  --prepared "$RUN/prepared/val80" --gt "$GT" \
  --splits-file "$SPLIT" --fold 0 \
  --corrector-checkpoint "$RUN/checkpoints/corrector_train320_s0_10k.pth" \
  --click-budgets 1 3 5 --roi-size 64 64 64 --seed 0 \
  --controller qwen-text \
  --llm-path /data02/chujingyi/model/Qwen2.5-7B-Instruct \
  --device cuda:0 --llm-device cuda:1 \
  --replay-dir "$RUN/validation/val80_rule_10k" \
  --output "$RUN/validation/val80_qwen_fixed_prompts_10k"
~~~

这里 cuda:0/1 对应物理 GPU 2/3，按你的空闲卡修改。该入口一次加载 Qwen，重复用于所有病例。重放读取原规则组的点和文字，不会根据 Qwen 修正结果重新用 GT 选择更有利的点；GT 在这一步只用于评分。初始 NPZ 哈希和提示预算也会核对。

语言解析拒绝/失败会报错并保留 status=running，而不会静默退回规则、丢弃失败病例后宣称全部成功。请以 manifest.status=complete 判断整组完成。

两个环境的 PyTorch 版本不同可能产生数值差异；严格比较时，在 LLM 环境将同一命令改成 --controller rule、去掉 --llm-path/--llm-device，并保留 --replay-dir，另存一个规则对照目录。

对于这里模板化的指令，Qwen 若产生相同动作，分割应基本一致。这一步是语言接口一致性检查，不足以证明 LLM 优于规则或能自主找 ET 错误。真实语言效果需要额外指令变体和人工交互测试。

## 8. 单个病例、真实人工点击与 nnInteractive

先直接复用验证入口保存的一次点击文件，运行单病例修正：

~~~bash
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/interactive/correct_case.py \
  --case "$RUN/prepared/val80/BraTS2021_00380.npz" \
  --interactions "$RUN/validation/val80_rule_10k/cases/BraTS2021_00380/interactions_01.json" \
  --corrector-checkpoint "$RUN/checkpoints/corrector_train320_s0_10k.pth" \
  --controller rule --device cuda:0 \
  --output "$RUN/manual_checks/00380_replay_one_click"
~~~

若这例已完全正确，自动提示文件 commands 为空，选另一例有实际提示的病例，不要捏造一个错误点。

实际人工交互时，复制上述交互 JSON 到新文件，使用查看器中的真实 native voxel 坐标替换 points/rois，修改 text 和正负极性，并把 prompt_source 标成真实人工来源。然后将 --interactions 换成这个新文件；其它输入保持不变。不要将屏幕像素直接填为体素坐标。

若要使用官方 nnInteractive 做单通道对照，将 --corrector-checkpoint 替换为：

~~~text
--nninteractive-model /data02/chujingyi/model/nnInteractive/nnInteractive_v1.0
--nninteractive-modality 1
~~~

1 为 T1ce，须实际可用。它是独立可选后端，本项目纠错器＋Qwen 流程不依赖 nnInteractive。若要给单病例加入 Qwen，使用 --controller qwen-text、--llm-path 和 --llm-device；文字指令才会调用 LLM，显式 action 会绕过它。

原测试集 100 例不出现在以上训练或验证命令中。等训练预算、ROI、交互策略确定后，另行执行最终 test100 交互评估。
