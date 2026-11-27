# ET 交互实验：证据、消融和文献对应关系

## 1. 当前结果应该怎样理解

核对的是以下模型，而不是 LegacyLocal 或新 FeatureComm：

**nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0**

test100_15_modalities 的 manifest 为 complete、100 例、15 个组合，使用 checkpoint_best.pth。mask_code=15 的实际汇总：

| 数据 | WT Dice | TC Dice | ET Dice |
|---|---:|---:|---:|
| test100，四模态，best checkpoint | 0.923273 | 0.933242 | 0.891102 |

来源：[summary_by_mask.csv](/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities/summary_by_mask.csv)。

这是已有自动预测的绝对分数；本次没有重新比较其它模型，不能从这三个数字直接宣称 WT 相对某对照提升了多少。

下面仅用旧 validation_15m 的四模态结果选调试病例。它的来源是 stage_epoch=299，不能当作 best checkpoint 的配对基线；新实验须重算共同起点。

| 验证病例 | 旧 ET Dice | GT ET mm³ | FP mm³ | FN mm³ | 首先检查什么 |
|---|---:|---:|---:|---:|---|
| BraTS2021_00380 | 0.0514 | 984 | 2 | 958 | 小 ET 主要漏分，正点能否扩散恢复 |
| BraTS2021_00043 | 0.4735 | 11259 | 57 | 7749 | 较大 ET 也有漏分，不能把所有问题归因于体积小 |
| BraTS2021_00061 | 0.7972 | 5569 | 2537 | 197 | 过分割为主，负点删除多余 ET |
| BraTS2021_00054 | 0.7991 | 55839 | 10666 | 11583 | FN/FP 混合，分开 ROI 分轮修正 |
| BraTS2021_00668 | 0.8902 | 159 | 28 | 9 | 极小 ET，但已有较好结果，检查交互是否造成退步 |

完整 8 例见 [validation_et_pilot.csv](validation_et_pilot.csv)。它们是有目的选择的调试样本，不代表验证集总体。00380 在旧结果中预测 ET 仅 28 mm³，其中 TP=26 mm³；因此单纯调低置信阈值和真正学会局部边界需要区分。

小区域 Dice 对少量 FP/FN 敏感，但“区域小”本身不是所有 ET 低分的充分解释。先区分漏分、过分割、NCR/ET 混淆和边界误差，再决定点的极性。

## 2. 四个核心对照

| 编号 | 方法 | 新训练 | 验证的问题 |
|---|---|---|---|
| A | 冻结 LegacyV2，无提示 | 无 | 自动预测起点 |
| B | 相同起点＋点提示＋官方 nnInteractive（指定一个可用通道） | 无 | 通用预训练交互模型的外部参考 |
| C | 相同起点＋点提示＋本项目四模态纠错器＋规则/显式动作 | 只训练纠错器 | 四模态局部纠错是否有效 |
| D | 相同起点＋相同纠错器＋文字与相同点＋Qwen | 与 C 共用同一权重 | LLM 是否正确理解指令、组织动作 |

B 与 C 的视觉输入数量不同，必须注明；不能将其差值全部归因为模型结构。需要进一步公平对照时，再增加 C 的单模态版本。

对 C/D 做两层实验：

1. **控制变量检查**：固定点、ROI、目标操作，解析结果相同则分割应一致。它主要验证 LLM 没有错误改变语义。
2. **真实语言任务**：同一套有歧义程度分层的指令，测目标类别/正负/替换语义/ROI 选择准确率和最终分割。当前接口已显式给出 ROI 与目标，减少了 LLM 决策空间，不能把它包装成自动寻找 MRI 错误的视觉 agent。

如果换成 Qwen 后得到的动作完全一样，Dice 不提高是合理结果。文字控制的价值首先是意图表达与操作可靠性，边界质量来自纠错器及可用 MRI。

## 3. 交互协议和评价

- 初始 checkpoint、TTA、概率阈值、病例、可用模态、ROI 尺寸和最大点击数保持一致。
- 分别记录 0、1、3、5 次点击后的结果；一轮多点时按实际点数计预算，不能只比较轮数。
- 固定点重放用于隔离组件效果；多轮自适应点击则各方法按同一个错误选点策略、同一预算重新选点，两类结果分开报告。
- 训练用 GT 模拟点击；验证/测试可用 GT 模拟作为 oracle 交互基准，但不把 GT 输入纠错器或 LLM，也不更新参数。必须标明“模拟用户已知道错误”，不能宣称是 LLM 自主发现错误。
- test100 不用于纠错器训练或设置选择；用 val80 定 ROI、训练预算和后处理，最后固定配置测 test100。
- 先完成四模态交互。扩展 15 组合时每个组合独立生成主干初始概率；训练或推理缺失组合不能保留完整模态初始概率。

建议指标：

| 指标 | 目的 |
|---|---|
| ET Dice@0/1/3/5、配对 ΔDice | 交互增益 |
| ET FN/FP mm³、病灶检出与假阳性个数 | 区分补漏和删多 |
| HD95 与空预测失败数 | 不掩盖完全漏分；空表面不硬填 0 |
| WT/TC ΔDice、ET 退步病例比例 | 检查保护已有好结果 |
| 硬约束前/后提示满足率 | 区分网络理解提示与强制点击 |
| ROI 外 logits 改变量、撤回一致性 | 检查修正范围与会话状态 |
| 每次交互推理时间、LLM 时间、峰值显存 | 计算成本 |
| JSON 有效率、动作语义正确率、被拒绝/需澄清比例 | 语言控制质量 |

ET 按 GT 总体积预先分层，例如 0、(0,1 mL]、(1,5 mL]、>5 mL，分别报告样本数；也可增加连通病灶层面的分层，但要预先固定。旧 val80 中 ≤1 mL 且非空的 ET 仅有 2 例，不宜仅凭该层均值做稳健结论。GT 与预测均空的 Dice、HD95 沿用已有评估约定，不因方法而换规则。

每例初始与修正后调用同一个已有评价函数，可直接运行：

~~~bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
/database2/chujingyi_env/lightmunet/bin/python - <<'PY'
from pathlib import Path
import json
from nnunetv2.utilities.brats2021_audit_v2.agent_evaluate import score_case
run = Path("/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021")
case = "BraTS2021_00380"
gt = Path("/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTr") / (case + ".nii.gz")
paths = {
    "before": run / "predictions/val8" / (case + ".nii.gz"),
    "after_rule": run / "corrections/00380_rule_round1/corrected_internal_labels.nii.gz",
}
report = {name: score_case(gt, path, case, 15) for name, path in paths.items()}
for name, rows in report.items():
    print(name)
    for row in rows:
        if row["region"] in ("WT", "TC", "ET"):
            print(row)
output = run / "corrections/00380_rule_round1/paired_metrics.json"
with output.open("x") as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
PY
~~~

现已补充独立 validate_corrector.py，可自动组织 val80 的模拟点击、逐例指标与汇总，并固定提示重放比较 Qwen，命令见 [完整执行顺序](00_TRAIN320_VAL80_COMMANDS.md)。原 evaluate_15_modalities.py 仍是自动预测评估入口，不会自动添加点击或调用 Qwen。不要把那份自动结果当成交互结果。

## 4. 当前纠错器针对 ET 的两个真实限制

### 4.1 还没有 ET 定向训练

当前训练随机选择 WT/TC/ET 中有误差的目标；同一 ROI 的 BCE 按已知体素均值计算。小 ET 正例可能远少于背景，且错误分布来自主干见过的训练病例。这些都可能让纠错器更容易学习抑制假阳性，而不擅长恢复小漏灶。

后续可独立比较：ET 目标采样加权、小 ET/FN 病例分层采样、ROI 尺度、正负错误平衡，以及 out-of-fold 初始预测。前几个不要求重训主干；严格的 out-of-fold 预测需要另建相应基模型，不能把现有训练内预测称为 OOF。

### 4.2 单次残差上限会限制高置信度错误翻转

现有 model.py 定义：

$$
\Delta z=8\tanh(r/8),\qquad
z_{t+1}=z_t+g\,\Delta z,\quad 0\le g\le1.
$$

prepare_case.py 将概率裁剪至 [10⁻⁵,1−10⁻⁵]；初始 logit 的绝对值可达约 11.51。若漏分位置 z=-11.51，即使 g=1，单次最大 +8 后仍约 -3.51，依然无法越过零阈值。高置信 FP 同理。点击位置的硬约束可以翻转它，附近未点击区域则仍受该上限约束；多轮累积可能改变这一情况。

因此，试跑时如果看到“点满足了，但附近漏灶没有恢复”，应同时检查：

1. 该处初始 ET logit 是否已经低于 -8；
2. 该处是否接近 ROI 的低权重过渡边缘；
3. 单轮增量是否饱和；
4. ET 正例是否得到足够采样。

这不应直接归因于 LLM 能力。下一版可以消融可配置残差上限或有门控的局部重预测，并检查 WT/TC 与 ROI 外一致性；**本次只是给出实验与限制说明，没有修改该结构或增加不存在的 CLI 参数。**

## 5. 附件中优先参考哪些论文

本节核对与本次实验直接相关的方法；未将附件全部 30 条当作已核验事实，也不将自然图像或视频成绩外推为 BraTS 成绩。

| 工作 | 核对来源与代码 | 对本项目可借鉴部分 | 当前是否已复现 |
|---|---|---|---|
| F-LMM，CVPR 2025 | [论文](https://arxiv.org/abs/2406.05821)、[作者代码](https://github.com/wusize/F-LMM) | 冻结语言模型、训练小型分割模块；后续可研究注意力到空间提示的映射 | 未复现其 attention-to-mask；当前只是采用分阶段训练思想 |
| CoT-RVS，ICLR 2026 | [官方会议论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6043ce65e460db0d2fce27232e58c22a-Abstract-Conference.html) | 语言/视觉推理与现成分割工具分工；其任务是视频中的目标与关键帧推理 | 未复现其视频框架；当前只做受约束文字操作 |
| CoPRS，ICLR 2026 | [作者代码与模型说明](https://github.com/ZhenyuLU-Heliodore/CoPRS) | concentration token 查询图像特征产生空间先验，再由轻量 decoder 细化；适合未来研究真正文本到区域的对齐 | 未实现；其 policy 和分割模块联合训练，不能仅下载 Qwen 就获得 |
| nnInteractive | [官方代码](https://github.com/MIC-DKFZ/nnInteractive)、[官方权重](https://huggingface.co/MIC-DKFZ/nnInteractive) | 直接调用已训练的 3D 提示分割推理类作为对照 | 已写适配器，尚未在本机用真实下载权重验收质量 |
| Qwen2.5 / Qwen2.5-VL | [文本权重](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)、[视觉语言权重](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | 使用官方 Transformers 类完成本地文字/可选切片图输入 | 已有接口，未下载与验证真实生成 |

**附件需纠正的一点：F-LMM 不是“整个系统完全无训练”。** 它冻结 LMM，用可训练 CNN 将注意力转成 mask logits，并有 SAM-based refinement。作者仓库明确提供训练命令及训练后 checkpoint。第一作者为 Size Wu。不要把“冻结大模型”与“不训练任何分割模块”混为一谈。[论文摘要](https://arxiv.org/abs/2406.05821)、[官方实现](https://github.com/wusize/F-LMM)。

本项目 TorchPromptCorrector 直接复用 dynamic_network_architectures 的 PlainConvUNet，局部残差和三头部分标签约束是项目适配；它不是 nnInteractive 预训练架构，也不是已复现的 F-LMM 或 CoPRS。已有接口与来源见 [CORE_REFERENCES.md](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/CORE_REFERENCES.md)。

## 6. 如果希望 LLM 真正“看图并决定哪里改”

目前可以给 qwen-vl 传最多 6 张本地 ROI 视图，但动作仍限于已注册 ROI/点击。把三维 UNet 特征线性投影到 LLM 维度，或下载视觉模型权重，都不等于完成 MRI 语义对齐。

后续研究顺序：

1. 先确认人工 ET 提示能稳定改善局部结果，且不会显著损害 WT。
2. 用 ROI 切片、初始 mask、模态名称、目标类别构建观察；先让冻结 VLM 在已有候选 ROI 中选择操作，独立测定位与动作正确率。
3. 若需要从自由文字得到空间先验，参考 CoPRS 的学习式位置先验或 F-LMM 的注意力映射；收集图像—指令—目标区域训练对，训练对应连接模块。
4. 只有在数据和验证支持后再做 VLM/LLM LoRA 或强化学习。不要在点纠错尚未有效时，同时引入语言对齐、RL 和主干微调而失去归因。

即时交互属于当前病例推理。人工反馈再训练属于另一个离线过程；只确认几个点就只有那些点及逻辑蕴含的监督，不能自动把网络扩散出的整块结果当人工 GT。
