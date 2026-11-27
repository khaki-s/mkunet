# 正负提示、文字控制与反馈再训练

## 1. 本版能做什么

新增 [interactive包](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/session.py)，使用已有自动预测作为初始状态：

$$z_{t+1}=z_t+\mathbf{1}_{\Omega_t}g(v)\Delta z_t.$$

`g` 是ROI内部的平滑过渡窗，ROI外不写入。修正器固定权重推理；每轮保留旧logits和已确认标签，支持精确撤回。**第一版支持点和明确的框提示；画笔/lasso及完整GUI尚未接入。**

目标为WT/TC/ET。ET负点仅表示ET=0，WT/TC保持；明确替换为NCR时才写入 `(1,1,0)`。所有人工标签有独立known mask，没有点击的体素不视为背景。矛盾点或违反嵌套关系的确认被拒绝。

| 原子类别 | WT | TC | ET |
|---|---:|---:|---:|
| BG | 0 | 0 | 0 |
| ED | 1 | 0 | 0 |
| NCR | 1 | 1 | 0 |
| ET | 1 | 1 | 1 |

修正后的目标预测会做必要的区域约束；例如ET正点必然意味着TC/WT为正。ET负操作优先保留原WT/TC，因此不会顺便修复原预测已经存在的WT/TC不一致。

## 2. 两种后端，不混淆权重能力

### A. 本项目四模态修正器

`TorchPromptCorrector` 直接使用 `dynamic_network_architectures.PlainConvUNet`，输入21通道：

- 已标准化MRI4通道；
- 模态存在标志4通道；
- 上轮WT/TC/ET概率3通道；
- 当前目标one-hot 3通道；
- 按区域编码的正点3通道、负点3通道；
- 有符号框提示1通道。

点图用毫米尺度高斯，采用完整affine计算距离，支持斜轴。独立正/负区域图保持部分标签语义。输出3头残差，普通include/exclude只更新目标头及必要层级关系。最后一层零初始化，**未经训练不会自动扩散出有效分割**；强制满足点击只是显式约束。

### B. 官方nnInteractive基线

`NNInteractiveBackend` 直接导入官方 `nnInteractiveInferenceSession`，从用户提供的本地权重目录加载。每轮传入原始未标准化的单通道ROI、当前目标初始mask、点/框并调用其推理。

它只使用**一个可用MRI通道、一个二值目标**；必须显式选择通道，不假装官方权重支持本项目四通道输入。每轮从当前会话重建输入，保留已接受点，避免撤回后残留未来交互。合并时仅处理目标区域和本轮ROI。

该后端不支持原子类replace操作，需用本项目多头修正器；官方checkpoint支持哪些框类型由其能力检查决定。尚未安装nnInteractive或下载权重，因此本轮测试的是接口契约，不是其真实分割质量。

## 3. 准备当前病例

脚本：[prepare_case.py](/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/prepare_case.py)。

需要已有预测的**三个区域概率**，不是只有硬标签。评估时使用 `--save-probabilities` 可保存概率；输入必须为已导出到原始完整图像空间的 `.npz`，不是裁剪/重采样中间张量。

```bash
python scripts/brats2021_audit_v2/interactive/prepare_case.py \
  --t1 /path/to/case_T1.nii.gz \
  --t1ce /path/to/case_T1ce.nii.gz \
  --t2 /path/to/case_T2.nii.gz \
  --flair /path/to/case_FLAIR.nii.gz \
  --probabilities /path/to/exported_case.npz \
  --probability-axis-order zyx \
  --case-id BraTS2021_XXXXX --split test \
  --output /path/to/case_for_interaction.npz
```

缺失的模态不传参数。当前plans使用SimpleITKIO，其导出概率通常为C,Z,Y,X，参数`zyx`会转换到nibabel读取的C,X,Y,Z。原始MRI的shape/affine必须一致；输出是native voxel grid，不再缩放坐标。`.npz`本身没有affine，必须确认概率确实来自同一病例、同一缺失组合、同一完整导出网格，不能仅凭shape判断。

MRI使用全病例非零联合区域的固定Z-score，**不会每次点一下重新标准化ROI**。这是修正器的数据契约，不声称与原主干裁剪后的预处理张量逐元素相同。另保留raw MRI供官方nnInteractive使用。

`--split train` 必须额外传原 `--splits-file /data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json --fold 0`，病例须在对应train名单中；不能把test通过手填字符串变成训练反馈。

## 4. 点、ROI和操作文件

以下仅是JSON格式示例，坐标需换成当前病例实际位置。start包含、stop不包含，三轴顺序与nibabel数组一致；也支持点的 `world_mm`，通过该病例affine转索引。

```json
{
  "rois": {"roi_3": {"start": [60, 70, 40], "stop": [110, 120, 90]}},
  "points": [
    {"point_id": "click_7", "voxel": [85, 95, 65], "target": "ET", "positive": false}
  ],
  "commands": [
    {"text": "ET分多了，保留周围水肿", "target": "ET", "roi_id": "roi_3", "point_ids": ["click_7"]}
  ]
}
```

也可直接给动作，不需要LLM：

```json
{
  "action": {
    "target": "ET", "operation": "exclude", "roi_id": "roi_3",
    "negative_point_ids": ["click_7"], "replacement_class": null
  }
}
```

代码使用 `include/exclude/replace` 三种operation。ROI默认只是允许修改的边界，不等于positive bounding box。真正框提示需显式 `box_prompt:true`；框不是密集GT，不会自动变成训练监督。`{"undo":true}` 撤回上一次应用。

## 5. 执行修正与后续补点

使用自行训练的修正器：

```bash
python scripts/brats2021_audit_v2/interactive/correct_case.py \
  --case /path/to/case_for_interaction.npz \
  --interactions /path/to/interactions.json \
  --corrector-checkpoint /path/to/corrector.pth \
  --device cuda:0 --output /path/to/correction_round1
```

使用官方现成交互基线，将checkpoint选项换成：

```text
--nninteractive-model /path/to/downloaded_nnInteractive_model --nninteractive-modality 1
```

`1`代表T1ce，必须在此例实际存在；其它为0=T1、2=T2、3=FLAIR。库与权重由用户安装准备，不会自动下载。

输出：原内部编码NIfTI（0/1/2/3）、概率/logits状态、操作记录、规范化动作 `replay.json`。要跨进程继续补点，复制replay文件、加入新点/新命令，再对**同一个原始case NPZ**运行到新输出目录。重放校验原文件路径、SHA256、case ID和后端身份；不能拿上轮`state.npz`重复重放全部旧操作。会话内直接调用 `apply_action`/`undo` 不需要重新载入。

`--demo-untrained` 只用于接口演示，日志明确标记未经训练。不要将此模式点击处的硬约束成功报告为网络纠错效果。

## 6. 开放权重LLM接口

规则解析默认不开LLM。可增加：

```text
--controller qwen-text --llm-path /path/to/Qwen2.5-7B-Instruct --llm-device cuda:1
```

或 `--controller qwen-vl --llm-path /path/to/Qwen2.5-VL-7B-Instruct`，并在文本命令里提供 `images` 本地ROI图路径。

LLM只能输出选定ROI、选定点和目标的受限JSON；不能创造坐标、访问文件、运行命令或自行训练。没有目标/位置时不猜。“改成NCR”等原子类替换还要核对文字及点的极性。文字与图像送入本地模型；当前没有提供外部API传图。

`llm.py` 使用官方Transformers类并只加载本地权重。当前lightmunet为torch2.0.1，未安装transformers/nnInteractive；建议在单独兼容环境验证可选依赖，保留现有训练环境用于既有消融。未实际验证下载后的LLM解析准确率。

## 7. 离线训练修正器

第一阶段先用原train病例的自动预测模拟点击，不能只靠几个真实点击学会三维扩散。准备训练NPZ时加：

```text
--split train --splits-file /path/to/splits_final.json --fold 0 \
--training-labels /path/to/internal_labelsTr/case.nii.gz
```

训练GT仅接受内部编码0=BG、1=ED、2=NCR、3=ET，检查与MRI网格一致。预测可以来自冻结旧模型；更严格的训练设计使用out-of-fold预测，避免拟合过于容易的训练内错误。

训练manifest：

```json
{
  "simulation": [
    {"path": "/path/to/train_case.npz", "split": "train", "case_id": "BraTS2021_XXXXX"}
  ],
  "feedback": ["/path/to/accepted_train_correction/feedback"]
}
```

```bash
python scripts/brats2021_audit_v2/interactive/train_corrector.py \
  --manifest /path/to/corrector_train_manifest.json \
  --splits-file /data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json \
  --fold 0 --steps 1000 --rounds-per-case 3 --roi-size 64 64 64 \
  --device cuda:0 --output /path/to/corrector_v1.pth
```

1000步是可运行初始预算示例，尚未验证足够收敛。脚本从当前FN/FP区域模拟点击，多轮运行实际修正器；loss采用标准 `binary_cross_entropy_with_logits`，只在known entries计算，不把硬约束输出拿来计算训练loss。模拟数据有原GT，可监督ROI；人工反馈只有被确认的稀疏条目。

用户确认点之后，在修正命令加 `--accept-feedback` 导出最后一轮输入、known mask、标签、split、来源和动作。**该标志确认已标记条目，不确认模型自动扩展出的整块结果。** 离线训练在任何优化前再次核对所有病例属于原fold train，并拒绝test/validation反馈；test病例若决定转训练，必须先重新定义数据拆分及测试集，不能保留原未见测试声明。

本轮离线入口只更新修正器，不更新原五专家主干。后续若训练自动模型的gate/adapter/decoder，需另设“原训练数据＋确认反馈”任务和独立新病例验证，不把当前病例即时修正与未来自动泛化混为一谈。
