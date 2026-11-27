# 多专家消融、LLM交互汇报与可运行demo（2026-11-04）

本次包含43页可编辑PPT、PDF预览、逐页讲稿、四模型真实结果分析、MPSL/nnInteractive源码核查、以及接入现有LegacyV2预测的本地交互demo。

## 1. 先打开这些文件

| 文件 | 内容 |
|---|---|
| [汇报PPTX](presentation/BraTS_多专家消融与LLM交互分割汇报_20261104.pptx) | 43页；正文、表格文字及结构图可编辑；带逐页备注 |
| [PDF预览](presentation/BraTS_多专家消融与LLM交互分割汇报_20261104.pdf) | 与PPT相同布局定义生成，便于阅读分享 |
| [逐页讲稿](presentation/逐页讲稿.md) | 每页讲解与原论文/代码/数据链接 |
| [最先跑的一例：完整教程](demo/README_DEMO.md) | 新环境、已有权重、浏览器点框文字、模拟点击与独立评分 |
| [针对ED/ET/NCR的下一步方案](04_RECOMMENDED_ED_ET_NCR_TRAINING.md) | 多轮GT模拟、难例采样、冻结哪些网络、320/80/100边界 |
| [nnInteractive是什么](references/03_NNINTERACTIVE_EXPLAINED.md) | ResEnc-L、实际8通道、初始mask注入与Qwen职责 |
| [MPSL核查](references/01_MPSL_LLM_SOURCE_AUDIT.md) | 三阶段输入输出、GT用途、点非框、论文/代码差异、相关顶会 |
| [SAM/CLIP环境和权重命令](references/02_MPSL_SETUP_AND_COMMANDS.md) | 官方权重、源码审查/显式适配工具及三阶段命令 |
| [四模型分析](analysis/01_FOUR_MODEL_RESULTS_AND_INTERPRETATION.md) | 全模态/全15/模态数/原子区域、配对统计、解释限制 |

建议汇报顺序：第3–12页讲自动模型；第13–18页讲MPSL；第19–28页讲nnInteractive/LLM及相关工作；第29–41页讲demo与后续实验；第42–43页为复现与交付说明。

## 2. 回答最新问题：Qwen文字怎样进入分割

**nnInteractive有预训练权重，采用nnU-Net ResEnc-L的ResidualEncoderUNet，是三维交互分割后端；它没有原生自然语言输入。** 已读取本地checkpoint确认第一层8通道：1MRI＋1历史mask＋正负点2＋正负涂鸦2＋正负框/lasso2；输出当前二值目标。

当前方案：

```text
用户文字 + 已选择的点/切片框
        ↓ Qwen解析
类别、操作、已有提示对象ID
        ↓ 调用工具
单幅MRI + Legacy当前目标mask + 空间提示 → nnInteractive
        ↓
修正二值mask → 合回WT/TC/ET → 显示、继续或撤回
```

因此原来的UNet mask进入历史分割通道；Qwen产生的是动作，不是直接送入nnInteractive的文字embedding。当前纯文本Qwen不看MRI，不会自动知道哪个位置错了。

直接文本embedding调制分割器属于另一条路线，需要图像—指令—目标的对齐训练。后续若要求自动观察并选点，可参考SegAgent（CVPR2025）和新官方nnInteractive Agent（2026预印本）；后者不能写作已核实的顶会论文。

## 3. 已核对的结果

单位为Dice%，患者等权；全15在各患者内对15个mask等权。

| 模型 | 全模态WT | TC | ET | 全15 WT | TC | ET |
|---|---:|---:|---:|---:|---:|---:|
| ModDrop300 | 91.69 | 93.06 | 89.16 | 88.38 | 85.20 | 76.98 |
| 独立小Generalist | 92.33 | 93.32 | 89.11 | 89.03 | 85.85 | 77.56 |
| 独立FullSize | 92.31 | 93.02 | 89.07 | 89.15 | 85.84 | 77.72 |
| SharedJoint | 92.03 | 93.01 | 89.20 | 88.77 | 85.52 | 77.32 |

SharedJoint不是全面失败：全模态ET略高；全15仍高于ModDrop。FullSize全15三区域均值略高，但相对小Generalist只高0.088个百分点，配对病例区间跨0。

四者训练和测试口径已核对，但ModDrop没有ExclusiveLoss，三个专家模型有，不能把整体差异当作第五专家的单因素因果效应。独立Generalist的输入是4MRI+4可用性图且有独立参数/辅助监督，也并非仅仅大小不同。

## 4. 快速开始

环境和启动必须在能够访问GPU的机器上执行。本次会话CUDA不可用，无法交付实际纠错后的Dice；已有文件包含真实初始预测，不是伪造的改进效果。

```bash
bash /data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/demo/setup_environment.sh
```

安装后：

```bash
PY=/data02/chujingyi/envs/brats_prompt_demo/bin/python
DEMO=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/demo.py
OUT=/data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/demo
CUDA_VISIBLE_DEVICES=2,3 "$PY" "$DEMO" preflight --require-qwen
CUDA_VISIBLE_DEVICES=2,3 "$PY" "$DEMO" serve \
  --case "$OUT/cases/BraTS2021_00102.npz" \
  --controller qwen --device cuda:0 --llm-device cuda:1 --modality 1 \
  --output "$OUT/manual_qwen_00102_run1"
```

GPU编号按实际空闲卡修改。终端打印本地URL；远程服务器需要SSH端口转发，完整步骤在demo教程。单卡可先采用 `--controller rule` 测视觉后端；实际显存需预检。输出目录若已存在，请使用新的run名。

当前包已提供病例00102的无GT输入，第一步不必重新导出100例概率，也不需要重训模型。后续训练自有概率纠错器时仍应保存真实概率，不能把硬标签常数当校准概率。

## 5. 本次实现和未测边界

- 网页支持WT/TC/ET正负点、二维切片框、文字控制、原结果对照、撤回、导出。
- 明确ED/NCR点可用两个已有区域动作实现；并非新增原生ED/NCR模型。普通负ET不代表背景。
- 模拟器和评分器单独读取GT；人工输入包不包含GT。真实无GT使用需要人工位置提示，无法计算真实Dice。
- 模型权重、本来训练结构、原患者预测均未改动；没有新训练或权重下载。
- 已完成CPU接口/几何/语义测试、数据无损核对、源码和命令语法核查、PPT结构检查及预览视觉检查。
- 当前缺nnInteractive/Transformers运行依赖且CUDA不可用；新环境安装和真实Qwen/nnInteractive推理待在GPU宿主执行，不能声称已取得Dice提升。

验证记录分别在 `analysis/`、`references/verification_references.json`、`demo/verification_demo.json`、`presentation/presentation_verification.json`。PDF/PNG使用与PPT相同的版式定义；并未用Office独立导出。
