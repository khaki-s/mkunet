# LegacyV2 + nnInteractive + Qwen：先跑通一例（2026-11-04）

## 1. 本次已经有什么

入口：`/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/demo.py`。

- `preflight`：检查包、GPU 和本地权重，不加载大模型。
- `prepare`：直接把 LegacyV2 已有预测 NIfTI 和原始 MRI 做成无 GT 输入包。
- `serve`：本地浏览器点/框/文字交互；左图是初始结果，右图是当前结果；支持撤回、导出。
- `simulate`：一个病例的探索性 GT 模拟点击试验，输出每轮 WT/TC/ET/ED/NCR Dice。
- `score`：在交互结束后单独读取 GT 打分，不参与推理。

第一步无需重新训练 LegacyV2、Qwen 或 nnInteractive。用已经下载的官方权重即可尝试纠错。
没有声称已经获得医学性能提升：当前执行环境 `nvidia-smi` 无法连接驱动，CUDA 不可用，
且训练环境缺少 nnInteractive/transformers，真实权重推理未运行。已完成代码与几何/语义测试，
`preflight_current_host.json` 保存实际检查结果。

## 2. 现成权重，无需重复下载

| 模型 | 真实本地位置 | 作用 |
|---|---|---|
| LegacyV2 | 现有 `test100_15_modalities/predictions/mask_15/*.nii.gz` | 初始多区域分割；本 demo 直接复用，不加载其训练 checkpoint |
| nnInteractive | `/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0` | 一张原始 MRI + 当前二值目标 mask + 点/框 → 修正二值 mask |
| nnInteractive 权重 | 上述目录下 `fold_0/checkpoint_final.pth` | 已核对存在；还需要同目录 plans.json、dataset.json |
| Qwen2.5-7B-Instruct | `/data02/chujingyi/model/Qwen2.5-7B-Instruct` | 文字 + 已注册提示 ID → 结构化动作 JSON |

Qwen 的四个 `.safetensors` 分片、索引、tokenizer、config 已核对存在。它不是一个单独 `.pt` 文件，
整个目录一起使用。当前是纯文本 Qwen，不能看 MRI 自动发现错误。

本地当前 nnInteractive 权重名称是 **v1.0**，不是 v1.1；Python 包版本与权重版本是两回事。
[官方 nnInteractive](https://github.com/MIC-DKFZ/nnInteractive/blob/master/readme.md)；
[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)。

## 3. 新建独立环境

旧 `lightmunet` 是 torch2.0.1；当前 nnInteractive 要求更新的 PyTorch。不要在旧训练环境直接升级。
下面脚本只创建 `/data02/chujingyi/envs/brats_prompt_demo`，不修改训练环境、不下载模型权重：

```bash
bash /data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/demo/setup_environment.sh
```

脚本先检查 NVIDIA 驱动，再安装 Python3.11、PyTorch2.7.1/cu118、nnInteractive2.6.0、
Transformers4.51.3 等。版本约束在同目录 requirements.txt / constraints.txt；
安装后执行 `pip check` 并保存 installed_environment.txt。
nnInteractive2.6.0已核对是[正式PyPI发行版本](https://pypi.org/project/nnInteractive/2.6.0/)，2026-09-26发布。
这套环境安装命令已检查语法，当前没有 GPU，未在本机执行完整安装和权重推理。
PyTorch CUDA11.8 wheel 的官方安装命令可在[官方历史版本页](https://pytorch.org/get-started/previous-versions/#v271)核对。

新入口只把本项目的交互包加载到独立命名空间；nnInteractive 使用新环境自带的官方 nnunetv2。
这样不会被旧训练树覆盖依赖。不要给新环境 `pip install -e /data02/chujingyi/nnUNet`。

后续终端统一设置：

```bash
PY=/data02/chujingyi/envs/brats_prompt_demo/bin/python
DEMO=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/demo.py
OUT=/data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/demo
CUDA_VISIBLE_DEVICES=2,3 "$PY" "$DEMO" preflight --require-qwen
```

`ready=true` 后再运行推理。GPU编号按实际空闲卡替换。此示例把物理2、3映射为进程cuda:0、cuda:1。
7B Qwen 的 FP16 权重约14GB，另有推理开销；双卡分开运行视觉/语言后端更直接。
仅一张卡时可先运行规则控制器；两模型同卡需要足够显存，不能保证24GB一定容纳。

## 4. 已准备好的真实病例，可直接打开

已有：
`/data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/demo/cases/BraTS2021_00102.npz`。

此包只包含原始 T1ce、初始预测、坐标、病例 ID 和来源；**没有 GT**。
初始预测仍是 LegacyV2 四模态齐全的输出；后端此次只用 T1ce 作为纠错图像。
这不等于把 LegacyV2 重新用单模态预测。界面中未加载的 MRI 通道不可选择。

如果想换病例，执行下面 `prepare`。示例已有文件不能覆盖；给新病例/新目录即可。

```bash
CASE=BraTS2021_00021
LEGACY=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities/predictions/mask_15
RAW=/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/imagesTs
"$PY" "$DEMO" prepare \
  --prediction "$LEGACY/$CASE.nii.gz" \
  --t1 "$RAW/${CASE}_0000.nii.gz" --t1ce "$RAW/${CASE}_0001.nii.gz" \
  --t2 "$RAW/${CASE}_0002.nii.gz" --flair "$RAW/${CASE}_0003.nii.gz" \
  --case-id "$CASE" --split test --output "$OUT/cases/$CASE.npz"
```

这是**硬标签初始化**，并未从标签还原校准概率：内部正/负常数只编码当前二值归属。
nnInteractive 的 `add_initial_seg_interaction` 本来接收二值初始分割，因而第一步不必重跑概率图。
训练本项目自有概率残差纠错器时，应继续采用原概率导出流程，不能混淆两种初始状态。

## 5. 浏览器手工点/框/文字：完全不需要 GT

先确认视觉后端工作：

```bash
CUDA_VISIBLE_DEVICES=2 "$PY" "$DEMO" serve \
  --case "$OUT/cases/BraTS2021_00102.npz" \
  --controller rule --device cuda:0 --modality 1 \
  --output "$OUT/manual_rule_00102_run1"
```

终端打印带 token 的本地 URL，浏览器打开它。
若 Python 在远程服务器，先在自己电脑做 SSH 转发，例如：

```bash
ssh -L 8765:127.0.0.1:8765 chujingyi@你的服务器地址
```

浏览器仍打开终端打印的 `http://127.0.0.1:8765/?token=...`。
这条 SSH 命令中的服务器地址需要换成你平时连接的地址。

操作步骤：

1. 调整 z 切片，观察右侧 MRI 与初始分割。
   “仅显示 MRI”下拉框只切换背景图；纠错后端固定使用启动时的`--modality`，
   页面会显示该模态名称。要改变纠错输入，结束本次服务后以新的`--modality`启动新会话。
2. 选择目标 ET/TC/WT。点“正：补上漏分”并点击右图，或选负点指出多分。
3. 框提示选择工具“切片框”，在右图拖动。框是当前切片上的二维范围，
   不把整个框内所有体素当作肿瘤真值。
4. 输入文字，例如“ET漏分了，补上这个正点附近的ET”或“ET分多了，保留周围水肿”。
5. 点“执行修正”，检查结果；可撤回，再补点。
6. 点“导出”，保存新 NIfTI、动作 JSON、来源和每轮修改记录。

打开 Qwen 版本只需换控制器：

```bash
CUDA_VISIBLE_DEVICES=2,3 "$PY" "$DEMO" serve \
  --case "$OUT/cases/BraTS2021_00102.npz" \
  --controller qwen --device cuda:0 --llm-device cuda:1 --modality 1 \
  --output "$OUT/manual_qwen_00102_run1"
```

两条命令使用同一个 nnInteractive；Qwen只替换文字解析模块。
如果产生同样的结构化动作，视觉结果应相同。不能把点/框带来的收益都归因于 LLM。
Qwen生成非法/矛盾动作会报错，系统不会静默切回规则，也不会自行创造坐标。

当前接口重点支持 WT/TC/ET，不接受“负ET=背景”这种错误映射。
Dataset137 内部标签是 BG=0、ED=1、NCR=2、ET=3。
NET若指非增强肿瘤核心，在这个标签体系应明确对应NCR合并区域，不能使用原始BraTS标签1混淆。
ED=WT\TC、NCR=TC\ET。因此修正 TC/ET 会影响它们。现在增加一个明确类别的简单入口：
在右图选一个点，选择“ED / 水肿”或“NCR / 非增强核心”，点击“将唯一选中点指定为该类别”。
它依次调用已有区域工具：ED→WT正点+TC负点；NCR→TC正点+ET负点。
一次明确类别的人类提示对应**两次视觉模型调用**，第二次失败时整体回滚；正常成功后撤回需要撤回两步。
同一位置先前若有ET正点，可以明确改成ED/NCR：事务会替换该点原来的三头确认约束，
失败或完整撤回时恢复旧约束。旧点ID保留为历史记录，后端只重放当前有效确认约束。
导出以`atomic_assignment`保存两个动作，`correct_case.py`回放时也执行同一替换事务。
这不是新增ED/NCR解码头，也不接受含糊的负ED点直接当背景。明确类别只监督这个点；
其附近体素仍是视觉模型估计，不能当成已经全部人工确认的真值。
文字控制器如为Qwen，接收的是由明确类别约束展开的两个区域指令，
没有让Qwen凭空推断替代类别。直接自由文字的任意原子类替换仍属于后续扩展。

## 6. 快速看 test 一例有无改善：显式 GT 模拟点击

下面读取真实标签，用当前误差选点，模拟用户指认漏分/多分；GT 不传给 Qwen或nnInteractive。
这是探索性 pilot，不能叫“无需人工/无需GT的自动提高”，也不是冻结协议的完整 test100 成绩。

```bash
CUDA_VISIBLE_DEVICES=2 "$PY" "$DEMO" simulate \
  --case "$OUT/cases/BraTS2021_00102.npz" \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs/BraTS2021_00102.nii.gz \
  --controller rule --device cuda:0 --modality 1 --clicks 3 \
  --output "$OUT/pilot_gt_points_00102_run1"
```

输出 `pilot_metrics.json` 给出0/1/2/3次点击后的WT/TC/ET/ED/NCR Dice与FP/FN体素数，
并保存每轮修正 NIfTI。若已无ET错误会提前停止，不制造虚构点击。
选点用3D最大FP/FN连通块的内部点，不是把整个GT区域复制到预测，也不是MPSL二维代码的严格复现。

如要查看 Qwen 接入流程：相同命令换成 `--controller qwen --llm-device cuda:1`，
并用 `CUDA_VISIBLE_DEVICES=2,3`。当前 pilot 会根据各自当前误差继续选点，不能用两次自适应
pilot直接归因LLM增益；正式控制器对比需要固定空间提示回放。
已有 `validate_corrector.py --replay-dir` 提供固定提示评价，但依赖原完整概率准备流程和val协议。

没有 GT 的新病例不能自动算 Dice，也不能运行这个误差模拟器。
这时就在浏览器里人工点/框；如果也没有空间提示，系统只有原始自动预测，
纯文本Qwen不会自动定位你说的“这里”。

## 7. 手工交互后，GT只用于单独评价

```bash
"$PY" "$DEMO" score \
  --prediction "$OUT/manual_qwen_00102_run1/export_001/corrected_internal_labels.nii.gz" \
  --baseline /data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities/predictions/mask_15/BraTS2021_00102.nii.gz \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs/BraTS2021_00102.nii.gz \
  --output "$OUT/manual_qwen_00102_run1/export_001/metrics.json"
```

采用病例内Dice；双方都为空时返回null。不要把单例提升外推成test100平均提升。

## 8. 训练与评价的边界

| 环节 | 是否有GT | 是否更新参数 | 由谁提供位置 |
|---|---|---|---|
| 当前手工demo | 无 | 否 | 人的点/框 |
| 当前GT模拟pilot | 模拟器与评分器有；模型没有 | 否 | GT误差模拟器 |
| 后续自有纠错器训练 | train320 GT | 只更新纠错器/指定适配参数 | train320当前误差模拟点/框 |
| 策略选择 | val80 GT | 不用其训练参数 | 固定模拟协议/人工 |
| 正式test100 | 只评分，若模拟提示则明确报告 | 否 | 固定模拟协议/人工 |

首先判断冻结后端能否把某些错误修好，再决定训练难例ROI纠错器。
框、点和文字是不同提示信息，实验要固定预算并报告退步病例。

## 9. 本次验证边界

新CPU测试覆盖：硬标签与WT/TC/ET映射无损往返、GT字段拒绝、负ET不变背景、正ET同步父区域、
切片框坐标、ROI外保持、撤回、像素显示坐标与原生坐标一致、导出记录及评分，
以及ED/NCR复合类别赋值和第二次工具调用失败后的完整回滚。
人工demo无GT读取入口，模拟器/评分单独有`--gt`参数。
原学习架构、模型权重、患者预测均未修改；没有重训任何模型。
