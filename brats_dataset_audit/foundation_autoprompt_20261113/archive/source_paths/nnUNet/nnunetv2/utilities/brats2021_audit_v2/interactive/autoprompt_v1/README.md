# 自动点／框策略第一版

该模块实现 **冻结初始分割器 + 可训练提示策略 + 冻结 nnInteractive**。初始分割器不在本训练进程中加载，输入是已经导出的 mask；nnInteractive 仅离线生成训练轨迹或在线执行动作，其 `network.eval().requires_grad_(False)`。优化器只包含 `PromptPolicy3D.parameters()`。

第一版是监督模仿基线。它**没有**实现 DPO、RL、可学习收益筛选、SAM/CLIP 特征对齐或局部坐标精修，也不是 MaskSAM 的复现。已有 GT 教师动作可能导致 Dice 下降，因此不保证模仿教师就会改善；导出器保留每个动作实际造成的五区域 Dice 变化，供后续价值模型研究。

## 实际复用的代码

- 网络骨架直接导入 [`dynamic_network_architectures.architectures.unet.PlainConvUNet`](https://github.com/MIC-DKFZ/dynamic-network-architectures/blob/main/dynamic_network_architectures/architectures/unet.py)，四级3D U-Net，默认宽度 `[16,32,64,128]`。未复制或改写其卷积编码器/解码器。
- 纠错直接调用官方 [`nnInteractiveInferenceSession`](https://github.com/MIC-DKFZ/nnInteractive)，经过本项目已有 `NNInteractiveBackend` / `SpatiallyConstrainedNNInteractiveBackend` 和 `CorrectionSession`。
- GT 教师复用本项目 `select_prompt`，每轮根据最新 mask 重新选当前错误；没有把预算3的状态错配给第2轮动作。
- 本模块的输入编码、多头语义、损失、有限提示解码是任务适配代码。它借鉴错误图自动点击和自动提示生成思路，不将其冒称为论文原始代码或已复现实验结论。

## 输入、输出及监督

策略输入是17通道：四个 MRI、四个可用性常量、当前 WT/TC/ET 三个二值 mask、六张历史意图图（各区域 include/exclude）。这里的 mask 是硬分割，不是校准概率；历史框只编码“曾在这里提示过”，不是把框内所有体素当真值。

MRI 先在非零区域截断0.5/99.5百分位、标准化，再缩放到全图默认 `96×96×64`。当前 mask 用 `nearest-exact`，坐标映射使用一致的体素中心规则。全图覆盖允许定位旧 mask 外遗漏病灶，但粗网格可能漏掉很细的病灶或使点落在错误边界：本版没有局部高分辨率精修。训练错误图以最大池化保留小错误；这不能恢复已经丢失的图像细节。

输出为六张嵌套区域 FN/FP 错误图、六张教师点热图、每动作四个轴2切片框距离、一个全局 STOP logit。动作顺序 `WT include, WT exclude, TC include, TC exclude, ET include, ET exclude`。两张输出 sigmoid 相乘得到候选分数；此分数未校准，不是预测 Dice 收益。解码从候选中选择一个有限点/框，并排除不符合当前 mask 正负语义或重复近邻的动作。框界限只做几何裁剪；测试不使用 GT 缩成“纯负框”。

教师损失为平衡 BCE 错误图 + soft Dice 错误图 + 点高斯图平衡 BCE + 所选 anchor 的四边距 SmoothL1 + `0.2 * STOP BCE`。这是公开常见监督损失的本项目组合，系数未通过 val80 验证；不能宣称来自某论文同一个总损失。无动作时 STOP=1，否则0；如果训练导出没有完全正确状态，程序明确警告没有 STOP 正样本，不能认为学好了停止。最多5轮与候选阈值仍能终止，但阈值必须在 val80 选择后固定。

训练中的点/框由 GT 决定类别、位置、方向、范围。**只有教师标签与事后收益评分能读 GT**。`predict` 没有 GT 参数，并拒绝含 `gt` 字段的准备清单；`score` 是独立命令，不会反过来改变预测。

## 文件和命令

唯一入口：`scripts/brats2021_audit_v2/interactive/auto_prompt.py`，使用 nninteractive 环境和 `PYTHONPATH= PYTHONNOUSERSITE=1`，私有包加载避免旧仓库覆盖环境里官方 nnunetv2。

| 子命令 | 工作 | 是否加载 GT / 大模型 |
|---|---|---|
| `prepare` | 严格固定患者划分、hash图像和mask，绑定初始 checkpoint 和原预测 manifest；另写 `.deployment.json` | 读取文件做hash，不训练；无大模型 |
| `export-teacher` | train 或 validation 的每轮 pre-state、教师动作、实际冻结后端响应 | 读 GT；默认调用 nnInteractive；禁止test |
| `export-teacher --initial-only` | 一例只导出初始状态的快速数据/训练管线调试 | 读 GT，但不调用 nnInteractive；无真实收益标签 |
| `train` | 只用 train 做反传；可用 validation loss 选择checkpoint | 不加载 nnInteractive；validation 无反传 |
| `predict` | MRI＋当前mask→策略动作→冻结纠错器，保存0/1/3/5结果 | 不读 GT；调用 nnInteractive |
| `score` | 输出五区域每例CSV与均值、改善/退步数量 | 只在预测完成后读 GT；不运行模型 |

各命令 `--help` 列出完整参数。父目录总教程包含当前机器的绝对路径和逐条命令。

`prepare` 支持当前两种初始预测 provenance：`predict_generalist_missing_modalities.py` 的 `manifest.json`，以及评估器 `contract` 格式。校验 complete、case IDs、预测目录、checkpoint 名称/路径/SHA256、MRI来源路径；原manifest若有MRI SHA也核对。旧预测器没有记录输出NIfTI的原始 SHA，因此在 prepare 时才建立其当前内容hash，不能凭空证明它从导出后从未被改动。

本版本仅支持已有单checkpoint对训练集的 `in-sample` 初始预测，以及 validation/test 的 `held-out` 初始预测。训练集病例被原分割器见过，其错误可能偏简单。交叉拟合更严谨，但需要逐例checkpoint及训练患者来源；本版未提供交叉拟合导出器，未将其冒称为已完成。第一版准备器要求四模态全有（mask15）；策略保留可用性输入，不代表已经训练验证15缺失组合。

点、框、点框应分开导出、训练和预测。五轮点框包含10个新标注、5次上游预测调用；五点只有5个新标注。恢复导出/预测时用 `--resume`，源码、模型文件、输入、协议与阈值任何一项改变都需要新目录。训练不覆盖既有目录，目前不实现中断续训。

## 多轮自动提示与旧 GT 教师评价的区别

本版每轮重建事务，从**当前** mask 出发，软重放同一二值头历史点/框，最后提交本轮新动作。`enforce_clicks=False`：自动预测的点不会被硬写成永远正确的组织标签。历史中的点即使被内部字段称作 `confirmed_mask`，在这里也只作为 nnInteractive 重放缓存；下一轮重建且不做强制像素约束。历史不能跨不同二值头产生层级冲突。

这与原 val80 的 GT 模拟人工点击并硬约束点位置协议不同。因此自动策略应该与同一 `FrozenExecutor` 下重新导出的 GT 教师结果比较；不能将旧GT硬约束曲线直接当作只有提示来源不同的严格消融。旧结果保留，未覆盖。

导出轨迹保存所有 pre-state（包括原先预算图缺少的第2/4轮），并记录 `actual_response.before/after/delta_dice`（WT/TC/ET/ED/NCR）。动作即使有害也不会被GT筛掉或回滚，避免虚高训练/测试表现。训练当前只用教师监督，实际响应收益暂不进入损失。

## 验证范围

`test_auto_prompt.py` 验证患者划分、防GT部署、体素中心与薄病灶、可用性、框格式、停止和重复抑制、策略参数更新、冻结执行与自动点不硬夹紧，以及合成数据 `prepare→export initial→train1epoch→STOP predict→score`。这些是接口和计算图测试，不证明临床/真实病例 Dice 增益。需由 train320 正式训练、val80固定阈值与协议，再在 test100 一次性评价。
