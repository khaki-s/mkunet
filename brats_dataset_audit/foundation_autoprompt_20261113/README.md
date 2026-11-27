# 冻结基础模型的自提示与 mask 后处理，2026-11-13

**2026-11-17 新增：SAM3 本身的 MRI 域微调。** 当前新入口是 [06 SAM域微调与多卡逐条命令](06_SAM域微调与多卡逐条命令_20261117.md)：冻结官方1008图像编码器，训练原 prompt/mask decoder，已有mask产生自提示；GT仅监督与评分。支持同一模型的DDP多卡训练。WT-only版本保留原TC/ET；它没有伪称四模态同时进入SAM，也没有把验证选择或训练内结果说成test提升。旧Atlas/冻结SAM路线保留为对照，下面的历史记录仍有效。

真实两卡检查已完成：每卡训练峰值约0.227GiB，模型副本SHA256相同，原生切片未裁切；编码器单切片峰值3.768GiB。见 [两卡rank0报告](sam_domain_20261117/verification/ddp_real_2gpu_fixed/resources_rank0.json)、[rank1](sam_domain_20261117/verification/ddp_real_2gpu_fixed/resources_rank1.json)。这些是可运行性证据，不是完整val80/test100效果证明。

**代码、独立环境及真实模型检查已完成，但尚未得到可以声称改善 test100 的训练模型。** 固定 train4 的实测说明：直接把 SAM3 或 nnInteractive 的分歧中心当成 ET 提示仍不可靠；不应重复“生成提示后立即跑test”的旧流程。

2026-11-17 更新：当前执行路线为 **原生192³ nnInteractive dense 候选 + Atlas FusionAdapter**。缩小窗口的运行代码与配置已删除。固定 train4 加强采样训练内均值为 WT +0.5648、TC +0.0117、ET +0.0707 pp；采集与多卡训练均未 OOM。完整 train320 训练和 val80 验证步骤见 [05 原生192训练与命令](05_原生192_Atlas训练与多卡命令.md)，输出在 `atlas_native192/`；这些训练内结果不是 val/test 成绩。

## 阅读与执行入口

| 内容 | 文件 |
|---|---|
| train20→val5 三维自提示与 2025–2026 文献 | [09 SAM 软提示与自提示实现](09_SAM软提示调研与自提示实现_20261118.md) |
| 同病例 SAM Dice、显存与逐步复现 | [08 SAM 实测结果与复现命令](08_SAM实测结果与复现命令.md) |
| 原尺寸 SAM 融合、SAM 自提示 → nnInteractive 实测与代码计划 | [07 方法对比与实现计划](07_SAM原尺寸融合与自提示_代码计划.md) |
| 新SAM3域微调：多卡缓存、DDP、val80与GT-free测试 | [06 SAM域微调与多卡命令](06_SAM域微调与多卡逐条命令_20261117.md) |
| 新SAM方法的文献、直接复用部分、适配边界 | [SAM文献核验](research/06_SAM域适配_文献与方法边界_20261117.md) |
| 当前执行入口：原生192³、Atlas dense融合、多卡正式训练与WT主目标 | [05 原生192训练与命令](05_原生192_Atlas训练与多卡命令.md) |
| 2026-11-17：逐点下降原因、warning/OOM、多卡采集与适配器训练 | [04 代码诊断与多卡优化](04_代码诊断与多卡优化_20261117.md) |
| 网络选择、数学目标、六篇2025–2026文献、GT边界 | [01 方法与数学依据](01_方法与数学依据.md) |
| 冻结SAM3候选 + 作者PairRouter + 冻结nnInteractive | [02 逐条执行命令](02_逐条执行命令.md) |
| 可复制的上述命令文本 | [逐条执行命令.txt](逐条执行命令.txt) |
| 原Atlas融合器接口、原损失与源码差异 | [Atlas接口](research/Atlas_adapter_接口与验证.md)、[论文和源码核验](research/AtlasSegFM_ReSAM_源码核验.md) |
| 旧方法为什么失败 | [旧方法审计](research/00_旧自动提示失败审计与退出默认流程建议.md) |
| 真实权重、GPU、环境与负结果 | [真实GPU验证](verification/真实GPU验证说明.md) |
| Atlas式医疗模型自动点对照 | [固定train4实测](verification/Atlas候选固定train4实测.md) |
| mask两源是否存在局部互补信息 | [只在train4计算的oracle诊断](verification/probe_atlas_train4/两源融合Oracle诊断_仅train4.md) |

完整 Atlas dense 自动后处理的独立批量教程见 [03 Atlas自动后处理命令](03_Atlas自动dense后处理_逐条命令.md)；它与点框提示路线分开记录，不能混称“只训练提示生成器”。

## 实际交付什么

**路线A：只训练提示选择器。** 四模态MRI+已有mask → 冻结SAM3候选与局部视觉特征 → PromptMoE原`PairRouter` → 点/框 → 冻结nnInteractive。路由器学习候选实际执行后的Dice收益，可以STOP；不是从头再训练一个3D分割UNet。训练循环与BraTS数据适配是本项目新增，未冒充作者未公开的训练脚本。

**路线B：原Atlas空间融合器。** 当前mask作为dense prompt输入冻结nnInteractive，再使用作者`FusionAdapter(img_ch=4)`和原`fusion_loss`，学习逐体素保留原mask还是采用候选。使用train320离线监督，不执行原demo读取query GT或双向配准的路径。它训练的是后处理adapter，不是点框网络。

两个路线都保留原nnU-Net与五专家模型，推理不读取GT。测试输入依然是四模态MRI和已有mask。现有nnInteractive没有原生文本接口；当前自动模式也不需要文字。文本概念学习只列为M2C后续方向，没有伪称本轮已经实现LLM语义对齐。

源码目录：[foundation_prompt_v2](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/foundation_prompt_v2)。主入口：[foundation_prompt.py](/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_prompt.py)；Atlas批量入口：[foundation_atlas.py](/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_atlas.py)。

## 已经实际测到什么

| 检查 | 结果 | 能说明什么 |
|---|---|---|
| 旧自动提示test100，第5轮 | WT/TC/ET −0.263/−0.709/−4.053pp | 旧模型自动提示不是可靠人工替代 |
| 本地SAM3+nnInteractive，固定val00020、未筛选ET正点 | ET −3.312pp，TC −2.235pp | 权重和接口可运行；大模型提案本身仍会错 |
| SAM3候选，固定train4、20个候选 | 4个正宏收益，全来自WT；TC/ET没有正宏收益 | 当前候选不足以支持直接开展ET改进的正式训练 |
| Atlas式nnInteractive候选，同train4、22个候选 | 2个正宏收益，全来自WT；7个ET候选的ET Dice均下降 | 换成医疗模型自动取差异中心也不自动解决提示可靠性 |
| Atlas dense两源逐体素GT选择，仅train4 | ET平均87.377%→oracle88.325%，潜在+0.948pp | 两份mask存在局部互补；不是可部署成绩，不是test上限 |

因此目前更值得优先验证**选择性融合**，而不是直接把这些自动点提交给模型。对于严格的“只训练点框提示器”研究，必须先提高有效ET候选覆盖，再训练选择器；选择器不能创造候选集合里不存在的正确动作。

4例诊断不足以证明整个方法永远无效，也不构成正式验证结果。没有利用test GT挑提示、挑轮数、回滚或调整模型。`verification/router_smoke/checkpoint_last.pth`只训练4个状态2轮，用来证明接口能训练，**不是正式模型，也不应拿它跑test**。

## 环境与验证范围

新环境：`/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python`。继承原nninteractive组件，只在新目录安装缺失依赖，原环境未改。已在物理GPU1（V100 32GB）实际载入本地SAM3和nnInteractive并推理，两者可训练参数均为0；原SAM3源码和权重未修改。详见 [环境版本记录](verification/isolated_environment.json)。

CPU检查包含上游PairRouter反向传播、split/GT边界、真实反馈格式、点/框坐标、候选局部特征、STOP、pair预算延期、原Atlas类训练/推理及约束。GPU检查使用1个固定val病例和4个固定train病例；没有运行正式train320训练、完整val80或新的test100评估。

## 旧文件清理

旧`autoprompt_v1`及其自动化脚本原件移到 [archive](archive/README.md)，活动入口改为明确停用提示。旧CSV、mask、checkpoint和所有有实验结果的专家模型类保留，便于核查失败和消融。旧目录的运行教程也增加停用说明。

实际训练始终使用train320；val80用于方案选择与准入；新test100评估需要通过绑定当前权重和配置的val锁。它是实验质量检查，不是要求人工批准，也不保证每个病例必升。
