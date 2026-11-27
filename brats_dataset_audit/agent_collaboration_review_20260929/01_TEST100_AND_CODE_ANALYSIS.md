# 100 test 评估核对与 SemanticMoE / AgentComm 代码诊断

## 结论与适用范围

**你的比较集合是自定义 split 的 100 例 test，不是 80 例 validation。** 已逐例核对三份 `predictions/summary.json`、三份 `test100_15_modalities/manifest.json` 与 fold 0 划分：100 个病例 ID 一致，与 320 train、80 val 均无交集。后续主结果继续使用这 100 例 test；80 val 用于选择超参数和诊断，不替换你的 test 比较。

当前可以确认：AgentComm 在完整四模态的三个区域均值略低于 SemanticMoE；**缺失模态整体是否更好，必须等 15 种组合的 100 例全部完成后判断。** 更值得优先修复的是“通信有没有实际产生有用修正”：现有日志已经显示路由具有分工，但通信 attention 接近均匀，固定验证 patch 上删去任意 agent 的发送消息都没有改变 Dice。两者是不同现象。

本报告为只读分析，未修改模型、评估器或正在运行的输出。证据快照时间为 **2026-09-29 08:44:06 UTC**，后续运行进度可能变化。局部日志、代码、结果与审计统计见 [local_evidence_snapshot.json](local_evidence_snapshot.json)、[checkpoint_metadata.json](checkpoint_metadata.json)、[cross_model_protocol_check.json](cross_model_protocol_check.json)。

## 1. 数据、标签和 15 组合协议

| 项目 | 已核对的实际设置 |
|---|---|
| 数据集 | `Dataset137_BraTS2021`，内部留出的 100 test；不是官方 challenge test |
| fold 0 | 320 train / 80 val，另有 100 test |
| 通道顺序 | `T1, T1ce, T2, FLAIR`；T1 与增强 T1ce 必须区分 |
| 位编码 | T1=1，T1ce=2，T2=4，FLAIR=8；四模态=15 |
| 内部互斥标签 | 0=背景，1=ED，2=NCR/NET，3=ET |
| 区域输出 | WT={1,2,3}，TC={2,3}，ET={3}，三个 sigmoid 区域通道 |
| NIfTI 导出 | 使用既有区域覆盖顺序 `[1,2,3]`，不是四分类 softmax |
| 实际 test15 协议 | `available_files`，仅使用该组合可用的原始文件预处理 |
| 推理设置 | tile step=0.5，TTA 开启，翻转轴 `[0,1,2]` |
| GT | `/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs` |
| test15 checkpoint | 三个模型均显式使用 `checkpoint_best.pth` |

三份 test15 manifest 的病例、15 mask codes、源文件指纹、GT 指纹、模态/区域定义、TTA 和 tile step 一致；各自 checkpoint SHA 单独记录。脚本默认参数虽然为 `--split val`、`checkpoint_final.pth`，但**本次实际 manifest 为 test + best**，不能按脚本默认值推断你的运行。

`--split test` 当前检查与 train/val 不重叠，并不自动保证正好 100 例，因此后处理还应检查病例数量及固定 ID 清单。已有 `predictions` 的原始预测参数记录没有保存 checkpoint 文件名：本报告没有把旧完整输入摘要强行标注为 best 或 final。baseline 的 test15/mask15 与旧 predictions 数值仅约 10⁻⁶ Dice 差异，支持结果一致性，但不表示两个过程逐位相同。

## 2. 完整四模态：差异究竟多大

以下直接读取你指定的三份 `fold_0/predictions/summary.json`，每模型 100 例。单位统一为 **Dice ×100**，差值使用**百分点**。

| 模型 | WT Dice ×100 | TC Dice ×100 | ET Dice ×100 |
| --- | --- | --- | --- |
| Baseline300 | 91.7426 | 92.8057 | 89.6508 |
| SemanticMoELoss300 | 92.3951 | 93.2943 | 89.8499 |
| AgentCommLoss300 | 92.1403 | 93.1581 | 89.4272 |


对同一个病例的模型差值进行配对 bootstrap：10,000 次，seed=20260929，以病例为重采样单位。原始表见 [full_input_paired_bootstrap.csv](full_input_paired_bootstrap.csv)。

| 比较 | 区域 | 均值差（百分点） | 病例 bootstrap 95% CI | 改善／退步病例数 |
| --- | --- | --- | --- | --- |
| Agent − Semantic | WT | -0.2548 | [-0.6681, +0.1253] | 43 / 57 |
| Agent − Semantic | TC | -0.1362 | [-0.6803, +0.3584] | 63 / 37 |
| Agent − Semantic | ET | -0.4227 | [-1.1343, +0.1308] | 58 / 42 |
| Agent − Baseline | WT | +0.3977 | [-0.0525, +0.8312] | 64 / 36 |
| Agent − Baseline | TC | +0.3525 | [-0.2399, +1.1079] | 61 / 39 |
| Agent − Baseline | ET | -0.2236 | [-1.0674, +0.4749] | 62 / 38 |


这些区间全部跨过 0：当前单 seed、100 例下，既不能据此宣布显著优胜，也不能据此证明等效或无损。区间只描述病例抽样不确定性，不包含重新训练的 seed 波动；也未进行多重比较校正。TC、ET 虽然改善病例数过半，但均值仍下降，说明少量较大退步可能抵消多数小幅改善，值得在 val 上建立低分尾部诊断。

## 3. 已完整跑出的 baseline 缺失模态结果

本表来自 baseline 的 `test100_15_modalities/summary_by_mask.csv`。每种组合均为相同 100 例，排序按 1、2、3、4 模态分组。

| mask code | 可用模态 | k | WT ×100 | TC ×100 | ET ×100 |
| --- | --- | --- | --- | --- | --- |
| 1 | T1 | 1 | 0.88 | 1.30 | 0.53 |
| 2 | T1ce | 1 | 2.72 | 9.02 | 9.11 |
| 4 | T2 | 1 | 50.39 | 15.14 | 1.24 |
| 8 | FLAIR | 1 | 83.03 | 38.70 | 22.18 |
| 3 | T1+T1ce | 2 | 34.70 | 67.23 | 61.46 |
| 5 | T1+T2 | 2 | 40.86 | 21.11 | 5.73 |
| 9 | T1+FLAIR | 2 | 84.57 | 24.19 | 4.01 |
| 6 | T1ce+T2 | 2 | 62.48 | 87.27 | 82.53 |
| 10 | T1ce+FLAIR | 2 | 88.99 | 89.21 | 86.34 |
| 12 | T2+FLAIR | 2 | 88.13 | 39.99 | 22.91 |
| 7 | T1+T1ce+T2 | 3 | 63.00 | 87.99 | 84.18 |
| 11 | T1+T1ce+FLAIR | 3 | 90.38 | 92.09 | 88.82 |
| 13 | T1+T2+FLAIR | 3 | 88.91 | 35.82 | 11.32 |
| 14 | T1ce+T2+FLAIR | 3 | 91.82 | 91.97 | 88.38 |
| 15 | T1+T1ce+T2+FLAIR | 4 | 91.74 | 92.81 | 89.65 |


| 组合组 | 组合数 | WT ×100 | TC ×100 | ET ×100 |
| --- | --- | --- | --- | --- |
| 单模态 | 4 | 34.25 | 16.04 | 8.27 |
| 双模态 | 6 | 66.62 | 54.83 | 43.83 |
| 三模态 | 4 | 83.53 | 76.97 | 68.17 |
| 四模态 | 1 | 91.74 | 92.81 | 89.65 |
| 15 组合等权宏平均 | 15 | 64.17 | 52.92 | 43.89 |
| 14 个缺失组合等权宏平均 | 14 | 62.20 | 50.07 | 40.62 |


“15 组合等权”与“4 个模态数量组等权”不是同一个指标：前者 4/6/4/1 个组合都各占 1/15。当前 baseline 没有接受相同的 modality dropout 训练，T1 单模态接近失效属于严重分布外压力测试结果。Agent 若明显胜过它，首先能证明缺失输入适应性提升，**不能单独证明通信贡献**。

### 3.1 正在运行的结果只记录进度

| 模型 | 快照状态 | 每种组合已完成病例数 | 能否作为完整 100 test 结果 |
| --- | --- | --- | --- |
| Baseline300 | complete | 100–100 | 是 |
| SemanticMoELoss300 | running | 18–19 | 否 |
| AgentCommLoss300 | running | 18–19 | 否 |


这里按冻结快照报告；不拿正在写入的部分 CSV 计算“100 例最终成绩”。评估循环是逐病例跨组合推进，所以需要检查每一个 mask 的计数，而非看到 15 个输出目录就认为完成。

### 3.2 已有对照可以直接利用

已发现 `nnUNetTrainer_BraTSModDrop300__nnUNetPlans__3d_fullres/fold_0` 完成训练，存在 best/final checkpoint 与 `validation_15m`，尚未发现其 `test100_15_modalities`。它是重要的下一项 test100 对照，但 `exclusive_loss=false`。若要隔离“通信”，还需同样 ExclusiveLoss、相同缺失采样和训练阶段的无通信专家模型 M0，以及参数匹配的 local-only 模型。无需重复训练已经完成的 ModDrop300。

## 4. 两部分代码的真实差别

### 4.1 原 SemanticMoE：已经成立的是模态与区域分工

主要入口：[semantic_blocks.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/semantic_blocks.py:74)、[semantic_network.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/semantic_network.py)、[semantic_trainer.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/semantic_trainer.py:87)。

四个单模态专家分别产生 WT/TC/ET logits，region-wise router 输出每个区域对应四模态权重，再通过区域融合比例 β 与 joint nnU-Net logits 混合。训练保留局部专家辅助监督、融合辅助监督和最终输出的 ExclusiveLoss/deep supervision。原模型训练始终看完整四模态，没有目前 Agent 的缺失采样。

原 Semantic 的 forward 不接收显式 availability mask。现在测试缺失输入时，兼容层置零相关通道，但原专家和 router 仍可能对零输入产生非零 logits 或分配权重。因此它是有效的旧模型鲁棒性基线，却不是“同样 missing-aware、只去掉通信”的 M0。

### 4.2 当前 AgentComm：显式缺失、稀疏专家与一次修正

主要入口：[agent_blocks.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/agent_blocks.py:25)、[agent_network.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/agent_network.py:50)、[agent_trainer.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/agent_trainer.py:105)。

1. 显式 `modality_mask[B,4]` 先屏蔽输入；只把存在该模态的子 batch 送入对应专家。
2. 每个专家输出局部 logits `z_m` 和约 1/8 分辨率的 decoder 状态 `h_m`。
3. 状态投影后全局池化，形成每个区域的 Q/K；在可用、非自身的发送者间做 softmax。消息 value 保留低分辨率空间，不是纯标量消息。
4. 接收者把自身特征、对方消息和预测分歧送入卷积修正头，得到 `Δz_m`。
5. `z'_m = z_m + tanh(ρ_m) · upsample(Δz_m)`，再由原 region router 与 joint 分支融合。

最终最高分辨率输出为：

```text
z_final,r = (1 − β_r) · z_joint,r + β_r · Σ[m ∈ S] w_r,m · z'_m,r
Σ[m ∈ S] w_r,m = 1；缺失模态权重 = 0
```

当前实验 `conditional_beta=false`，所以 β 是每区域一个全局参数，不随具体 availability 变化；`lomix=false`，因此不能把本次涨跌归因于 LoMix。低分辨率 deep supervision 仍来自 joint decoder；只有最高分辨率 logits 被最终融合替换。

通信阶段的损失是：

```text
L = L_main_exclusive_DS + 0.25·L_local_present + 0.25·L_refined_fusion
```

没有逐个 refined agent 的直接监督，也没有显式“接收消息前后改善”目标。暖身阶段另按现有实现使用完整局部辅助权重，不应把以上公式误写为全部 300 轮统一损失。

## 5. 数据支持的诊断与需要验证的机制

### 5.1 这次是结构继承，不是旧权重微调

`agent_experiment.json` 和 best/final checkpoint 均记录 `initialization.kind=from_scratch`。Semantic 与 Agent 的 joint encoder/decoder 初始 SHA、seed、数据增强随机流一致；这说明初始化对齐，**不表示 Agent 继承了已经训练 300 轮的 Semantic 权重**。若老师希望在现有高分模型上做协作适配，应另立迁移实验，见代码计划中的路线 B。

baseline 的记录环境为 torch 2.0.1+cu117，Semantic/Agent 为 2.0.1+cu118；比较论文表时保留这项环境差异。两种新模型的 plans、patch、batch、split 一致；当前 3D 配置 `batch_dice=false`，不把差异错误归因于 batch Dice 跨样本混合。

### 5.2 相同 300 轮，不等于相同完整模态训练暴露

当前阶段为零基 epoch 0–49 全模态、50–99 开启缺失与融合、100–299 开启通信。缺失策略先均匀采样 `k∈{1,2,3,4}`，再在该 k 的组合内均匀采样，因此不是 15 个 mask 完全等概率。

| 量 | 期望训练暴露（epoch equivalent） | 含义 |
|---|---:|---|
| 完整四模态 | 50 + 250×1/4 = **112.5** | 原 Semantic 为 300 轮完整输入 |
| 任意指定模态存在 | 50 + 250×5/8 = **206.25** | 各局部专家得到的样本机会减少 |
| 通信开启后 k≥3 | 200×1/2 = **100** | Q/K softmax 真正有至少两个同伴可选择 |

这是采样分布的期望，不是对每次迭代实际计数的替代。完整输入退步可能同时受数据暴露、协作优化和多任务权衡影响，不能只归咎于 communication 模块。

### 5.3 路由已经分工，通信未显示相同强度的作用

Agent epoch 299 的完整输入训练路由平均如下（136 个被记录的完整输入样本，不是 100 test 热图）：

| 区域 | T1 | T1ce | T2 | FLAIR | β |
| --- | --- | --- | --- | --- | --- |
| WT | 0.0825 | 0.0587 | 0.2454 | 0.6134 | 0.5573 |
| TC | 0.0708 | 0.8033 | 0.0432 | 0.0827 | 0.4812 |
| ET | 0.0433 | 0.8770 | 0.0340 | 0.0457 | 0.4878 |


T1ce 主导 TC/ET，FLAIR 主导 WT，符合已有分工现象。**不是 T1 主导 ET**；也不能从 WT 权重直接推导独立 ED 的贡献。ED、NCR 应从导出的互斥标签单独计算 Dice 与干预效应。

但通信证据不同：

| 日志量 | 实测 | 可支持的判断 |
|---|---|---|
| 最后 50 轮通信梯度 L2 中位数 | **1.1824×10⁻⁵** | 通信优化信号较弱；不同参数组尺寸不同，原始范数不是严格可比效应量 |
| 最后 50 轮全模态 attention 相对 1/3 的平均绝对偏差 | **0.0004573** | 对三个同伴的选择很接近均匀 |
| 同一偏差的最大值 | **0.0014256** | 尾部记录也未显示明显定向选择 |
| 最终 tanh(ρ)，T1/T1ce/T2/FLAIR | 0.000286 / −0.014154 / −0.005164 / −0.002530 | 残差通路缩放很小；负值本身不是实现错误 |
| epoch 299 固定 val patch，删除任意 agent 的发送消息 | WT/TC/ET/ED/NCR 的 ΔDice 均为 **0** | 该 patch 未观察到消息的硬分割贡献 |
| 通信启用后被采样的 1,000 步 AMP skip | **0** | 被记录的步未见跳过；不代表全部训练步都已检查 |

固定 patch 的完整模型 WT/TC/ET Dice 为 0.95616/0.97196/0.93703。移除专家输出或改变融合在该 patch 上有影响，说明“专家融合有效”与“通信消息有效”需要分别检验。

限制：上述干预来自最后一次固定验证 patch，不是 100 个完整病例，也不是所有 best checkpoint 的反事实推理。硬 Dice 不变仍可能伴随 logits/probability 变化。`RMS(z')−RMS(z)` 不能替代 `RMS(z'−z)`，下一版必须直接记录残差张量的范数。

### 5.4 当前机制为何可能难学

| 代码机制 | 数学或实现事实 | 待检验的后果 |
|---|---|---|
| ρ 初始化 0，修正头最后层 std=0.01 | 第一步上游修正路径梯度被零门遮挡，但 ρ 自身可学习；不是永久死分支 | 小头输出与小门值组合，可能恢复较慢 |
| 只有最终／融合损失监督 refined 结果 | 单 agent 梯度还经过 β、router 权重与 ρ | 弱专家、弱通信可能长期被联合分支旁路 |
| k=2 时仅一个同伴且排除 self | `softmax([s])=1`，该 attention 的 Q/K 梯度为 0 | 可学习消息内容，但不能学习接纳多少、拒绝唯一同伴 |
| k=1 没有 peer | peer message=0，但 local correction head 仍会运行 | 单模态改进不能归因于跨 agent 通信 |
| 由全局池化生成 Q/K | 不区分 patch 内小 ET 与大背景的需求 | 小区域信息可能被平均稀释；不是已证明的根因 |
| epoch 100 才启用通信 | 已使用全局衰减中的优化器学习率 | 新模块可能需要单独 warmup/分组 LR，需控制变量验证 |

best checkpoint 已核对：Agent 保存时 stage epoch 297，`communication_active=true`；final 为 epoch 299，同样开启。旧 Semantic best 的 `current_epoch_next=249`，Agent best 为 298。因而不能用“测试时没有开通信”解释现象。`current_epoch_next` 是恢复位置，不能直接当零基已训练 epoch 编号。

## 6. 现有评估器做对了什么，还缺什么

[agent_evaluate.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/agent_evaluate.py:164) 的 `paired_comparison` 已对齐 `(case_id, mask_code, region)`，并按病例成组重采样全部 mask，这是正确方向。缺口是：

- CSV keys 一致并不自动保证两个输出目录的 checkpoint 策略、GT、源文件、TTA 一致；需读跨模型 manifest 验证。
- 字典构造可能覆盖重复行，配对前需要检查重复 key，并要求 100×15×5 的完整计数。
- 现成输出偏重逐区域、逐 mask 与 all15 macro；主研究问题还需 missing14、k 分组、最差组合、3 区域联合指标和相应病例 bootstrap。
- 每个病例的 15 个 mask 高度相关，不能把 1,500 个 case-mask 当独立病人构造置信区间。
- NCR 空 GT / 空预测、HD95 单侧为空情况应沿用当前规则，并报告有效数量；不能只展示 finite HD95 均值掩盖完全漏检。

当前评估 contract 记录代码指纹。正在运行时更改这些 .py 文件可能导致后续断点恢复被拒绝，因此后续功能应在评估完成后用新版本、新目录实施；本次仅在独立审计目录写报告。

## 7. 本次结论如何指导下一步

先完成 test100×15 和已有 ModDrop300 的同协议评估，确定缺失鲁棒性；随后用 matched M0/local-only 对照定位通信本身的收益。Agent V2 的第一项改动应是“可训练、可测量的消息修正”，然后才是按质量选边、两轮协作或旧模型微调。详细文件级方案、损失公式、消融与验收标准见 [03_AGENT_V2_CODE_PLAN.md](03_AGENT_V2_CODE_PLAN.md)。

历史文档 [原 3D 计划](../BRATS2021_3D_NNUNET_CODE_PLAN.md)、[SemanticMoE 备份计划](../semantic_moe_300_code_backup/MOE_SEMANTIC_FUSION_PLAN_20260917.md)、[缺失模态计划](../MISSING_MODALITY_AGENT_CODE_PLAN_20260923.md) 用于理解演进与标签；其中早期“80 val 为主”“当前不做缺失”等描述不覆盖你现在明确的 100 test、15 组合与 300 轮研究目标。
