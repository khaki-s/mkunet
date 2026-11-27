# BraTS Agent V2：以缺失鲁棒性和可验证协作为目标的代码改进计划

## 结论与适用范围

建议先做 **P0：完成同协议比较和通信诊断 → P1：让修正分支真正学到东西 → P2：按区域质量选择、拒绝消息 → P3：有状态的两轮协作**。如果重点是保留已有 SemanticMoE 的四模态表现，则另走 **路线 B：旧权重迁移＋参数高效微调**。不要一次叠加多轮、RL、蒸馏和 LoMix，否则难以判断哪项有效。

主实验仍按你的要求：**同一 320 train / 80 val / 100 test，300 轮训练，100 test 的 15 个非空模态组合。** 80 val 用于调参与模型选择；最终横向表格是 100 test。当前 test 结果已经被查看，后续改进应如实称为在该内部留出集上的探索性评估；若要做全新确认性结论，需另设独立数据或外层重复划分。

本文件是**待实施计划**，未修改现有网络、未启动训练或新推理。当前结论依据 [代码诊断](01_TEST100_AND_CODE_ANALYSIS.md)；R01–R15 对应 [15 篇文献](02_AGENT_COLLABORATION_15_PAPERS_2025_2026.md)，文献到 MRI 的迁移均需实验验证。

## 1. 首先明确要验证的三层问题

| 问题 | 必须对比什么 | 可以得出的结论 |
|---|---|---|
| 能否处理缺失输入 | Agent 与原 Baseline300 / SemanticMoE 的 15 组合 | 整体缺失输入适应性 |
| 是否比普通 modality dropout 更好 | Agent 与 ModDrop300、ModDropLoss300 | 专家系统在相近训练分布下的附加收益 |
| 是否真的需要 agent 通信 | Agent 与 SemanticMissing300、参数匹配 Local-only | 消息交换的净收益，排除额外参数、局部修正和缺失训练的解释 |

不把“单模态也优于原 baseline”当作跨 agent 通信成功证据：只有一个可用模态时没有同伴，收益来自局部专家、joint 分支、缺失训练或局部修正。也不承诺 15 种组合、所有区域都会超过完整四模态模型；缺失 T1ce 可能丢失 ET 判别信息，算法不能保证还原未观测证据。

### 1.1 必须保留的对照组

| 编号 | Trainer / 配置 | 当前状态 | 下一步与作用 |
|---|---|---|---|
| B0 | `nnUNetTrainer_BraTSAuditBaseline300` | 训练完，100 test×15 完成 | 旧模型压力测试基线 |
| S0 | `nnUNetTrainer_BraTSSemanticMoELoss300` | 训练完，100 test×15 进行中 | 完整模态高分参考 |
| B1 | `nnUNetTrainer_BraTSModDrop300` | 已训练完，有 validation_15m | 增补同协议 test100×15；已有 checkpoint 不重训 |
| B1L | `nnUNetTrainer_BraTSModDropLoss300` | 类已实现，未发现对应训练结果 | 控制 ExclusiveLoss 的影响；300 轮 |
| M0 | `nnUNetTrainer_BraTSSemanticMissing300` | 类已实现，未发现对应训练结果 | missing-aware experts，无通信，最关键对照 |
| A1 | `nnUNetTrainer_BraTSAgentCommLoss300` | 训练完，100 test×15 进行中 | 当前版本 |
| L1 | `nnUNetTrainer_BraTSAgentLocalLoss300` | 类已实现，未发现对应训练结果 | 与 A1 参数匹配，但移除跨 agent 消息 |
| V2 | 计划新增 `nnUNetTrainer_BraTSAgentCommV2Loss300` | 未实现 | 只做 P1 的最小改进版本 |
| V2-L | 计划新增 `nnUNetTrainer_BraTSAgentLocalV2Loss300` | 未实现 | 使用同一初始化、损失与阶段，仅关闭 peer |

已有对照在 [nnUNetTrainer_BraTSModalityAgent300.py](/data02/chujingyi/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSModalityAgent300.py)，不需要重复注册同名类。资源有限时，先 B1 的 test 评估、M0、L1/V2-L，再决定是否扩展其余模型与多 seed。最终若要稳定性结论，至少补 3 个预先固定 seed，并分别报告病例和训练随机性，不能用一次 bootstrap 替代多次训练。

## 2. P0：冻结评估口径，补上真正的通信诊断

### 2.1 等当前推理完整结束再做总表

三模型本次都使用 `checkpoint_best.pth`、相同 100 ID、available_files、TTA、tile_step=0.5。继续维持这组协议，不把一个模型 best 与另一个 final 混用。旧 predictions 摘要与 test15/mask15 分列记录，后者是统一 15 组合表的完整输入行。

新增**独立后处理** `compare_test100_agent_runs.py`，不编辑正在运行的 evaluator。输入多个输出目录，先检查：

- manifest 状态 complete，病例 ID 恰好等于固定 test100 manifest；每模型 1,500 个唯一 case-mask、7,500 个唯一 case-mask-region 行。
- case、mask、region 无重复，无漏项；源 NIfTI、GT、通道和标签映射、TTA、裁剪/归一化协议一致。
- checkpoint 文件及 SHA、训练配置、选择规则分别记录；不同架构的代码 SHA 可以不同，但版本均可追溯。
- ED/NCR 的未定义 Dice、GT 空标签、HD95 单侧为空沿用原规则，保留有效计数，不默默填 0 或 1。

现有 `paired_comparison` 已按病例对齐和重采样，可复用其核心；新脚本增加跨目录合同检查、重复检测和下列聚合指标。报告中固定主要终点，其他分组注明次要分析。

### 2.2 主要终点与完整输入约束

令 `d(i,S,r)` 为病例 i、可用模态集合 S、区域 r 的 Dice，`R={WT,TC,ET}`：

```text
D(i,S) = mean[r∈R] d(i,S,r)
A_missing14 = mean[i] mean[nonempty S, |S|<4] D(i,S)    # 主要终点
A_all15     = mean[i] mean[nonempty S] D(i,S)
A_k         = mean[i] mean[|S|=k] D(i,S), k=1,2,3,4
A_full      = mean[i] D(i,{T1,T1ce,T2,FLAIR})
WorstMask   = min[S] mean[i] D(i,S)
```

同时输出逐区域表、缺 T1ce 子组、病例 Dice 第 10 百分位、Dice<0.5 数量与 ED/NCR 互斥类指标。`WorstMask` 是最差组合均值，不能与“每例最差组合再平均”混称一个指标。GT 缺失的次要类别必须记录实际分母；联合主指标采用当前 100 test 均有定义的 WT/TC/ET。

模型差值按病例成组 bootstrap 10,000 次，同一病例的全部 15 模式与全部区域一起重采样。主要比较是 V2−M0、V2−V2-L；B0 和 S0 是补充参照。

完整四模态退步要单列，不能用 missing14 的大增益掩盖。可在 val 上预先固定容忍阈值 ε（例如 0.3 个百分点只是候选，不是已认可标准），选择满足完整输入约束且 missing14 最好的 checkpoint；阈值、指标、候选 checkpoint 时间点在看新结果前写入配置。若没有模型满足约束，就报告 trade-off，不临时改规则宣布成功。

### 2.3 当前 best 的选择存在目标差异

现有在线 validation 是完整输入 patch 绿线，`checkpoint_best` 不是按 100 test 或完整 val×15 的 missing14 最优选出来的。当前三模型保持既定 best 协议即可；V2 可另设置固定 epoch 候选（例如 200/250/275/300），仅用 80 val 的同一 15 组合协议选 checkpoint。不能对 test 的每个 mask 各选一个 best epoch，再称为一个统一模型。

### 2.4 需要增加的诊断字段

| 字段 | 实现位置与含义 | 验证重点 |
|---|---|---|
| `residual_rms` | 直接计算 `RMS(z_refined−z_local)`，逐病例、模态、区域 | 不能用两个 RMS 相减 |
| `relative_residual` | 上述值除以 `RMS(z_local)+eps` | 确认尺度及不同 agent 的修正强度 |
| `prob_delta_l1` | `mean(abs(sigmoid(z')−sigmoid(z)))` | 即便硬 Dice 不变也能发现概率变化 |
| `refine_gain` | local 与 refined 的 BCE、Dice、FP/FN 差值 | 修正是否有益，是否只改变背景 |
| `peer_gain` | 保持输入与局部状态不变，完整消息 vs no-peer | 分离跨 agent 与 local correction |
| `edge_grad_rms` | Q/K、value、correct、gate 分组；除参数数目平方根 | 不用一个总梯度范数概括学习情况 |
| `attention_entropy` | 按 k、接收者、区域分组，含 null 使用率 | k=1 无 peer 单列，不填假的 entropy |
| `per_round_gain` | 每轮后的分割误差、时延、峰值显存 | 多轮是否值得代价 |

先在训练 batch 和固定的若干 val patch 验证，再做完整 val 病例干预；保持患者级平均，避免大图或更多 patch 的患者主导统计。允许发现“通信无益”或“某模态消息有害”，不要把门控强制调成预期热图。

## 3. P1：先解决修正分支的可学习性

### 3.1 只改变残差初始化，保留恒等起点

当前 `tanh(ρ)=0` 与修正头最后层小随机权重组合，通信初期对上游的梯度弱。建议在独立 V2 模块做第一项消融：

```text
z'_m = z_m + γ · C_m(h_m, message_m, disagreement_m)
γ = 0.1（首个实验固定为非零常数）
C_m 最后一层 weight=0，bias=0
```

这样初始输出严格等于局部预测，第一步先训练最后层，随后上游逐步得到梯度。**不要同时把 γ 和最后层都置零**。0.1 是待验证起点，不是论文给出的 BraTS 最优值；先保持固定 γ 隔离初始化因素，再另测可学习有界 γ。验收必须看实际优化若干步后残差、上游参数更新与 val loss，而非要求第一步所有上游梯度非零。

先保持现有 0/50/100 阶段与采样，以便比较。新模块不要复用旧参数键偷偷改变旧 checkpoint 的语义；明确 `architecture_version=2`。

日志中把局部修正与 peer 修正明确分开：对同一个头 C，定义 `δ_local=C(h,0,0)`、`δ_peer=C(h,message,disagreement)−C(h,0,0)`。它们相加仍等于原修正头输出；k=1 时 peer 项严格为零，但可以保留局部修正。该分解可先只用于诊断，避免额外前向影响主训练预算。

### 3.2 对修正后的每个可用 agent 直接监督

保留现有最终 ExclusiveLoss + deep supervision 与局部专家监督。增加规范化后的 refined 辅助项：

```text
L_seg_nonneg(z,y) = BCEWithLogits(z,y) + [1 − SoftDice(sigmoid(z),y)]
L_ref = mean[b] (1/|S_b|) Σ[m∈S_b] L_seg_nonneg(z'_b,m, y_b)
L_v2 = L_current + λ_ref(t) · L_ref
```

从通信启用时用 10–20 轮把 `λ_ref` 从 0 ramp 到 0.1，作为预先固定的首轮候选。逐病例再除可用专家数，避免四模态样本获得四倍辅助损失；忽略标注区域的处理沿用现有约定。V2-L 必须加同样辅助项，防止把辅助监督收益误算为消息收益。

可选的第二项损失消融才是：

```text
L_gain = mean[b,m 有 peer] relu(
    L_seg_nonneg(z'_with_peer, y)
  − stopgrad(L_seg_nonneg(z'_without_peer, y))
  + δ)
```

默认候选 `δ=0`，低权重，例如 0.02；无 peer 时该项严格为 0。基准应是同一局部修正头、同一输入的 no-peer 结果，不能拿另一个模型结果替代。此项只是避免消息明显恶化的软约束，不保证非负 Dice 增益；首版可保持关闭，避免过早增加计算和让模型仅学会忽略消息。

### 3.3 如梯度仍弱，再单独测试通信学习率

为新增通信参数建单独优化器参数组；候选 LR multiplier=2，必要时才比较 5。保留 backbone/expert 原 LR，通信激活时对其参数组 warmup，随后按预定义曲线衰减。记录每组实际 LR，确保每个参数只出现一次。

需要检查 nnU-Net 的 PolyLR 更新是否覆盖每个 param group，不能设置 multiplier 后又被 scheduler 写回相同 LR。resume 时保存组名称、倍率、启用轮次及 optimizer momentum 状态，不重新初始化整个优化器。P1 初始化、直接监督、LR 三项分步记录消融，不把三项一起开启后称为已定位根因。

### 3.4 P1 的通过条件

工程上：残差不再长期数值近零；Q/K、value、correction 在适用 k 下发生有限、可重复的参数更新；无 NaN/AMP 异常；无 peer 时消息路径不产生伪通信。

方法上：在固定 val 病例上比较 V2 与 V2-L、M0 的 missing14 和 peer_gain，并报告区间与负收益比例。只有训练 loss 降低、attention 非均匀或梯度变大都不足以说明改进。若仍无额外收益，优先保留更简单的 M0，而不是继续堆模块。

## 4. P2：让接收者能选择并拒绝信息

文献线索：R02 GHG 的需求驱动协作，R06 CXRAgent 的证据验证，R07/R09 的动态图，R10 ECON 的条件信任。

### 4.1 解决双模态 softmax 的退化

当前 k=2 时接收者只有一个同伴，softmax 恒为 1。两个可选方案先二选一：

| 方案 | 公式／实现 | 优点与代价 |
|---|---|---|
| null peer（优先） | softmax 对 `[可用同伴分数, null_score]`；null value=0 | k=2 仍可学习“接收或拒绝”，k=1 只剩 null，真实消息为 0 |
| 独立边门 | `g_m←n,r=sigmoid(f(h_m,h_n,quality,mask))`，按规定分母聚合 | 每条边独立可拒绝，但必须控制不同 k 的消息幅度 |

null 是不接收动作，不是伪造的缺失模态专家。只有存在的 sender 与 receiver 才计算边，缺失模态权重严格 0；绝不能把缺失编码为一个带可学习图像证据的 token 后声称“只看可用输入”。

### 4.2 保留小区域需求，避免全局平均掩盖 ET

每个 agent 为 WT/TC/ET 生成预测区域加权 token，例如：

```text
p_m,r = sigmoid(resize(z_local_m,r))
token_m,r = Σ[v] p_m,r(v) · h_m(v) / (Σ[v] p_m,r(v) + eps)
```

同时保留背景/全局 token、区域占比和熵等特征；没有稳定前景时回退至全局 token。首个实验可对池化权重 `p` stop-gradient，先稳定消息网络；前向的所有特征来自图像与模型预测，不能用 GT mask 生成测试 token。

value 继续保留约 1/8 的空间张量。若质量门需要空间分辨率，先做低分辨率 gate 并上采样，不在 `128×160×112` 全分辨率做稠密体素 attention。训练期用实际误差或修正收益监督 reliability，推理时只输入预测特征；低熵本身不等于可靠。

### 4.3 availability / quality 条件化融合 β

已有 `SemanticMissingBeta300` 原型以 mask 与图像均值为输入；Z-score 后全局均值常接近零，质量信息有限。后续可改为 `mask + 区域置信度 + disagreement + 区域存在概率`，使用零初始化增量让初始 β 等于旧值。单独比较固定 β 与条件 β，不把它与新的通信图合并为一个无法拆解的实验。

## 5. P3：最多先做两轮有状态协作

文献线索：R04 LVAgent、R03 MAGRPO；结构共享空间可参考 R14 GauDP。

```text
h_m^0, z_m^0 = 单模态专家(x_m)
for t in {0, 1}:
    根据 h^t, z^t, availability 重新生成区域需求与可信度
    根据上一轮全部 agent 状态同步生成消息（不是顺序就地覆盖）
    h_m^(t+1) = 小型 ConvGRU/残差状态更新(h_m^t, message_m^t)
    z_m^(t+1) = z_m^t + γ_t · correction(h_m^(t+1), disagreement^t)
用最终 logits 做融合，并记录每轮输出和损失
```

共享轮间参数，先限制为 T=2；T=1 必须是同一套权重结构的控制。每轮通信读取的是前一轮更新状态，不能对静态 `h^0,z^0` 重复调用后宣称多轮协商。另配相同轮数但无 peer 的 local-only，排除额外局部深度的影响。先固定轮数，再考虑学习停止；保存最大轮数与推理阈值，避免 test 后选不同停止规则。

当两轮没有可靠收益或耗时明显增长时，回到一轮。四个 CNN 模态 agent 已能实现观察、状态、消息和修正，没有必要接入外部 LLM API 才能称为 agent。

## 6. 路线 B：真正从已有高分 SemanticMoE 微调

文献依据：[R01 CoPEFT](https://ojs.aaai.org/index.php/AAAI/article/view/34502)。本路线适合“保住现在四模态表现，再扩展缺失能力”，与纯 300 轮从头训练分开报表。

### 6.1 显式迁移与阶段安排

1. 固定 SemanticMoELoss300 的一个来源 checkpoint（建议与本次 test15 相同的 best，完整记录 SHA 和选择规则），迁移 joint、四专家、router、β；结构不兼容键逐项列出。
2. 通信残差恒等初始化，四模态输入初始输出应与来源模型在容差内一致；缺失输入改用显式 mask 与稀疏专家。
3. 适配初期冻结旧编码器和主要专家参数，只训练通信、条件路由/β 等新模块；随后根据 val 再解冻高层 decoder，使用较小 LR。
4. 与“同样来源权重、同样冻结解冻策略、同样更新次数、无通信”的 M0-FT 比较。不要只拿微调模型和从头训练 M0 比较。

可先做 10–20 轮小规模可学习性检查，再预先固定 50 或 100 轮适配预算；这些是计划候选，不是已经执行的结果。如果选择再训练 300 轮，总预算必须标为“300 轮预训练＋300 轮适配”，不能藏掉预训练成本。

### 6.2 缺失鲁棒性与完整输入保持

第一轮仍使用相同 cardinality sampling 以隔离微调机制；若完整输入下降再单独评估 `P(k=4)=0.5，P(k=1)=P(k=2)=P(k=3)=1/6`。所有匹配对照使用同分布，不拿采样收益冒充通信收益。

可选冻结的完整输入 teacher 保持项只在训练病例上计算：完整输入约束用于防遗忘；缺失 student 的蒸馏需按 teacher 可靠性降权，并以真实标签监督为主，避免迫使缺失 T1ce 的模型复制不具备依据的 ET 置信度。验证与 test 时不运行 teacher、不读取隐藏模态。

若每次训练都额外计算 full view + masked view，即使仍叫 300 epochs，FLOPs 与样本前向次数已经增加。报告 optimizer steps、full/masked views、GPU 小时和峰值显存，匹配对照也使用同等双视图策略。

## 7. LoMix 和 RL 的位置

LoMix 当前关闭，与当前 A1 的退步没有直接关系。它可作为独立的 decoder 多尺度监督消融，先复用现有类和日志，再评估 V2+LoMix；不要期待它自动修复近乎不起作用的通信分支，也不要同时把专家 logits、通信轮次与 decoder scales 都叫作 deep supervision 的同一维度。

RL 放在最后：仅当存在离散连边选择、轮次停止等不可微动作，而且可微基线已显示真实收益时再考虑。R03 MAGRPO、R07 Puppeteer、R15 VIKI-R 提供联合回报与编排的参考。候选 reward 可包含训练病例修正增益减去通信成本；训练策略不能使用 100 test 标签或 test 排名。先用密集分割误差训练小型 critic/质量头，避免一开始只依赖稀疏、阈值化 Dice 奖励。

## 8. 文件级实现清单

根目录仍为 `/data02/chujingyi/nnUNet`。以下是**建议新增／后续扩展**，本报告没有创建这些模型文件：

| 文件 | 职责 | 首批验收 |
|---|---|---|
| `nnunetv2/utilities/brats2021_audit/agent_v2_blocks.py` | 恒等初始化修正头，后续 null peer、区域 token | 初始输出一致；k=1 无真实消息；k=2 门可学习 |
| `nnunetv2/utilities/brats2021_audit/agent_v2_network.py` | 显式状态、round outputs、local/peer 分离 | 仍接受 `forward(x, return_aux=False, *, modality_mask=...)` |
| `nnunetv2/utilities/brats2021_audit/agent_v2_losses.py` | 按病例/可用专家归一化 refined loss；可选 gain loss | 不随 k 放大权重；空 peer 为零；有限梯度 |
| `nnunetv2/utilities/brats2021_audit/agent_v2_trainer.py` | 300 轮主路线、分组 LR、阶段与 resume 合同 | 固定 seed 的 mask 流可恢复；组 LR 不被覆盖 |
| `nnunetv2/utilities/brats2021_audit/agent_v2_diagnostics.py` | 真残差、每轮增益、消息干预、性能统计 | 能区分无修正、局部修正、跨 agent 增益 |
| `nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentV2Loss300.py` | 独立可发现 trainer 与 local-only 消融 | 不覆盖 A1 类名和既有 checkpoint 目录 |
| `scripts/brats2021_audit/compare_test100_agent_runs.py` | 独立完整性/协议检查和病例配对统计 | 重复、漏 mask、混 cohort、混 TTA 时失败 |
| `scripts/brats2021_audit/analyze_agent_contributions.py` | 汇总 router、β、attention、反事实贡献 | 每种指标名称、分母和患者数明确 |

保留当前 `missing_predictor.py` 的 available_files 入口和显式 mask API，输入文件只有一个模态时仍能工作。缺失通道在归一化／增强之后再次按 mask 精确置零；不能只检测某个 patch 是否全零来认定临床缺失，因为真实存在的模态也可能出现全零背景 patch。

当前运行会检查源码指纹，新实现应在独立 checkout／版本或当前推理完成后落地，输出使用新 trainer 目录。旧数据、旧 checkpoint、旧 test15 输出保留可追溯性。涉及迁移时复用已有转换工具的思想并升级 schema，不用 `strict=False` 默默吞掉未知键。

## 9. 必要验证与停止条件

| 层次 | 验证内容 | 不通过时的处理 |
|---|---|---|
| 15 masks | 所有非空 mask；输入中缺失通道任意改变不影响输出；全缺失明确拒绝 | 先修 mask/NaN，不开始长训练 |
| 稀疏计算 | 缺失专家确实不执行；其参数不因空样本被误计入辅助均值 | 修子 batch、loss 分母和日志 |
| 恒等初始化 | V2 初始 refined=local；迁移路线四模态初始输出≈来源 checkpoint | 修 state_dict 和输出缩放 |
| 真优化 | 多步 optimizer 后头、value、门参数实际更新；适用 k 下有 Q/K 信号 | 不以“backward 无异常”作为通过 |
| 消息语义 | k=1 peer residual=0；k=2 null/gate 有梯度；local-only 没有跨 agent 依赖 | 修边构造与干预实现 |
| 多轮 | 第二轮读取更新状态；共享权重；同步更新；round count 入 checkpoint | 保留 T=1 对照 |
| 数值与资源 | 实际 patch `128×160×112`、batch=2、AMP，至少若干 train/val step | 显存不足先降消息分辨率，不偷偷缩小主模型 patch |
| 可恢复 | epoch 边界续训保存 stage、mask step、LR 组、momentum、随机配置 | 修 checkpoint contract |
| 预处理 | 仅可用模态决定预处理；GT/输出几何一致；TTA 同步 mask | 修数据路径，避免隐藏模态泄漏 |
| 统计完整性 | test100×15×5 唯一键与协议通过，再生成主表 | 保持未完成状态，不填充缺失结果 |

先做可学习性小实验，检查训练与 val；不在十几轮时宣布最终精度优越。通过后才投入 300 轮 M0/V2/V2-L 及稳定性验证。结果没有超过 M0 时，结论应是“本通信机制未提供额外收益”，仍可保留已经证明有效的缺失模态专家模型。

## 10. 需要交付的结果表和贡献图

1. **主表：100 test ×15 mask ×WT/TC/ET**，各模型一列组；另列 all15、missing14、k 分组、完整输入和病例配对 CI。
2. **区域融合热图：15×4×3**，明确通道顺序 T1/T1ce/T2/FLAIR。存在专家权重和为 1、缺失专家为 0；单模态权重=1 是结构约束，不是学到的偏好。另绘 β 或 `β·w`，避免忽略 joint 的份额。
3. **通信图：receiver×sender×region**，按 mask 分开；null 权重独立展示，k=1 不画虚假同伴边。与融合 router 热图分开。
4. **反事实贡献图：**固定输入删除某 agent 的输出、固定输入删除其发送消息、真正移除输入模态，三类干预分别报告 ΔDice、ΔBCE、FP/FN。保持 joint 输入不变的消息干预才针对通信；改变输入会同时改变 joint、裁剪和预处理。
5. **局部专长表：**每个单模态专家对 ED/NCR/ET 的 Dice、校准与低分尾部；不能仅由 WT/TC/ET router 推断 ED 能力，也不硬编码“哪个专家必须胜出”。

删除消息时明确是把该边 value 置零且保留原 attention，还是删除 sender 后重新归一化；两者回答不同问题，建议先分别报告。外层“移除输入模态”利用现有 15 组合即可得到所有非空集合间的边际差值；空集合没有评估，不能把这些差值直接冒称精确 Shapley 值。

目前可合理观察的是 T1ce 更偏 TC/ET、FLAIR 更偏 WT；你希望看到的 ED 优势应由 ED 互斥指标与消息/输入干预进一步检验。热图不是预设答案，允许不同病例、组合和区域有不同贡献。

## 11. 后续命令示例（本次未运行）

下面只为已训练好的 ModDrop300 增加同协议 test100×15，不涉及重新训练。应在当前 GPU 推理空闲且源码版本保持兼容时执行；输出目录是该模型独立的 `test100_15_modalities`。

```bash
cd /data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
/database2/chujingyi_env/lightmunet/bin/python scripts/brats2021_audit/evaluate_15_modalities.py \
  --dataset 137 \
  --trainer nnUNetTrainer_BraTSModDrop300 \
  --fold 0 --split test --checkpoint checkpoint_best.pth --masks all15 \
  --manifest /data02/chujingyi/brats_dataset_audit/test100_four_modalities_manifest.json \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs \
  --output /data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSModDrop300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities
```

不加 `--disable-tta`，以匹配当前三个模型。若已有部分输出，先核对 manifest 的代码、checkpoint、cohort 与协议再续跑；不要通过删除合同文件绕过断点检查。V2 尚未实现，因此不提供假装可以立即运行的 V2 训练命令。

## 12. 实施顺序与文献对应

| 顺序 | 交付物 | 优先参考 | 进入下一步的依据 |
|---|---|---|---|
| 0 | 完整 test100 比较＋ModDrop 评估＋M0/L1 对照 | R13 的分布/泛化区分 | 知道收益来自缺失训练还是协作 |
| 1 | V2 恒等初始化、refined 监督、真残差诊断 | R02、R03 | 验证修正能学且 val peer_gain 有用 |
| 2 | null peer、区域需求与可靠性 | R06、R07、R09、R10 | 能拒绝坏消息，双模态也可学习信任 |
| 3 | 两轮状态更新及成本分析 | R04、R14 | 第二轮相对同参数局部控制有增益 |
| B | 旧 Semantic checkpoint 的参数高效适配 | R01 | 独立预算下保留四模态并提高 missing14 |
| 后续 | 泛化划分、LoMix、必要时离散 RL | R05、R08、R11、R12、R15 | 前述最小协作方案已成立 |
