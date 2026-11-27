# 公平比较：ModDrop、SemanticMissing 与 Agent 的关系

## 直接回答你的问题

**ModDrop300 的定位是正确的：它保留四通道 nnU-Net 主干，使用与 AgentComm 相同的缺失模态训练流程，是缺失模态任务的基础 baseline。** 但它没有 ExclusiveLoss，所以与 AgentComm 的差别同时包含损失、专家结构和通信，不能把全部提升都写成 agent 通信的收益。

**SemanticMissing300 也是正确且必要的设计：它在同一缺失训练框架中加入与原 SemanticMoE 同类的四个单模态专家、区域路由融合和 ExclusiveLoss，同时关闭通信。** 它与 ModDrop300 有结构和损失差别；与原 SemanticMoELoss300 的主要差别是支持显式 availability、缺失模态采样和只运行存在的专家。你正在训练它，正好可以补上“是否真的需要通信”的关键对照，不需要因此中断或重跑。

这里的“同类专家”指结构继承，不是读取旧 SemanticMoE 的已训练权重。现有实验记录均为 `from_scratch`。

## 推荐的比较链

| 模型 | 四通道 joint nnU-Net | 缺失训练 | ExclusiveLoss | 四个模态专家＋区域融合 | peer 通信 | 主要角色 |
|---|---|---|---|---|---|---|
| AuditBaseline300 | 有 | 无 | 无 | 无 | 无 | 原完整输入 baseline，缺失压力测试 |
| SemanticMoELoss300 | 有 | 无 | 有 | 有 | 无 | 原完整输入高分模型 |
| ModDrop300 | 有 | 有 | 无 | 无 | 无 | 缺失训练 baseline |
| ModDropLoss300 | 有 | 有 | 有 | 无 | 无 | 隔离 ExclusiveLoss 后的主干对照 |
| SemanticMissing300（M0） | 有 | 有 | 有 | 有 | 无 | missing-aware MoE，对通信最关键 |
| AgentLocalLoss300（L1） | 有 | 有 | 有 | 有 | 无，保留局部修正头 | V1 参数匹配对照 |
| AgentCommLoss300（A1） | 有 | 有 | 有 | 有 | 有 | 当前 agent |

因此可以展示“Agent 相对 ModDrop baseline 提升”，同时用下面的消融解释来源：

```text
ModDrop → ModDropLoss                  # 损失增益
ModDropLoss → SemanticMissing          # 模态专家/路由及其辅助监督增益
SemanticMissing → AgentComm           # 添加修正模块的收益
AgentLocal → AgentComm                # 排除局部修正/额外参数后，peer 消息的收益
```

专家辅助监督随专家结构引入，本身也是该方法的一部分；不要声称 ModDrop 与带专家模型的所有 loss 项完全相同。只要公共训练设置一致、这些差异作为明确消融因素，就可以公平比较。

## 已核对的共同训练设置

从三个实验的 `debug.json`、`agent_experiment.json`、`audit_experiment.json` 核对，证据保存于 [fairness_settings.json](fairness_settings.json)。

| 设置 | ModDrop300 / SemanticMissing300 / AgentCommLoss300 |
|---|---|
| 数据划分 | 同一 fold 0：320 train / 80 val，100 test 独立留出 |
| 训练预算 | 300 epochs ×250 iterations = 75,000 次优化器迭代；每轮 50 次在线 validation |
| patch / batch | 128×160×112 / 2 |
| 优化器 | SGD，lr=0.01，momentum=0.99，Nesterov=True，weight_decay=3e−5 |
| 学习率 | 原 nnU-Net PolyLR，300 steps |
| 随机性 | seed=0，joint encoder/decoder 初始 SHA 相同，seed_per_logical_batch_v1；train/val workers=12/6 |
| 采样 | epoch 0–49 全模态；50–299 先均匀采样 k=1/2/3/4，再在对应组合内采样 |
| 空间/强度增强 | 同一公共数据加载与增强代码；前景过采样 0.33 |
| 缺失识别 | 显式四位 modality mask；增强后按 mask 置零 |
| 初始化 | 均从头训练，没有旧 MoE 预训练预算 |
| 测试 | 100 test×15，available_files，TTA 开，tile step=0.5，checkpoint_best.pth |

“阶段一致”针对适用模块：ModDrop 没有专家和通信，epoch 50/100 不存在对应模块可以打开；专家模型 epoch 50 开始融合，Agent epoch 100 开始修正。这个区别来自架构，不是给 baseline 少训练了 50 或 100 轮。

相同 epoch 不代表相同参数量、FLOPs 或 GPU 小时，应另外报告成本；但此次 V2 没有增加训练视图、改 patch 或延长总步数。主比较保持从头训练，旧权重微调不混入同一预算表。

## 已完成 test100×15 的实测结果

四个输出目录均为 complete；逐模型检查了 100×15×5=7,500 个唯一病例/组合/区域键、原始输入与 GT 指纹、标签、TTA、tile step 和 checkpoint 选择文件名。表中“三区域均值”是 WT/TC/ET 等权，组合等权，不把 1,500 条 case-mask 当独立患者。

| 模型 | all15 三区域均值 | missing14 三区域均值 | 四模态三区域均值 |
|---|---:|---:|---:|
| Baseline300 | 53.6629 | 50.9674 | 91.3998 |
| SemanticMoE300 | 47.8931 | 44.7536 | 91.8463 |
| ModDrop300 | 83.5190 | 82.9631 | 91.3025 |
| AgentComm300 | 83.9535 | 83.4091 | 91.5751 |


AgentComm 对 ModDrop 的 **missing14 平均提升 +0.4460 个百分点，病例配对 bootstrap 95% CI [+0.2182,+0.6802]**；all15 为 +0.4345 [+0.2082,+0.6684]。完整四模态提升 +0.2727，但区间 [−0.1726,+0.7000] 跨 0。区间基于一次训练、100 病例、10,000 次重采样，不能替代多 seed。

目前 Agent 的 15 个组合的三区域均值都高于 ModDrop；逐区域则为 WT 15/15、TC 11/15、ET 14/15，因此不能写成“所有组合的每个区域都提升”。下面是组合差值：

| 可用模态 | WT Δ百分点 | TC Δ百分点 | ET Δ百分点 | 三区域均值 Δ百分点 |
|---|---:|---:|---:|---:|
| T1 | +1.1904 | +1.4665 | +1.7339 | +1.4636 |
| T1ce | +0.2202 | -0.2130 | +0.4462 | +0.1511 |
| T2 | +0.4532 | +0.7803 | +0.2069 | +0.4801 |
| FLAIR | +0.3135 | +0.4270 | -0.1769 | +0.1879 |
| T1+T1ce | +0.6708 | +0.0076 | +0.7077 | +0.4620 |
| T1+T2 | +0.2532 | +0.5133 | +0.6293 | +0.4653 |
| T1+FLAIR | +0.6621 | +1.3931 | +1.0142 | +1.0231 |
| T1ce+T2 | +0.3403 | -0.3762 | +0.1088 | +0.0243 |
| T1ce+FLAIR | +0.6706 | +0.1520 | +0.2079 | +0.3435 |
| T2+FLAIR | +0.4069 | +0.8688 | +0.5079 | +0.5945 |
| T1+T1ce+T2 | +0.1516 | -0.3076 | +0.2566 | +0.0335 |
| T1+T1ce+FLAIR | +0.6076 | +0.2804 | +0.4030 | +0.4303 |
| T1+T2+FLAIR | +0.5530 | +0.5459 | +0.4668 | +0.5219 |
| T1ce+T2+FLAIR | +0.3112 | -0.2746 | +0.1521 | +0.0629 |
| T1+T1ce+T2+FLAIR | +0.4460 | +0.1030 | +0.2691 | +0.2727 |


相对原完整模态 SemanticMoE，Agent 的完整输入稍低，但缺失情况下明显更稳。最主要的分布适应收益，ModDrop 自身已经实现；Agent 在强一点的缺失训练 baseline 上仍有较小的整体收益。这是继续研究的依据，**通信的独立贡献仍要等 SemanticMissing 和 Local-only**。

完整 WT/TC/ET/ED/NCR 表、k 分组与逐区域置信区间见 [results_test100/RESULTS.md](results_test100/RESULTS.md)、[summary.csv](results_test100/summary.csv)、[by_mask.csv](results_test100/by_mask.csv)、[paired_vs_reference.csv](results_test100/paired_vs_reference.csv)。SemanticMissing 尚在训练，没有伪造其完成成绩。

## 后续必须固定的比较口径

本批次继续统一 best checkpoint，使用相同的完整输入在线 val 指标选择；不是在 test 上挑选 best。若以后按 missing14 验证指标选模型，必须对所有匹配对照使用相同选择规则；不要每种 test 组合各选一个 checkpoint。100 test 继续用于你要求的结果比较，80 val 用于开发与选择超参数。

V2 改动中的新增辅助损失是明确消融变量：用 Init-only、Aux-only、两者组合和相同损失的 Local-only 拆分。不能一边改采样、延长训练、换初始化来源，一边把差异全叫“架构优化”。
