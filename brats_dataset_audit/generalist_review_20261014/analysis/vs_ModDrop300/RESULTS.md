# 完整 test100×15 比较

单位：Dice ×100。以下按组合等权，病例配对；不代表通信因果收益。

| 模型 | 分组 | WT | TC | ET | 三区域均值 |
|---|---|---:|---:|---:|---:|
| ModDrop300 | all15 | 88.3810 | 85.1973 | 76.9788 | 83.5190 |
| ModDrop300 | missing14 | 88.1444 | 84.6360 | 76.1088 | 82.9631 |
| ModDrop300 | full | 91.6943 | 93.0550 | 89.1580 | 91.3025 |
| ModDropLoss300 | all15 | 88.4967 | 85.4410 | 77.2224 | 83.7200 |
| ModDropLoss300 | missing14 | 88.2610 | 84.8923 | 76.3652 | 83.1729 |
| ModDropLoss300 | full | 91.7964 | 93.1217 | 89.2223 | 91.3801 |
| SemanticMissing300 | all15 | 87.6222 | 83.9414 | 75.4201 | 82.3279 |
| SemanticMissing300 | missing14 | 87.3546 | 83.3242 | 74.4528 | 81.7106 |
| SemanticMissing300 | full | 91.3683 | 92.5816 | 88.9626 | 90.9708 |
| AgentCommLoss300 | all15 | 88.8644 | 85.5550 | 77.4410 | 83.9535 |
| AgentCommLoss300 | missing14 | 88.6304 | 85.0120 | 76.5848 | 83.4091 |
| AgentCommLoss300 | full | 92.1403 | 93.1580 | 89.4271 | 91.5751 |
| AgentCommV2Loss300 | all15 | 88.7373 | 85.4694 | 77.2864 | 83.8310 |
| AgentCommV2Loss300 | missing14 | 88.4964 | 84.9165 | 76.4102 | 83.2744 |
| AgentCommV2Loss300 | full | 92.1093 | 93.2092 | 89.5527 | 91.6237 |
| AgentLocalV2Loss300 | all15 | 88.8444 | 85.5183 | 77.3148 | 83.8925 |
| AgentLocalV2Loss300 | missing14 | 88.6101 | 84.9699 | 76.4580 | 83.3460 |
| AgentLocalV2Loss300 | full | 92.1242 | 93.1958 | 89.3104 | 91.5435 |

参照模型：`ModDrop300`；病例 bootstrap 10,000 次，seed=20261014。

| 比较 | 分组 | 三区域均值差（百分点） | 95% CI |
|---|---|---:|---|
| ModDropLoss300 − ModDrop300 | all15 | +0.2010 | [+0.0169, +0.4024] |
| ModDropLoss300 − ModDrop300 | missing14 | +0.2098 | [+0.0187, +0.4183] |
| ModDropLoss300 − ModDrop300 | full | +0.0777 | [-0.1463, +0.3199] |
| SemanticMissing300 − ModDrop300 | all15 | -1.1911 | [-1.5935, -0.7980] |
| SemanticMissing300 − ModDrop300 | missing14 | -1.2525 | [-1.6568, -0.8633] |
| SemanticMissing300 − ModDrop300 | full | -0.3316 | [-0.8851, +0.2756] |
| AgentCommLoss300 − ModDrop300 | all15 | +0.4345 | [+0.1976, +0.6734] |
| AgentCommLoss300 − ModDrop300 | missing14 | +0.4460 | [+0.2083, +0.6868] |
| AgentCommLoss300 − ModDrop300 | full | +0.2727 | [-0.1607, +0.6961] |
| AgentCommV2Loss300 − ModDrop300 | all15 | +0.3120 | [+0.1086, +0.5281] |
| AgentCommV2Loss300 − ModDrop300 | missing14 | +0.3113 | [+0.0953, +0.5311] |
| AgentCommV2Loss300 − ModDrop300 | full | +0.3213 | [+0.0467, +0.6366] |
| AgentLocalV2Loss300 − ModDrop300 | all15 | +0.3735 | [+0.1794, +0.5766] |
| AgentLocalV2Loss300 − ModDrop300 | missing14 | +0.3829 | [+0.1824, +0.6014] |
| AgentLocalV2Loss300 − ModDrop300 | full | +0.2410 | [-0.0365, +0.4964] |

完整逐组合表见 `by_mask.csv`；各区域/模态数量的差值及区间见 `paired_vs_reference.csv`。
协议相同不等于训练方法完全相同：ExclusiveLoss、专家分支与通信必须按训练元数据分别解释。
多个次要比较未做多重比较校正；本报告没有依据 test 重新选择 checkpoint。
