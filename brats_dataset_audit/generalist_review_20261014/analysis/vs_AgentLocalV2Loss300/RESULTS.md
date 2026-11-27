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

参照模型：`AgentLocalV2Loss300`；病例 bootstrap 10,000 次，seed=20261014。

| 比较 | 分组 | 三区域均值差（百分点） | 95% CI |
|---|---|---:|---|
| ModDrop300 − AgentLocalV2Loss300 | all15 | -0.3735 | [-0.5766, -0.1794] |
| ModDrop300 − AgentLocalV2Loss300 | missing14 | -0.3829 | [-0.6014, -0.1824] |
| ModDrop300 − AgentLocalV2Loss300 | full | -0.2410 | [-0.4964, +0.0365] |
| ModDropLoss300 − AgentLocalV2Loss300 | all15 | -0.1725 | [-0.3771, +0.0323] |
| ModDropLoss300 − AgentLocalV2Loss300 | missing14 | -0.1731 | [-0.3896, +0.0439] |
| ModDropLoss300 − AgentLocalV2Loss300 | full | -0.1633 | [-0.3422, +0.0167] |
| SemanticMissing300 − AgentLocalV2Loss300 | all15 | -1.5646 | [-2.0167, -1.1612] |
| SemanticMissing300 − AgentLocalV2Loss300 | missing14 | -1.6354 | [-2.1047, -1.2188] |
| SemanticMissing300 − AgentLocalV2Loss300 | full | -0.5726 | [-0.9883, -0.1293] |
| AgentCommLoss300 − AgentLocalV2Loss300 | all15 | +0.0610 | [-0.1932, +0.2952] |
| AgentCommLoss300 − AgentLocalV2Loss300 | missing14 | +0.0631 | [-0.1960, +0.3046] |
| AgentCommLoss300 − AgentLocalV2Loss300 | full | +0.0317 | [-0.1997, +0.2659] |
| AgentCommV2Loss300 − AgentLocalV2Loss300 | all15 | -0.0615 | [-0.2285, +0.1260] |
| AgentCommV2Loss300 − AgentLocalV2Loss300 | missing14 | -0.0716 | [-0.2472, +0.1215] |
| AgentCommV2Loss300 − AgentLocalV2Loss300 | full | +0.0802 | [-0.0697, +0.2657] |

完整逐组合表见 `by_mask.csv`；各区域/模态数量的差值及区间见 `paired_vs_reference.csv`。
协议相同不等于训练方法完全相同：ExclusiveLoss、专家分支与通信必须按训练元数据分别解释。
多个次要比较未做多重比较校正；本报告没有依据 test 重新选择 checkpoint。
