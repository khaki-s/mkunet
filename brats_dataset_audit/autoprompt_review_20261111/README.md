# 模型对照、val80困难病例与自动提示代码

> 2026-11-13：本目录的随机初始化自动提示网络已停用并归档；模型对照、val分析及历史结果仍保留。新的预训练基础模型方案见 [foundation_autoprompt_20261113](../foundation_autoprompt_20261113/README.md)。不要继续执行旧自动提示教程。

2026-11-11。本轮保持原320train / 80val / 100test划分，未改动已出结果的模型类，未启动正式训练。

| 用户问题 | 交付 |
|---|---|
| 独立小Generalist vs SharedJoint：输入、loss、反传、权重 | [代码对照](model_comparison/01_独立小G与SharedJoint_代码及权重对照.md) |
| 附件样式专家权重图 | [专家内部w](model_comparison/routing_conditional.png)、[含beta和主干旁路的有效路径](model_comparison/routing_effective_paths.png)、[全模态紧凑图](model_comparison/fullmodality_coefficients.png)；同目录有PDF/SVG/CSV |
| 原WT/TC/ET任一70–80%的病例，0/1/3/5结果 | [完整三组表格](val_results/01_低Dice病例结果.md)、[浏览器版](val_results/readable_tables.html)、[CSV](val_results/joint_WT_TC_ET_percent.csv) |
| 2025–2026自动提示文献与开源类 | [论文与源码核验](03_自动提示论文与源码核验.md)、[仓库SHA](repository_source_audit.json) |
| 冻结大模型、仅训练自动提示网络 | [实现原理与边界](04_自动提示实现与实验方案.md) |
| 用户需要执行什么 | [逐步教程](05_逐条执行教程.md)、[逐条命令TXT](逐条执行命令.txt) |

代码入口：[auto_prompt.py](/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/auto_prompt.py)。模块：[autoprompt_v1](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/autoprompt_v1/README.md)。

三个关键判断：

1. 小G与Shared并非仅宽度不同，参数独立性、可用性输入、local损失分母和J参与通信的反传路径均不同。“隐式正则与互补性”是可检验假说，尚不能用权重图证明。
2. 只有5例满足本次WT/TC/ET患者并集筛选：00043、00054、00061、00340、00432。点方案在这5例的15项指标中，五次后8项改善、7项不变；框与点框仍有退步，完整表未省略。
3. 自动提示第一版是可执行的教师监督基线：MRI＋当前mask＋历史→点/框→冻结nnInteractive；部署不需要GT。尚未训练真实病例提示器，不能把原GT模拟点击成绩当成自动策略成绩。建议先跑自动点。

已完成验证：

- 两模型45,000路由行及相关训练源码SHA核对、CPU参数量核对；未重跑模型。
- 三组val80的19,200指标行、960轨迹核对；入选5例60个joint NIfTI重新读盘计算WT/TC/ET一致。
- 新自动提示模块10项CPU测试通过，包括真实PlainConvUNet反传、合成命令完整流程、5轮pre-state对齐、划分守卫、坐标与薄病灶、冻结与软提示。
- 真实val80来源清单已准备，`manifests/val80.json`与`val80.deployment.json`可直接使用。真实单例CPU教师格式检查通过，**没有对val训练**。见 [检查记录](verification/real_case_cpu_check.json)。
- 教程中的命令通过bash语法与CLI参数检查；只检查参数，未自动启动正式任务。

下一步由用户执行：先用旧环境导出train320初始mask，再按教程准备清单、生成教师集、训练提示器、在val80无GT推理后独立评分。本版无需新增SAM或CLIP权重。
