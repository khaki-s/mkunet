2026-11-09 分析结果。三个 val80 正式实验均已完成；本目录只读取原有模型、路由、记录和指标，生成文档、CSV与图片，没有启动推理或训练，没有修改原始结果。

按用户问题阅读：

- [输入、训练、深监督、反向传播、权重与正则化解释](01_输入监督反传与权重解释.md)。
- [GT教师生成方法、无GT自提示架构和逐文件代码计划](02_GT教师到无GT提示模型_代码计划.md)。
- [2025–2026年六篇主会论文及方法映射](03_六篇2025_2026主会参考.md)。
- [完整val80及初始Dice 0.7–0.8病例逐项表](04_val80完整结果与低Dice病例表.md)。

按附件样式绘制的两种口径：

- **专家条件路由w**：[PDF](routing_conditional.pdf)、[PNG](routing_conditional.png)、[SVG](routing_conditional.svg)。上排独立G，下排SharedJoint，各含15种组合。w不包含主干旁路。
- **真实融合路径系数**：[PDF](routing_effective_paths.pdf)、[PNG](routing_effective_paths.png)、[SVG](routing_effective_paths.svg)。包含1-beta及beta×w；Shared的两条J路径共享参数。
- **完整模态系数精简图**：[PDF](fullmodality_coefficients.pdf)、[PNG](fullmodality_coefficients.png)。
- **低分病例提升/下降图**：[PDF](low_dice_joint5_changes.pdf)、[PNG](low_dice_joint5_changes.png)。

可追溯表格：

- [450项模型×组合×区域×专家权重](weights_by_mask.csv)、[全模态路径系数](fullmodality_path_coefficients.csv)、[beta](beta.csv)。
- [17条病例区域的joint宽表](baseline_070_080_joint_wide.csv)：0提示基线、1/3/5各方式、Δpp、实际点框数。
- [相同固定子组的所有纠错目标长表](baseline_070_080_all_targets_long.csv)、[分组均值和改善退步数](baseline_070_080_summary.csv)。
- [全部80例按原始分数分箱](baseline_bins_joint5.csv)、[240项全队列区域汇总](val80_all_region_summary.csv)。
- [来源哈希、完成状态和完整性检查](provenance.json)。

权重来自test100/best checkpoint以匹配附件；交互成绩来自val80/best初始化。两类结果分开，不混用。0.7–0.8明确取左闭右开区间；17条记录来自14位患者，区域不是独立患者。五轮点框包含10个标注，不能当作与五点同预算。

复算统计及绘图的脚本为 [analyze_and_plot.py](analyze_and_plot.py)，执行环境 `/database2/chujingyi_env/nninteractive/bin/python`。复算会更新本分析目录产物，不改变源结果。质量结论仍来自现有GT仿真交互，拟议自动提示网络尚未实现或训练。
