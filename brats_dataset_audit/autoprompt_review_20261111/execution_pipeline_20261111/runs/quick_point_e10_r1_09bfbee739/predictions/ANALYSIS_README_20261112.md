# 本次分析入口

- [总报告与再训练建议](SUMMARY_结果与再训练建议_20261112.md)
- [可搜索的逐例结果](summary.html)
- [test100逐例WT/TC/ET的0/1/3/5结果](test100_per_case_WT_TC_ET_0_1_3_5.csv)
- [val80逐例WT/TC/ET的0/1/3/5结果](val80_per_case_WT_TC_ET_0_1_3_5.csv)
- [机器可读总汇总](summary.json)
- [独立核验记录](analysis_verification_20261112.json)

CSV为原始0—1 Dice精度，HTML可切换百分比。所有720个保存mask重算，与原评分的3600个区域Dice一致。新增报告均在本层，val80/及test100/下的预测、原评分、教师数据和权重没有修改。没有启动新训练或模型推理。
