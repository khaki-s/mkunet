本目录是 2026-11-08 新增的只读分析产物，没有改变原模型、原预测、协议或正在运行的交互任务。

建议先阅读 [模型机制与论文叙事](模型机制与论文叙事.md)，再阅读 [无 GT 自提示方案与文献](无GT自提示方案与文献.md)。前者包含准确的模型定位、输入输出、通信与融合数学、训练监督差异、WT/ET 的逐病例证据及可写入论文的叙事；后者包含当前 GT 提示协议的边界、无 GT 提示模块的设计与训练、最小实验矩阵和 11 篇原始文献。

可直接导出：[对比图 PDF](model_comparison.pdf)、[PNG](model_comparison.png)、[SVG](model_comparison.svg)。

可核对的数据包括：

- [所有已完成模型与分组指标](all_models_metrics.csv)：full、all15、k1/k2/k3，validation 与 test 分开。
- [患者配对 bootstrap](paired_patient_bootstrap.csv)：小 Generalist 相对四项对照；20,000 次、seed=20261108，单位是患者。
- [全模态逐病例差值](fullmodality_case_deltas.csv) 和 [FP/FN 体积](fullmodality_fp_fn.csv)。
- [路由均值](routing_means.csv)：显式区分第五节点 Generalist 与 Joint；整病例滑窗/TTA 汇总。
- [输入与源码 provenance、交互结果快照](audit_provenance.json) 和 [best checkpoint 元信息](checkpoint_metadata.json)。
- `*_region_summary_snapshot.csv`：读取时的固定快照；`val80_points` 当时为 10/80，源任务仍在运行，后续成绩可变化。
- [完整性复核](verification.json)：重新从原 per_case 指标核对 summary、掩码覆盖和路由和式。

复算现有 CSV 统计可执行：

```bash
/database2/chujingyi_env/nninteractive/bin/python /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/analysis_20261108/audit_results.py
MPLCONFIGDIR=/tmp/brats_analysis_mpl /database2/chujingyi_env/nninteractive/bin/python /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/analysis_20261108/make_figure.py
```

第一条会更新本分析目录中的统计和交互快照，复算后应同步核对文档的快照描述。它只读取已有指标，不调用模型，不启动训练。未重新读取全部 MRI/NIfTI 计算 Dice，也未运行任何无 GT 提示网络或质量实验；统计区间不能替代多种子验证。
