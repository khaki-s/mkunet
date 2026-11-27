# val80 初始预测汇总修复记录

日期：2026-11-05。原任务仅预测 mask15（全四模态），80例全部已有 `completed/mask_15/*.json` 和对应 NIfTI。

原 `agent_evaluate.py` 汇总调用 `write_csv(..., removal_deltas(metrics))`。仅 mask15 时没有可配对的少模态结果，差值列表合法为空；CSV writer 访问 `rows[0]` 抛错，使 `summary.json` 和最后的 complete 标记未写出。目录里的空 `input_removal_delta.csv.tmp` 与该路径一致。已将这个 CSV 改为显式表头，空比较也能正常完成。

恢复前确认没有原导出进程仍在运行；恢复程序严格核对 80 条完成记录、80 个预测 SHA、80 个 GT SHA、320 个 MRI SHA、原 best checkpoint SHA，以及各病例五个区域指标的完整性。没有加载模型、没有再次预测或训练。

已生成或补齐：

- `legacy_best_val80_mask15/summary.json`：80 cases、1 mask。
- `legacy_best_val80_mask15/input_removal_delta.csv`：只有表头；没有伪造缺失模态比较。
- `legacy_best_val80_mask15/manifest.json`：status=complete，原 contract 保持原样。
- `legacy_best_val80_mask15/manifest.before_summary_finalization.json`：原始文件备份。
- `legacy_best_val80_mask15/summary_finalization_audit.json`：恢复脚本/模块及完成记录的 SHA。
- `manifests/val80.json`：真实 CLI prepare 成功，严格匹配原 fold0 的 val80。

全模态 val80 起始 Dice（沿用已有完成记录的病例等权汇总）：

| WT | TC | ET | ED | NCR |
|---:|---:|---:|---:|---:|
| 0.946600 | 0.948660 | 0.909377 | 0.888515 | 0.840704 |

这不是新的交互结果，也不是 test100 成绩。

恢复脚本为 `nnUNet/scripts/brats2021_audit_v2/finalize_completed_evaluation.py`；“mask15空表成功完成”和“预测内容被修改时拒绝完成”两项测试通过。本次已经执行成功，不需要再运行恢复脚本。后续总流程不再包含模型初始预测或等待步骤。
