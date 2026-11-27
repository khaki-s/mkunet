> 2026-11-13 已停用：本流水线在val明显退步后仍进入test，不再用于新实验。pipeline.py/run_to_test100.sh已替换为停止提示；结果及原件归档保留。新方案与命令见 [新教程](../../foundation_autoprompt_20261113/02_逐条执行命令.md)。

以下是历史说明：已将 `05_逐条执行教程.md` 整理成可执行入口 [run_to_test100.sh](run_to_test100.sh)，同目录的 [pipeline.py](pipeline.py) 负责按顺序执行原有 CLI，[nifti_integrity.py](nifti_integrity.py) 负责输入完整性预检。三个文件需要保留在同一目录，不需要另装库。

2026-11-12 已修复第196例 `BraTS2021_00413` 的四个截断MRI文件，并用相同best权重、相同TTA重算该例初始mask；前195例teacher结果保留。全部3000个输入文件已通过完整解压、CRC和NIfTI体素长度检查，续跑契约也已验证。详见 [修复说明](repair_20261112/修复说明.md)。本次修复没有启动整条流水线；继续运行下方启动命令即可，选择空闲GPU（本次GPU0的CUDA预检通过）。保持原训练参数，就会使用原来的run目录，从第196例继续。

直接后台启动快速版：

```bash
cd /data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/execution_pipeline_20261111
nohup ./run_to_test100.sh --gpu 1 >> quick_point.nohup.log 2>&1 &
```

看进度：

```bash
tail -f /data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/execution_pipeline_20261111/quick_point.nohup.log
```

快速版固定：point、train320、1轮教师轨迹、提示器训练10epochs、width16、batch1、lr0.001、seed20261111、候选阈值0.25、停止阈值0.9、NMS5mm。训练/验证/测试患者数仍为320/80/100，没有把测试限制成两例，也没有用未训练策略假装完成实验。自动推理仍保存0/1/3/5预算，因此1轮教师训练与5轮自动部署存在状态分布差异；本版是先得到探索性结果，不是充分调优的最终方法。

执行顺序是：

1. 检查两套环境、物理GPU与固定患者划分，完整解压检查MRI/GT/已有初始mask（包含gzip结束标记、CRC、NIfTI体素长度），优先准备并校验test100清单。检查结果保存在 `input_integrity.json`；文件路径、大小、mtime和inode均未变化的成功记录可复用，损坏记录始终重新检查。
2. 若无已完成的train320初始mask，调用原LegacyV2 best模型导出；沿用默认TTA，不训练旧模型。
3. prepare train320，只用train生成GT教师轨迹。
4. 只训练自动提示器；原LegacyV2和nnInteractive权重不更新。
5. 完整val80无GT自动预测，再单独读取GT评分。
6. 记录固定测试协议，完整test100无GT自动预测，再单独读取GT评分。

没有“等待人工确认”的步骤，没有按test结果调参或按GT选择中间mask。阈值在启动时固定，当前没有实现自动val调参器。初始train320的原模型导出仍可能耗时较长，快速版缩短的是教师轮数和提示器训练预算。

输出均写入本独立目录：

```text
manifests/test100.json                 # 已实际准备完毕，仅评分读取GT
manifests/test100.deployment.json      # 已实际准备完毕，预测不含GT
shared/train320_initial_001/           # 新导出的初始mask，多个方案可复用
runs/quick_point_e10_r1_<参数指纹>/
    pipeline_config.json
    pipeline.log
    teacher/train320/dataset.json
    policies/policy_001/checkpoint_last.pth
    predictions/val80/
    predictions/test100/
    scores/val80_001/per_case.csv
    scores/test100_001/per_case.csv
    val80_summary.csv
    test100_summary.csv
    frozen_test_protocol.json
    RESULTS.json
latest_run.json                       # 成功结束后指向结果目录
```

`test100_summary.csv` 报告0/1/3/5预算下WT/TC/ET/ED/NCR的平均Dice、变化百分点、改善及退步例数。每例mask和动作记录位于 `predictions/test100/病例号/`。

恢复时重新执行完全相同的启动命令：教师导出和自动预测按病例恢复；完整训练会复用；训练中断因原CLI没有优化器恢复功能，会保留旧目录并新建 `policy_002` 从头训练，不把中间checkpoint当成训练已完成。原初始mask导出器也没有resume，中断后会保留部分目录并另开attempt重导；不会清空旧数据。同一个run有文件锁，拒绝重复启动同一参数任务。

要使用原教程的完整预算：

```bash
./run_to_test100.sh --full --gpu 1
```

这会使用5轮教师、100epochs，并包含pilot8与pilot2检查；随后仍连续到test100。

后续独立调整举例：

```bash
./run_to_test100.sh --gpu 1 --epochs 30 --teacher-rounds 3
./run_to_test100.sh --gpu 1 --kind box --epochs 10 --teacher-rounds 1
./run_to_test100.sh --gpu 1 --kind point_box --epochs 10 --teacher-rounds 1
./run_to_test100.sh --gpu 1 --score-threshold 0.15 --stop-threshold 0.95 --nms-mm 3
```

参数变化自动生成新目录；point/box/point_box分别训练，不交叉使用checkpoint。若只想停在val80，可加 `--until val`；默认会到test100。后续用test100反馈不断调参时，应把它视为探索集，保留独立数据作最终验证。

首次交付时验证：Bash语法、Python编译、完整命令预演、两套CLI环境、GPU1 CUDA可见性均通过；GPU1为Tesla V100-SXM2-32GB。test100 prepare已真实执行，100例影像/初始mask来源、checkpoint绑定与无GT部署清单生成成功。首次交付时未启动患者训练或自动纠错。2026-11-12修复时，用户运行已完成195例teacher；本次又完成全部输入的完整性检查、GPU0环境预检、原run续跑契约检查及5项完整性回归测试，尚未产生新的test Dice。原 `verification.json` 是首次交付记录，修复后的记录在 `repair_20261112/verification_after.json`。
