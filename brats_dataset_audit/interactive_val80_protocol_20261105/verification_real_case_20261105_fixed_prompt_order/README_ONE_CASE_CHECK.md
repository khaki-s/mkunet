# 一个真实 val 病例的点／框闭环检查

**执行和提示中心核对已通过；本例的 ED、WT 分割出现明显退步。不能把“代码跑通”写成“交互已能稳定提高 Dice”。**

本报告是用户授权的小规模真实输入检查，不是完整 val80 实验，也不参与冻结 test 协议。病例为原 fold0 验证集中的 `BraTS2021_00020`，不是从 test100 挑选。两条轨迹分别为 joint point 与 joint box，均从同一个五专家自动预测重新开始，保存 0、1、3、5 次提示结果。

## 输入与范围

- 初始预测来自正在运行的 best-val80 导出：`legacy_best_val80_mask15/predictions/mask_15/BraTS2021_00020.nii.gz`。
- 导出顶层 `manifest.json` 在本次开始和结束时均为 `running`；没有把它伪装成完成状态，也没有绕过生产 `prepare/run` 对完整输入的检查。这次直接调用隔离的单病例检查脚本。
- 读取前检查预测文件大小、mtime 稳定，成功加载完整 NIfTI 后再次确认文件未变化。
- 核对病例位于原 `splits_final.json[0]['val']`，同时位于原 val80 清单，且不在 train320。
- 只读取这一病例的 T1ce、内部标签 GT 和初始预测；MRI／GT／预测 shape 与 affine 一致，标签为 0/1/2/3。
- 原预测 SHA 在执行后未改变，没有修改模型、原导出目录、GT 或 MRI。
- GT 仅供当前错误选择和指标评价；真实后端只收到 MRI、当前区域 mask 和有限点／框。

## 修复了什么

首次真实检查发现官方 nnInteractive 2.6.0 的 `_predict()` 只使用最后加入的提示作为当前预测中心。旧适配器先加入新点，再重放历史点，因此从第二轮开始旧点可能成为本轮中心。

修复后顺序为：

```text
当前预测作为初始 mask
  → 重放仍在本 ROI 内的历史提示（不触发预测）
  → 最后加入本轮新提示
  → 只运行一次预测
```

本次没有改变 MRI 通道、ROI、点／框采样参数或模型权重。检查脚本只读观察了每次 `_predict()` 前的 `new_interaction_centers`，并与本轮新提示对应的局部坐标核对：**10 次中 10 次一致**。

官方仍会打印“加入了多个交互，只使用最后一个中心”的提示，因为历史点／框被重放。本协议有意让最后一个中心对应本轮新提示，历史提示作为上下文；中心审计没有将这条警告隐藏起来。一次新提示触发一次模型预测，历史提示重放不增加人工提示预算。

实现文件 SHA、逐次队列中心和当前动作分别保存在 `verification_report.json` 与 `point/records/joint/病例.json`、`box/records/joint/病例.json`。

## 修复后的实际 Dice

以下都是这 **1 个病例** 的结果，Dice 范围为 0～1。

| 条件 | 提示数 | ED | ET | NCR | WT | TC |
|---|---:|---:|---:|---:|---:|---:|
| 初始五专家 | 0 | 0.868372 | 0.944685 | 0.971876 | 0.950175 | 0.974222 |
| point / joint | 1 | 0.707881 | 0.945391 | 0.971876 | 0.892443 | 0.974730 |
| point / joint | 3 | 0.707195 | 0.946244 | 0.971876 | 0.878537 | 0.975331 |
| point / joint | 5 | 0.710814 | 0.944942 | 0.971876 | 0.882534 | 0.974571 |
| box / joint | 1 | 0.765311 | 0.944994 | 0.971876 | 0.913147 | 0.974446 |
| box / joint | 3 | 0.652121 | 0.945049 | 0.971876 | 0.845368 | 0.974487 |
| box / joint | 5 | 0.608363 | 0.946217 | 0.971876 | 0.830556 | 0.975306 |

joint 的含义是三类错误共同竞争有限提示预算。本例两种条件都将 5 次预算分给了 ED 的当前错误，因此没有对 NCR/ET 单独提示；它不是每类各点五次，更不是重新联合训练。

修复前后 5 次提示的差异：

| 条件 | 旧 ED | 修复后 ED | 旧 WT | 修复后 WT |
|---|---:|---:|---:|---:|
| point / joint | 0.687553 | 0.710814 | 0.854122 | 0.882534 |
| box / joint | 0.608363 | 0.608363 | 0.830556 | 0.830556 |

点提示的执行中心已纠正，但 ED/WT 仍低于自动初始预测；框重放原本就是历史在前、新框在后，修复后结果保持一致。**第一步（没有历史提示）就已经退步，因此不能将所有质量下降归因于历史点顺序。** 当前零微调 T1ce 单通道通用二值后端是否适合 ED，以及 ROI/目标区域适配方式，是之后在验证集需要检查的问题；单例无法确定原因或总体性能。

## 实际运行与资源

- 显式 `network.eval()`，全程 `torch.inference_mode()`，没有参数更新或参数梯度。
- 共 10 次真实网络前向，logits 全部有限；不是测试替身。
- 总执行 107.77 秒；point 条件 wall 45.60 秒，box 条件 wall 38.41 秒，包含 GT 选提示、指标计算和文件保存。
- 上次修复前约 114.08 秒、point 46.84 秒、box 45.56 秒。GPU 共享、文件缓存和 CPU 工作均会影响时间，不能把这次时延差异解释成顺序修复带来的加速。
- GPU 4 显存门限 11 GiB、单进程比例 0.28、外层 240 秒上限；实际 allocated 峰值 4093.84 MiB、reserved 峰值 6202 MiB。
- 进程退出后 GPU 4 已用显存恢复 19508 MiB。没有终止其他进程，原 best-val80 导出继续运行。

## 输出与复现

- [verification_report.json](verification_report.json)：范围、来源状态、代码 SHA、总体检查和指标。
- [point/summary.json](point/summary.json)、[box/summary.json](box/summary.json)：仅该病例＋joint 的指标与耗时汇总，明确 `valid_for_val80_reporting=false`。
- `point/predictions/budget_0|1|3|5/`、`box/predictions/budget_0|1|3|5/`：八份保存的 NIfTI。
- `point/records/joint/`、`box/records/joint/`：各轮选点/框、类别改判、损失以外的评分、中心审计。
- [saved_nifti_verification.json](saved_nifti_verification.json)：保存后重新读取的 dtype、标签、affine 与修复前标签差异核查。

修复前记录完整保留在同级 `verification_real_case_20261105/`，没有覆盖。

若需要手动复现，选择新输出目录，原始预测文件应已经写完且保持稳定；不必停止当前导出：

```bash
timeout --signal=TERM --kill-after=10s 240s \
env PYTHONPATH= PYTHONNOUSERSITE=1 MPLCONFIGDIR=/tmp/brats_mpl_cache \
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
/database2/chujingyi_env/nninteractive/bin/python \
/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/check_one_val_case.py \
  --case-id BraTS2021_00020 \
  --physical-gpu 4 --memory-fraction 0.28 --minimum-free-mib 11264 \
  --timeout-seconds 230 \
  --output /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/verification_real_case_manual
```

检查脚本限制为一个显式病例、joint 的两条轨迹；完整 val80 仍必须等待原始 best 预测导出完成，再通过正式清单与 split 检查。不能用这一个病例替代 val80 的平均提升、改善比例或稳定性结论。
