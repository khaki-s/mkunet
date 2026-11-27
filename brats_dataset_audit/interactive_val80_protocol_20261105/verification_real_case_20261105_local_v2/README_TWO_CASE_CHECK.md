# Local correction v2：两个固定 val 病例的真实权重检查

两个病例的点交互均出现提升；框交互在第二例损害了 NCR。**脚本的 `passed` 仅指前向、坐标、输出与保存通过，不能解读为质量通过。框尚未通过“保护其他区域”的质量要求。**

本次仅验证原 fold 0 验证集中的 `BraTS2021_00020`、`BraTS2021_00022`，按此顺序固定执行。每例仅做 joint 点轨迹和 joint 框轨迹，两条轨迹分别从原始自动预测开始；每轮依据新预测重新模拟提示，并保存 0、1、3、5 次提示。共 4 条轨迹、20 次真实模型前向、16 个预测文件。没有重新训练、没有 Qwen、没有 test100，也没有按 GT 决定接受或回退。

`joint` 表示每轮在 ED／ET／NCR 的当前错误中选择一处，总预算 5 次，不是每类 5 次。第一例的两条轨迹都选了 ED；第二例涉及 ED 和 ET，但没有一次提示直接针对 NCR。因此不能据此声称三个区域均已稳定修好。

## 固定方案与输入

- 配置：[protocol_local_correction_v2.json](../protocol_local_correction_v2.json)。原 protocol.json 未被覆盖。
- 官方 nnInteractive v1.0 权重，实际环境 nnInteractive 2.6.0；冻结权重、`eval()`、`inference_mode()`。
- nnInteractive 读取整幅 MRI 上下文，WT 头使用 FLAIR，TC／ET 头使用 T1ce；候选修改仍限制在当前编辑 ROI。
- 8 mm 物理距离局部范围与 include／exclude 单向修改；点额外限制为点击时预测的同一源类别。框没有同源类别过滤，因为一个矩形并没有提供矩形内每个体素的源类别标注。
- 这是针对现有后端的、未经训练的几何候选过滤方案，不应表述为原论文已验证的 BraTS 方法。MRI 上下文、模态选择和过滤同时变化，不能从本次结果单独归因某一项。
- GT 仅由提示模拟器和指标计算读取；修正后端只接收影像、当前预测与提示。模拟框借用了 GT 错误的几何信息，信息量不等于一个点，两种结果分开报告。

## 完整保存预算结果

Dice 单位为 0–1；各行均为当前真实保存的 NIfTI 重新计算并与记录核对。

### BraTS2021_00020

| 轨迹 | 提示次数 | ED | ET | NCR | WT | TC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 点 | 0 | 0.868372 | 0.944685 | 0.971876 | 0.950175 | 0.974222 |
| 点 | 1 | 0.874283 | 0.944685 | 0.971876 | 0.953560 | 0.974222 |
| 点 | 3 | 0.871056 | 0.944685 | 0.971876 | 0.952882 | 0.974222 |
| 点 | 5 | 0.884130 | 0.944685 | 0.971876 | 0.958257 | 0.974222 |
| 框 | 0 | 0.868372 | 0.944685 | 0.971876 | 0.950175 | 0.974222 |
| 框 | 1 | 0.876567 | 0.944767 | 0.971876 | 0.954513 | 0.974280 |
| 框 | 3 | 0.878886 | 0.944889 | 0.971876 | 0.956227 | 0.974365 |
| 框 | 5 | 0.880826 | 0.944889 | 0.971876 | 0.956468 | 0.974365 |

| 轨迹 | 5 次相对 0 次 ΔED | ΔET | ΔNCR | ΔWT | ΔTC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 点 | +1.5758 pp | +0.0000 pp | +0.0000 pp | +0.8083 pp | +0.0000 pp |
| 框 | +1.2454 pp | +0.0203 pp | +0.0000 pp | +0.6293 pp | +0.0143 pp |

提示与实际头：

- point：source_target={'ED': 5}；实际二值头={'WT': 5}；轨迹总墙钟 47.51 秒。
- box：source_target={'ED': 5}；实际二值头={'WT': 5}；轨迹总墙钟 43.05 秒。

### BraTS2021_00022

| 轨迹 | 提示次数 | ED | ET | NCR | WT | TC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 点 | 0 | 0.848612 | 0.886386 | 0.965231 | 0.943207 | 0.928391 |
| 点 | 1 | 0.848612 | 0.889821 | 0.965231 | 0.946189 | 0.930395 |
| 点 | 3 | 0.859168 | 0.893978 | 0.965231 | 0.949990 | 0.933224 |
| 点 | 5 | 0.859827 | 0.898108 | 0.965231 | 0.949990 | 0.935786 |
| 框 | 0 | 0.848612 | 0.886386 | 0.965231 | 0.943207 | 0.928391 |
| 框 | 1 | 0.848494 | 0.883705 | 0.951787 | 0.947018 | 0.928425 |
| 框 | 3 | 0.859653 | 0.887325 | 0.949015 | 0.950898 | 0.931360 |
| 框 | 5 | 0.862712 | 0.890965 | 0.947439 | 0.950778 | 0.933949 |

| 轨迹 | 5 次相对 0 次 ΔED | ΔET | ΔNCR | ΔWT | ΔTC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 点 | +1.1216 pp | +1.1721 pp | +0.0000 pp | +0.6783 pp | +0.7395 pp |
| 框 | +1.4100 pp | +0.4578 pp | -1.7792 pp | +0.7571 pp | +0.5558 pp |

提示与实际头：

- point：source_target={'ET': 4, 'ED': 1}；实际二值头={'ET': 4, 'WT': 1}；轨迹总墙钟 48.39 秒。
- box：source_target={'ET': 1, 'ED': 4}；实际二值头={'ET': 4, 'WT': 1}；轨迹总墙钟 48.69 秒。

## 结论与尚未通过的部分

- 点：两例在保存的 1、3、5 次预算上，相比各自 0 次结果，五项 Dice 均提升或不变；这只是两个病例的可行性证据。第一个病例的 ED 在第 3 次比第 1 次略低，说明逐次点击并非单调改善。
- 框：第二例 NCR 从 0.965231 降到 0.947439，下降约 1.7792 个百分点；第 1 次框的 ET 也低于初始结果。不能描述成“所有条件都提高”。
- 第二例的 ET 正点／正框会增加 ET。点的同源类别约束限制了影响范围；框仅提供局部矩形，未限定矩形中的源类别，实测能将部分已有 NCR 改成 ET。保存结果复核：框5将 1034 个原预测 NCR 体素改成 ET，其中 803 个在 GT 中确为 NCR；点5对应两数均为 0。这是当前框方案需进一步研究的副作用，不能用 GT 回退掩盖。
- 第一例未过滤的旧协议曾大幅损害 ED／WT；保留于 `verification_real_case_20261105_fixed_prompt_order/`。新方案的方向性与局部约束避免了该例的大幅误删，但并不构成普遍的质量保证。
- 下一步先按固定协议完整运行点的 pilot，分别包含 ED、ET、NCR、joint；框保持独立对照，报告其他区域退步。不要因为 joint 中 NCR 数值没变就认为 NCR 的交互效果已经验证。
- 80 例初始预测导出在本次两例测试起止时仍为 `running`；本检查只读了两个已稳定的文件，没有改原 manifest，也没有伪造完整 val80。正式评估应等待导出完成并使用生产 CLI 校验。

## 执行与文件验证

- 两例总耗时分别 121.93 秒、133.19 秒，包括输入、权重初始化、GT 模拟、推理、评分与输出；模型前向本身不是全部耗时。
- GPU 4 单进程内存上限 0.28，峰值 allocated 4093.84 MiB、reserved 6202 MiB。所有测试结束后 GPU 4 恢复原占用 19508 MiB，未终止其他进程。
- 20／20 次前向均为真实权重、输出有限；20／20 次最后预测中心均对应新提示的全局坐标；两次运行使用相同实现 SHA。
- 16／16 个 NIfTI 都为原始 240×240×155 网格、uint8、标签 0/1/2/3，affine 与原始预测一致；各条轨迹 budget 0 与原始预测逐体素一致；重新计算的五项 Dice 与 JSON 完全相符。
- 两病例均核对属于原 fold0.val 且不属于 fold0.train；原预测 SHA 未变。

完整机器可读结果：[two_case_summary.json](two_case_summary.json)。保存文件复核：[two_case_saved_nifti_verification.json](two_case_saved_nifti_verification.json)。

逐步记录：[00020 点](point/records/joint/BraTS2021_00020.json)、[00020 框](box/records/joint/BraTS2021_00020.json)、[00022 点](../verification_real_case_20261105_local_v2_00022/point/records/joint/BraTS2021_00022.json)、[00022 框](../verification_real_case_20261105_local_v2_00022/box/records/joint/BraTS2021_00022.json)。

## 有限复现命令

以下是已执行流程的复现方式，每条只读一个病例、运行点和框两条 joint 轨迹。输出目录必须是新的，脚本拒绝覆盖。本轮已验证，无需为了复核再次占用 GPU；正式 pilot 使用主教程的生产命令。

```bash
cd /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105
timeout --signal=TERM --kill-after=10s 240s env PYTHONPATH= PYTHONNOUSERSITE=1 MPLCONFIGDIR=/tmp/brats_mpl_cache CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /database2/chujingyi_env/nninteractive/bin/python check_one_val_case.py --protocol protocol_local_correction_v2.json --physical-gpu 4 --memory-fraction 0.28 --minimum-free-mib 11264 --timeout-seconds 230 --case-id BraTS2021_00020 --output manual_recheck_local_v2_00020
timeout --signal=TERM --kill-after=10s 240s env PYTHONPATH= PYTHONNOUSERSITE=1 MPLCONFIGDIR=/tmp/brats_mpl_cache CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /database2/chujingyi_env/nninteractive/bin/python check_one_val_case.py --protocol protocol_local_correction_v2.json --physical-gpu 4 --memory-fraction 0.28 --minimum-free-mib 11264 --timeout-seconds 230 --case-id BraTS2021_00022 --output manual_recheck_local_v2_00022
```
