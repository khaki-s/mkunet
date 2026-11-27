# 五专家 test100 退出：已修复

## 1. 原因

用户运行的是 `scripts/brats2021_audit/evaluate_15_modalities.py`，导入旧命名空间 `brats2021_audit.agent_evaluate`。之前新增的五专家评估支持位于 `brats2021_audit_v2.agent_evaluate`，没有同步覆盖旧入口，这是入口兼容性遗漏。

在 `aggregate_case_routes()` 中：

* `weights` 为 `[窗口/TTA次数, 3区域, 5专家]`。
* `mask_from_code(code)` 返回 4 个物理模态的布尔值。
* `weights[:, :, ~mask]` 用长度 4 的 mask 索引长度 5 的轴，抛出本次 `IndexError`。

这发生在预测 NIfTI 已写出、路由/指标完成记录尚未写入时。两个失败目录都只留下 `BraTS2021_00000 / mask_01` 的预测，没有 `completed` 记录，也没有汇总 CSV。

## 2. 改动

[agent_evaluate.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/agent_evaluate.py:93) 现在区分：

```text
4 专家：expert_mask = [T1, T1ce, T2, FLAIR]
5 专家：expert_mask = [T1, T1ce, T2, FLAIR, True]
```

Generalist 在任何合法非空输入组合下都存在；物理输入仍为 4 通道。CSV 正确保留第五列，每个 case-mask 输出 3×5=15 行。没有把 Generalist 当成第五种 MRI，也没有截掉它的权重。其他专家数量明确报错。

模型文件及训练类均未改变，不需要重新训练。

## 3. 验证

[检查结果](verification/evaluation_checks.json)、[脚本](verify_evaluation_fix.py)：

1. 直接调用修改前函数复现五专家 `IndexError`。
2. 4/5 专家分别覆盖 15 个非空 mask；缺失专家权重为零，Generalist 始终可用。
3. 四专家输出与修改前逐项一致；五专家输出与既有 V2 入口一致。
4. 分别读取两个真实五专家验证记录，使用修复后的函数重新汇总，与已保存路由结果逐项一致。
5. 用合成 predictor/导出器执行实际 `evaluate_cases()` 的评分、完成记录、CSV、manifest 流程；同版本续跑不重复预测，源码指纹改变时仍拒绝混用。

第 5 项替代了网络前向和 NIfTI 导出实现，没有运行完整 GPU 滑窗预测。它验证的是本次出错的汇总与续跑流程。

## 4. 必须换输出目录

旧目录 `manifest.json` 记录了修复前的评估源码哈希。直接复用旧目录会触发：

```text
Output belongs to different inputs/model/code; choose a new directory
```

这是预期的结果隔离机制。保留旧目录，新结果写入 `test100_15_modalities_evalfix_20261019`。原先只有一个未完成 case-mask，重新计算即可；没有原始窗口路由记录，不能仅凭 NIfTI 恢复完整路由统计。

## 5. 重跑命令

进入原 `lightmunet` 环境，按自己的显卡安排设置 `CUDA_VISIBLE_DEVICES`。以下沿用失败实验的 **checkpoint_best、test100 清单、GT、全部15组合、启用TTA、不保存概率**；已核对清单的病例及每个模态文件路径与旧 manifest 一致。

```bash
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
```

Local＋五专家：

```bash
python /data02/chujingyi/nnUNet/scripts/brats2021_audit/evaluate_15_modalities.py \
  --dataset 137 --fold 0 --split test \
  --trainer nnUNetTrainer_BraTSAgentGeneralistLegacyLocalV2Loss300 \
  --checkpoint checkpoint_best.pth --masks all15 \
  --manifest /data02/chujingyi/brats_dataset_audit/test100_four_modalities_manifest.json \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs \
  --output /data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyLocalV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities_evalfix_20261019
```

Comm＋五专家：

```bash
python /data02/chujingyi/nnUNet/scripts/brats2021_audit/evaluate_15_modalities.py \
  --dataset 137 --fold 0 --split test \
  --trainer nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300 \
  --checkpoint checkpoint_best.pth --masks all15 \
  --manifest /data02/chujingyi/brats_dataset_audit/test100_four_modalities_manifest.json \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs \
  --output /data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities_evalfix_20261019
```

也可以用已有专用入口 `scripts/brats2021_audit_v2/evaluate_generalist_15_modalities.py`，但同样应采用新输出目录。一次评估开始后保持入口和源码版本不变；同版本中断后可原命令续跑。

以上命令未由助手执行。
