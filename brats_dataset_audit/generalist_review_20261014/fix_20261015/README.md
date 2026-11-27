# 五专家首轮退出：原因、修复与回归检查

日期：2026-10-15。

## 1. 结论

这是新增五专家 Trainer 的**训练指标接口错误**。`compute_agent_loss()` 将 `expert_names=EXPERT_NAMES` 元组放入返回的指标字典；父类 `train_step()` 又将该字典展开到训练输出。第一轮结束后，nnUNet 的 `collate_outputs()` 遍历全部字段，遇到 tuple 抛出 `ValueError`。

```text
compute_agent_loss(): metrics['expert_names'] = ('T1', 'T1ce', 'T2', 'FLAIR', 'Generalist')
    ↓
train_step(): return {'loss': ..., **metrics}
    ↓
on_train_epoch_end(train_outputs)
    ↓
collate_outputs(): ValueError: Cannot collate input of type <class 'tuple'>
```

该字段只用于说明专家顺序，不参与损失计算，但仍会被统一汇总。JSON 日志会把 tuple 序列化成数组，因此日志显示正常并不能证明 Python 返回值兼容。

`LegacyLocalV2Loss300` 和 `LegacyV2Loss300` 共用这个实现；六个新增五专家类都受影响。修复前已在两个报告失败的类上使用实际 `train_step → on_train_epoch_end` 调用复现，证据见 [before_fix_reproduction.json](before_fix_reproduction.json)；用户实际运行栈见 [original_traceback.txt](original_traceback.txt)。

## 2. 为什么最后一条记录是 step 200

两个实验的 `agent_experiment.json` 均为每轮 250 个训练 step、诊断每 50 步输出一次。正常情况下最后一个采样诊断是逻辑 step 200，随后仍执行 201–249；本次 traceback 明确定位在训练循环完成后的轮末汇总。不能把最后一条采样日志当作实际失败 step。

* epoch 0 的五路权重为 0.2、通信及路由梯度为 0：符合既有预热阶段。
* 训练损失可以为负：当前主损失中的 Dice 实现返回 `-Dice`，因此负值本身不等于数值异常。
* 用户日志中的梯度均为有限值；本次直接退出原因由 tuple 异常确认。后台 `results_loop` 的后续异常出现在主线程失败之后，现有片段不足以把它认定为另一个独立故障。

## 3. 修复范围

修改：[generalist/trainer.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/trainer.py)。

从 `compute_agent_loss()` 的指标字典删除 `expert_names`。专家名称继续由既有 `collect_step_diagnostics()` 写入 `AGENT_STEP` 顶层，并保留在路由汇总、训练协议和验证探针中。损失字段仍有五个专家对应的数值/空值列表，顺序仍为 T1、T1ce、T2、FLAIR、Generalist。

本补丁只调整指标返回接口。网络结构、QKV、Generalist 输入、损失表达式及系数、初始化、种子、优化器、300 轮预算、缺失模态策略均保持原实现。无需扩展 nnUNet 通用 `collate_outputs()`，原四专家类也无需修改。

通过 Python AST 对照验证：从旧源码中去掉这个返回字段后，新旧代码的可执行语法树完全相同。证据见 [source_fix_audit.json](source_fix_audit.json) 和 [trainer_fix.diff](trainer_fix.diff)。

## 4. 检查方法与边界

此前检查覆盖了前向、反向、优化器更新、独立保存恢复，但**没有执行真实的 `on_train_epoch_end()`**，因此遗漏了本次必现错误。原 [verify_generalist.py](../verify_generalist.py) 现已补上此调用。

新增 [verify_epoch_lifecycle.py](verify_epoch_lifecycle.py) 直接调用实际继承链：

```text
on_epoch_start → on_train_epoch_start → 2 × train_step
→ on_train_epoch_end
→ on_validation_epoch_start → validation_step → on_validation_epoch_end
→ on_epoch_end → checkpoint / progress.png
```

检查内容：

* 六个新类各检查 epoch index 0 的上述流程。
* 两个 Legacy 类额外检查 index 1、50、100、124，覆盖连续下一轮、缺失模态训练、通信启用与全强度辅助损失。
* index 124 触发既有每 25 轮一次的 15-mask 验证探针，检查记录确实包含全部 15 种组合。
* 加载轮末 checkpoint，检查参数及逻辑 step，比较恢复后下一次更新与未中断模型是否逐位相同。
* 检查专家名称仍存在于诊断记录，五专家损失列表完整，路由累计器在轮末清空。

所有数据均为随机合成 CPU patch，形状 64×64×32，joint 宽度缩小；临时检查使用每轮 2 步、每轮保存一次。后期阶段通过设置 epoch 并填充临时日志历史到达，**不是完成了中间训练轮次**。这些设置仅在检查脚本中使用。正式训练类仍是 300 轮、250 步/轮。

机器结果以 [epoch_lifecycle_checks.json](epoch_lifecycle_checks.json) 的 `status` 和逐类记录为准；运行日志见 [after_fix_console.log](after_fix_console.log)。这不是 300 轮训练、GPU 显存压力检查或性能验证。

**本次运行结果：全部通过，进程退出码 0。** 共执行 14 次上述训练/验证/轮末生命周期（两个 Legacy 类各 5 次，其余四个类各 1 次）。两个 Legacy 类均通过全部 15-mask 探针，以及保存恢复后下一次参数更新逐位相同的检查。源码 SHA256：`15b83f82eea50502cd6c665255fb394ab5b9cffb92950a38f4eb1b52224655a5`。

## 5. 重新运行

检查时两个失败的正式结果目录都没有 `checkpoint*.pth`，应重新运行原类，从第 0 轮开始，**不加 `--c`**。保留旧训练日志即可；本次没有删除或改写它们。失败时的协议/源码哈希已备份到 `before/`，修复会更新源码指纹，但没有可续训的失败 checkpoint 需要迁移。

在原训练环境、原数据环境变量下执行：

```bash
# Local + 五专家：保留用户原先的 GPU 2
nohup env CUDA_VISIBLE_DEVICES=2 nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSAgentGeneralistLegacyLocalV2Loss300 \
  > /data02/chujingyi/brats_dataset_audit/generalist_review_20261014/fix_20261015/local5_train_restart.log 2>&1 &

# Comm + 五专家：以下为前台命令，启动时按原安排选择空闲 GPU
nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300
```

两个任务建议各自重定向到独立日志，以便定位 traceback。上面的正式训练命令未由助手执行。

复核本次合成检查的命令：

```bash
env LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib \
  PYTHONPATH=/data02/chujingyi/nnUNet \
  /database2/chujingyi_env/lightmunet/bin/python \
  /data02/chujingyi/brats_dataset_audit/generalist_review_20261014/fix_20261015/verify_epoch_lifecycle.py
```

`--before-fix` 只用于旧代码重现，不应在修复后的代码上作为通过检查运行。
