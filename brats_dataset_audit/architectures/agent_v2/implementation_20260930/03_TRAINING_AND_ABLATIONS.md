# 接下来的训练顺序、命令与消融

## 先跑哪些

1. **继续当前 SemanticMissing300（M0）**。它是关键对照，不需重启。完成后用原仓库与同一 best/test100×15 协议评估。
2. **补 ModDropLoss300（B1L）**，将 ExclusiveLoss 的收益从专家收益中分离；已有 ModDrop300 不重训。
3. **CommV2 与 LocalV2 成对训练**，这是本次推荐的主实验。二者只有 peer 消息开关不同，初始化、辅助监督与其余训练设置相同。
4. 资源允许时补 **InitV2、AuxV2**，与已经训练好的 A1 构成两因素消融；再补 Local V1 可以检查原通信是否已经有净收益。
5. 只有 P1 显示有效后再跑 **NullV2 与 NullLocalV2**；不要把后续所有模块一起开启。必要时扩展到相同的 3 个 seed。

以上都是 300 轮从头训练；V2 没有隐藏的旧模型预训练。测试结果只能在训练后判断，当前代码技术检查通过不意味着已证明 V2 精度提升。

## 消融矩阵

| 简称／脚本 variant | trainer 后缀（统一前缀 nnUNetTrainer_） | 残差初始化 | refined 辅助监督 | peer | null | 用途 |
|---|---|---|---|---|---|---|
| A1，已有 | BraTSAgentCommLoss300 | 旧：可学习 ρ=0、小随机头 | 无 | 有 | 无 | 原版本 |
| local-v1 | BraTSAgentLocalLoss300 | 旧 | 无 | 无 | 无 | 原通信参数匹配对照 |
| init | BraTSAgentInitV2Loss300 | 新：固定 .1、零头 | 无 | 有 | 无 | 初始化单因素 |
| aux | BraTSAgentAuxV2Loss300 | 旧 | .1 ramp | 有 | 无 | 直接监督单因素 |
| **comm** | **BraTSAgentCommV2Loss300** | 新 | .1 ramp | 有 | 无 | P1 主模型 |
| **local** | **BraTSAgentLocalV2Loss300** | 新 | .1 ramp | 无 | 无 | P1 匹配对照 |
| null | BraTSAgentNullV2Loss300 | 新 | .1 ramp | 有 | 有 | P2a，可拒绝同伴 |
| null-local | BraTSAgentNullLocalV2Loss300 | 新 | .1 ramp | 无 | 有 | P2a 匹配对照 |
| moddrop-loss | BraTSModDropLoss300 | 无修正模块 | 无 | 无 | 无 | 补充公平主干对照 |

共享训练条件与含义详见 [公平比较](01_FAIR_COMPARISON.md)。CommV2−LocalV2 才能回答新增 peer 消息是否有用；CommV2−A1 是一组训练目标/初始化改进，不能只命名为结构增益。

## 可直接使用的入口

脚本：[run.sh](/data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh)。下面的 `0` 是示例 GPU 编号，请换成你要使用的空闲卡。**本次没有执行这些正式训练命令。**

```bash
# 只显示命令和实际代码目录，不启动训练
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh comm 0 print

# 补齐损失匹配 baseline：自动使用原 /data02/chujingyi/nnUNet
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh moddrop-loss 0 train

# P1 主模型、匹配 Local-only：使用独立 V2 工作目录
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh comm 0 train
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh local 0 train

# 初始化 / 辅助监督单独消融
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh init 0 train
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh aux 0 train

# 可选的旧 local-only 与 null peer 消融
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh local-v1 0 train
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh null 0 train
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh null-local 0 train
```

脚本不修改已有输出。`train` 遇到已经存在的模型 fold 目录会退出；中断后明确使用 `resume`。省略第三个参数时只打印，不会误启动。不要把整段所有命令当作必须立刻执行的任务，按上面的优先级选择。

```bash
# 同一模型中断恢复
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh comm 0 resume

# 完成后的固定 best、100 test×15、TTA 评估
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh comm 0 test
bash /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/agent_v2/run.sh local 0 test
```

脚本默认 seed=0、增强 workers=12、每 50 步诊断、每 25 轮固定验证 patch 诊断；如果环境已有这些变量，会保留显式设置。为严格匹配当前实验，运行前确认打印值及 `audit_experiment.json`，不要改 worker、采样或学习率后仍称同一配置。`BRATS_AGENT_INITIAL_WEIGHTS` 非空会被拒绝，以保证此消融组从头训练。

默认结果仍在 `/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/<trainer>__nnUNetPlans__3d_fullres/fold_0`。若设置非零 seed 且未显式指定结果根目录，脚本自动使用独立 `nnUNet_results_agent_v2_seedN`，避免覆盖 seed 0。已有结果目录不能承载不同 seed。

## 正在训练的 M0 完成后如何 test

使用原代码与原类名，保持正在训练版本的来源：

```bash
cd /data02/chujingyi/nnUNet
PYTHONPATH=/data02/chujingyi/nnUNet LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} nnUNet_raw=/data02/chujingyi/data/nnUNet_raw nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed nnUNet_results=/data02/chujingyi/data/nnUNet_results CUDA_VISIBLE_DEVICES=0 /database2/chujingyi_env/lightmunet/bin/python scripts/brats2021_audit/evaluate_15_modalities.py   --dataset 137 --trainer nnUNetTrainer_BraTSSemanticMissing300   --fold 0 --split test --checkpoint checkpoint_best.pth --masks all15   --manifest /data02/chujingyi/brats_dataset_audit/test100_four_modalities_manifest.json   --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs   --output /data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSSemanticMissing300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities
```

## 每次训练后看什么

- 主要终点：100 test 的 missing14 WT/TC/ET 联合均值；同时报告 all15、k=1/2/3/4 和完整四模态。
- 通信增益：主模型与匹配 Local-only；再与 M0、ModDropLoss 比较。等待各自 complete 后再合并，不比较部分病例。
- `module_diagnostics.jsonl` 中 `AGENT_STEP.v2_residual`、`v2_communication_gradients`、`AGENT_V2_LOSS` 和 `AGENT_V2_PEER_PROBE`。初始化的第一次 residual=0 是设计目标；后续需要检查是否实际学到修正。
- null 的接受质量、按区域的路由和去掉消息后的变化分开解释。允许某些区域/组合下降，不按预设“T1 必须最好”等人为塑造权重。
- 最终多 seed 报告另外列 GPU 时间与峰值显存。病例 bootstrap 不等于训练重复实验。

## 严格统计入口

[compare_test100_agent_runs.py](/data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/compare_test100_agent_runs.py) 接受任意多个 `--run 名称=目录`，必须全部完成、病例一致。可将参照设为 M0 或对应 Local-only；输出用新目录避免覆盖已有分析。

```bash
PYTHONPATH=/data02/chujingyi/nnUNet-agent-v2 LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} /database2/chujingyi_env/lightmunet/bin/python   /data02/chujingyi/nnUNet-agent-v2/scripts/brats2021_audit/compare_test100_agent_runs.py   --run M0=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSSemanticMissing300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities   --run V2=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentCommV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities   --reference M0   --manifest /data02/chujingyi/brats_dataset_audit/test100_four_modalities_manifest.json   --splits /data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json   --output /data02/chujingyi/brats_dataset_audit/architectures/agent_v2/comparison_v2_vs_m0
```

此示例依赖 M0/V2 都已经完成，当前不能运行得到真实 V2 精度。新脚本只读取保存的指标，不再执行推理。
