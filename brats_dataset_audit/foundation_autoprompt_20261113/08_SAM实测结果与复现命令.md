# SAM3 后处理实测与复现

Dice 变化为同病例配对均值，单位为百分点。`train4` 是原 train320 的前四例 00002、00005、00006、00008。`val4` 是原 val80 的前四例 00020、00022、00035、00036。域微调的 val8 与 val4 有病例重叠。保留既有划分和五专家初始预测，未运行正式 train320、完整 val80 或新的 test100。

| 方法与评估范围 | WT | TC | ET |
|---|---:|---:|---:|
| SAM3 软 mask + 点框 → Atlas 原体积融合，train4 训练内 | +0.9287 | +0.1038 | +0.0505 |
| 同一原体积融合模型，val4 | −0.6256 | −0.0199 | −0.1062 |
| SAM3 WT 域微调，train16→val8，选中 α=0 | 0 | 0 | 0 |
| SAM3 点框 → PromptMoE → nnInteractive 192³，val4 | 0 | 0 | −0.0010 |

[原体积融合 train4](sam_full_native/pilot_train4_v1/train_diagnostics_mask_box_point/report.json) · [原体积融合 val4](sam_full_native/pilot_train4_v1/val80_pilot4_scores/score.json) · [域微调 val8](sam_domain_20261117/pilot_train16_val8_decoder_v1/val8_scores/score.json)

原体积模型在 train4 的 SAM 直接替换 WT/TC/ET 分别变化 −1.847/−12.351/−19.807 pp。两源逐体素 GT Oracle 对应 +3.053/+2.379/+4.044 pp。学习的融合器利用了一部分训练内互补，但在 val4 四例 WT 全降。错误分解显示 WT 扩张找回 1,426 个漏分体素，同时新增 6,293 个背景假阳性体素。后续可比较训练内折外初始 mask、正负分歧分开建模，并训练拒绝有害扩张的门控。[逐病例错误分解](sam_domain_20261117/verification/固定val4_旧SAM融合下降原因.md)

域微调 train16→val8 的八轮非零候选中，最好的 WT 仍下降 0.0320 pp，对应第 1 轮 α=0.25。选中的 α=0 使用原始 mask。真实双卡 DDP 的参数一致性与显存证据来自另一个接口验证实验，train16→val8 日志为单卡。[八轮历史](sam_domain_20261117/pilot_train16_val8_decoder_v1/history.json) · [双卡检查](sam_domain_20261117/verification/ddp_real_2gpu_fixed/resources_rank0.json)

## 点框候选与显存诊断

新版在固定 val4 对三例选择 STOP，仅对 00036 执行一个 ET 负点框。WT 和 TC 的逐病例 Dice 均保持原值。ET 总体由 92.313891% 变为 92.312883%，平均 −0.001008 pp。此次小样本验证只说明该配置未达到 WT 提升目标。推理阶段用无 GT 清单，GT 由后续 score 阶段独立读取。[val4 评分](sam_selfprompt_20261118/pilot_train4_val4_v3/val4_scores/summary.json) · [动作记录](sam_selfprompt_20261118/pilot_train4_val4_v3/val4/predictions.json)

新版用两组 GPU 各采集两个训练病例，合并后训练路由器。16 个点框中，2 个点的方向与 GT 一致，0 个动作获得正 WT 优先加权奖励。和 STOP 一起逐头单独挑选时，WT、TC、ET 的候选 Oracle 增益分别为 +0.001483、+0.000364、0 pp。对这一小组病例，提高路由器容量之前，应先改善提示候选。原旧单点配置的 4/20 个正宏收益与此处的加权奖励需各按对应定义解读。[训练反馈](sam_selfprompt_20261118/pilot_train4_val4_v3/train_feedback_report/feedback_summary.json) · [点框几何审计](sam_selfprompt_20261118/pilot_train4_val4_v3/train_feedback_report/point_geometry.json)

两个分片均完成。SAM 峰值 allocated/reserved 约 3.55/3.92 GiB，192³ nnInteractive 约 4.87/7.17 GiB。val4 预测同样无 OOM，nnInteractive 峰值约 4.87/7.16 GiB。[验证显存](sam_selfprompt_20261118/pilot_train4_val4_v3/logs/predict_memory.json)分块卷积的 V100 FP16 数值对照通过，平均绝对差约 4.0×10⁻⁸，最大差 0.00391。[分片 0 显存](sam_selfprompt_20261118/pilot_train4_val4_v3/logs/collect_memory_0.json) · [分片 1 显存](sam_selfprompt_20261118/pilot_train4_val4_v3/logs/collect_memory_1.json) · [GPU 数值对照](sam_selfprompt_20261118/pilot_train4_val4/logs/tiled_fp16_parity.json)

## 复现原体积融合

使用新的 run 名称，GPU 号按空闲资源替换。以下命令复现四例诊断，不需要重新生成原五专家 nnU-Net 预测。collect 按病例分卡，train 按区域分卡；输入 MRI 保持原生体积，SAM 保持官方 1008²。

```bash
BRATS_ROOT=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113
BRATS_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
BRATS_SAM_RUN=native_train4_reproduction
export PYTHONPATH= PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv
"$BRATS_PY" "$BRATS_ROOT/run_sam_full_native.py" collect --run-name "$BRATS_SAM_RUN" --gpus 4,5 --limit-cases 4
"$BRATS_PY" "$BRATS_ROOT/run_sam_full_native.py" train --run-name "$BRATS_SAM_RUN" --gpus 4,5,0 --epochs 30
"$BRATS_PY" "$BRATS_ROOT/run_sam_full_native.py" diagnose --run-name "$BRATS_SAM_RUN" --gpus 4
"$BRATS_PY" "$BRATS_ROOT/run_sam_full_native.py" predict --run-name "$BRATS_SAM_RUN" --gpus 4 --limit-cases 4
"$BRATS_PY" "$BRATS_ROOT/run_sam_full_native.py" score --run-name "$BRATS_SAM_RUN" --limit-cases 4
```

输出在 `sam_full_native/$BRATS_SAM_RUN/`。三个训练头原生体积的峰值 allocated/reserved 均约为 3.66/4.61 GiB，val4 预测约 3.93/4.31 GiB。train320 路线用新的 run 名称，并在 collect、predict、score 中省略 `--limit-cases`。当前 val4 降低，应先改进方法并用训练内留出检查后再决定是否扩大。

## 复现 SAM 点框与 nnInteractive

`--device` 是 SAM 和路由推理卡，`--nninteractive-device` 是 192³ nnInteractive 卡。下列 `CUDA_VISIBLE_DEVICES=1,2` 表示物理 GPU 1 跑 nnInteractive、物理 GPU 2 跑 SAM。路由器训练用 CPU。配置将大卷积按深度 16 层分段计算，每段保留一层输入 halo 并写回完整层输出，后续归一化仍接收完整特征图。原始 192³ 网络输入和权重保留。正式采集如需两组卡，用互不重叠的进程分别传 `--num-shards 2 --shard-index 0/1`，两个输出目录分开，使用 `merge-feedback --datasets 分片0/dataset.json 分片1/dataset.json --output 合并目录`，然后用合并的索引训练。

```bash
BRATS_ROOT=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113
BRATS_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
BRATS_CLI=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_prompt.py
BRATS_CFG="$BRATS_ROOT/sam_selfprompt_20261118/config_wt_priority_pointbox192.json"
BRATS_RUN="$BRATS_ROOT/sam_selfprompt_20261118/train4_val4_reproduction"
export CUDA_VISIBLE_DEVICES=1,2 PYTHONPATH= PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
mkdir -p "$BRATS_RUN/logs"
"$BRATS_PY" "$BRATS_CLI" collect --manifest "$BRATS_ROOT/manifests/train320.json" \
  --config "$BRATS_CFG" --output "$BRATS_RUN/feedback" --limit-cases 4 --rounds 1 \
  --device cuda:1 --nninteractive-device cuda:0 --cuda-stats "$BRATS_RUN/logs/collect_memory.json"
"$BRATS_PY" "$BRATS_CLI" feedback-report --dataset "$BRATS_RUN/feedback/dataset.json" \
  --output "$BRATS_RUN/train_feedback_report" --margin-pp 0.02
"$BRATS_PY" "$BRATS_CLI" train --datasets "$BRATS_RUN/feedback/dataset.json" \
  --output "$BRATS_RUN/router" --device cpu --epochs 60
"$BRATS_PY" "$BRATS_CLI" predict --manifest "$BRATS_ROOT/manifests/val80.deployment.json" \
  --config "$BRATS_CFG" --checkpoint "$BRATS_RUN/router/checkpoint_last.pth" --output "$BRATS_RUN/val4" \
  --limit-cases 4 --margin-pp 0.02 --device cuda:1 --nninteractive-device cuda:0 \
  --cuda-stats "$BRATS_RUN/logs/predict_memory.json"
"$BRATS_PY" "$BRATS_CLI" score --manifest "$BRATS_ROOT/manifests/val80.json" \
  --predictions "$BRATS_RUN/val4/predictions.json" --output "$BRATS_RUN/val4_scores"
```

源码检查覆盖点框边界、压缩卷积工作区、BF16 路由输出转 FP32、分片合并和训练/推理 GT 隔离。30 项流程测试加 9 项局部执行器测试通过。[流程测试](sam_selfprompt_20261118/pilot_train4_val4_v3/logs/protocol_regression.log) · [局部执行器测试](sam_selfprompt_20261118/pilot_train4_val4_v2/logs/local_backend_regression.log)

后续开发步骤和对照见 [07 代码计划](07_SAM原尺寸融合与自提示_代码计划.md)。
