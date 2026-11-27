# BraTS 缺失模态 SAM3 LoRA 精修

2026-11-25。训练集使用 320 名病例的 1,920 套真实缺失模态预测，每例六个组合，每组合 128 例。val80 每组合 80 例，共 1,200 套。使用同一个 LegacyV2Loss300 fold_0 checkpoint。训练基线是样本内预测，外部验证按病例分折。

## 可执行的编辑

| 优先单元 | 原生 val80 GT 删除上限 | 固定其他区域后的上限 | 允许的转换 |
| --- | ---: | ---: | --- |
| B 组 mask 2、3 的 WT | +5.99～7.34 pp | +5.73～7.04 pp | ED→BG，增补时 BG→ED |
| C 组 mask 1、4、5、8、9、12、13 的 ET | +15.81～20.36 pp | +15.81～20.36 pp | ET→NCR，增补时 NCR→ET |
| C 组的 TC | +6.62～11.04 pp | +0.10～0.34 pp | NCR→ED。ET→ED 由 TC 和 ET 同时批准 |

上限使用 GT 挑选正确编辑，衡量可达范围。实际采用病例级配对 Dice。A 组在本轮 priority 策略中采用原基线，提供 `all` 范围供后续比较。mask 8 ET 的纯概率阈值折外参考是 +0.340 pp，95% CI [+0.077, +0.598]。它来自单区域阈值诊断，比较时要统一层级写回。 [val80 原始上限](../../sam_protocol/addition_gate_missing15/bounds_val80/summary.csv) · [第 14 份调研](../../14_缺失模态SAM监督精修_方向与代码计划_20261125.md)

## 实现与训练

- 新代码在 `nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/foundation_prompt_v2/missing15_refiner/`。训练、推理及评分各有独立入口。
- `cache_features.py` 以病例分 GPU。使用冻结 SAM3 的 1008² encoder，原生轴位输入按单模态 1–99 百分位转成灰度 RGB。三个官方特征尺度以 FP16 保存。同一病例内，同一模态和切片共享特征。包索引结合原始回执、缓存哈希和切片调度版本。缓存中只有 MRI 特征、基线标签和基线概率。
- `dataset.py` 从原导出器的组合顺序读取均衡子集。切片调度同时覆盖非空区域和有概率支持的空目标切片，其中 TC 和 ET 共享候选平面。预算训练每病例–组合–区域最多 3 张，验证和测试最多 5 张。预算为 0 时使用全部符合条件的切片。分片未覆盖的体素直接保留基线。
- `model.py` 复用官方预训练 SAM3 prompt encoder 和 mask decoder。Q/V LoRA 的 up 权重零初始化，起点保留原 SAM 解码器的输出。正负点、框和概率加 SDF 提示都由基线决定。训练损失是原 Focal + Dice，加上基线错误体素和正确体素的分项监督。GT 只进入训练损失、val80 校准评分和最终 test100 评分。
- `train.py` 用 DDP、每 rank 单切片、FP16 和梯度累积训练 decoder，并保存 checkpoint 和每卡资源信息。正式运行使用四卡、两轮、累积 8，正常一步的有效 batch 为 32。训练预算固定后用最终 checkpoint 进入 val80。诊断运行独立。
- `infer.py` 保存被查询切片的 SAM 分数。校准结合基线置信度以及增、删阈值。在每个组合里按原生标签移位，冲突体素保留原标签，关闭的区域逐体素保持基线。每组内的模态图像仍由单通道 SAM 编码，跨切片优先级用于调度。
- `select_val80.py` 采用外层五折评估与内层五折选择编辑模式。候选包含关闭、仅增、仅删、双向和联合 TC/ET。均值为正、逐项配对 bootstrap 95% CI 下限为正、改善病例多于退步病例才允许启用。写出逐病例折外结果和 `frozen.json`。同时报告已查询切片内、其他区域固定的删除上限，以及同一批切片与同一层级写回下 mask 8 ET 的 0.30 纯阈值对照。区间按单元计算，供预先设定的门控使用。
- `apply_test.py` 将纯推理和评分分开。对启用组合重导出基线概率，逐例核对导出标签和官方测试预测一致后执行编辑。关闭组合直接引用官方基线 mask。最终重新评分 100×15 套，对照官方逐病例 Dice。结果包括 WT/TC/ET、ED/NCR、改动体素数、逐病例差和区间。

## 运行与结果

环境使用 `/database2/chujingyi_env/nninteractive/bin/python`。补装的 SAM3 依赖位于同一环境的 `sam3_refiner_deps/`，启动脚本会为本任务加载该目录。缓存、训练和正式流水线均提供可恢复的启动入口。

```bash
BRATS_REFINER=/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/foundation_prompt_v2/missing15_refiner
BRATS_RUN=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/sam_protocol/refiner/sam3_qv_priority_v1
bash "$BRATS_REFINER/run_pipeline.sh" 0,2,3,4 "$BRATS_RUN" 2 3 5 priority
```

正式流水线按训练缓存、DDP、验证缓存与推理、val80 冻结、test100 推理和评分推进。进度见 `logs/pipeline.log` 与各 GPU 日志。正式结果为 `val80_summary.csv`、`val80_per_case.csv`、`test100_summary.csv` 和 `test100_per_case.csv`。关闭单元能保证与原基线一致，启用单元的 test100 优劣以独立配对结果为准。

下一轮先依据实际改动量和折外收益判断是候选覆盖不足，还是模型误删过多。用相同的切片、ROI 和写回比较纯概率阈值、轻量无 SAM 精修与 SAM3-LoRA。若收益集中在相邻切片一致的候选，再试 2.5D 体积读出。若样本内与 val80 的错误分布差异明显，优先换成 train320 内部折外基线进行同条件复验。
