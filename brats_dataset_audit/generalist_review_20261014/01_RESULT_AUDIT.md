# BraTS 缺失模态结果与比较资格核查

日期：2026-10-14。按照本轮最新决定，**SemanticMissing 当前结果不进入正式比较，也不用于选择新模型的结构、损失或超参数**。它的逐病例中间统计仅保留为审计记录。

## 1. SemanticMissing 为什么暂时不能作为完成的 300 轮对照

类名中的 `300` 表示计划训练预算。实际读取到的是：

| 实验 | 测试采用的 checkpoint | checkpoint 内 current_epoch | stage_epoch | 训练是否完成 |
|---|---|---:|---:|---|
| ModDrop300 | checkpoint_best.pth | 298 | 297 | final=300，已完成 |
| ModDropLoss300 | checkpoint_best.pth | 298 | 297 | final=300，已完成 |
| SemanticMissing300 | checkpoint_best.pth | **164** | **163** | 日志进入 index=164 后中断；无 final |
| AgentCommV2Loss300 | checkpoint_best.pth | 298 | 297 | final=300，已完成 |
| AgentLocalV2Loss300 | checkpoint_best.pth | 298 | 297 | final=300，已完成 |

SemanticMissing 的 `checkpoint_latest.pth` 为 current_epoch=150；best 为164。测试完成了100×15，并不意味着被测模型完成了300轮训练。164轮还没有走完原来的300轮多项式学习率衰减，因而不能用此结果判定专家融合必然更差。

证据：[checkpoint 内部记录](analysis/checkpoint_epochs.json)、[比较资格](analysis/eligibility.json)。原日志：`nnUNetTrainer_BraTSSemanticMissing300__nnUNetPlans__3d_fullres/fold_0/training_log_2026_9_30_07_19_04.txt`。未找到足以判定中断原因的记录，不能擅自归因为 OOM 或硬件错误。

若论文需要回答“在同样缺失训练下，增加四个单模态专家是否有收益”，仍需补完 SemanticMissing。用户后续自行补跑；本轮不启动。原类未修改，可在原环境使用：

```bash
BRATS_AUDIT_SEED=0 nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSSemanticMissing300 --c
```

nnU-Net 通常从 latest 恢复，所以这里可能从150轮继续；不要把 best 文件改名覆盖 latest，也不要把 `-pretrained_weights` 当作严格续训。补完后重新评估至新目录，保留本次旧结果。

## 2. 初始化核查：共同主干相同，不是“虽然 seed 一样但主干随机不同”

读取各实验 `audit_experiment.json`，共同 joint 编码器与解码器的训练前哈希相同：

```text
encoder f8814d7d64cc1282c4a0e6c2c8a6c85b4abc4ad8ef8eba0b7db9046a1afe7ae0
decoder 36efd30bb863958a6646ce114d2aa16053102f6e7e6b744c09df7238fdf93c6f
```

seed=0、逻辑 batch 的增强种子机制、patch=128×160×112、batch=2相同。这里比较的是共有主干；不存在的额外专家当然不能与 baseline 做参数逐一相等比较。相同种子控制初始化和数据随机性，不会让不同损失/计算图的后续梯度相同。证据：[训练配置](analysis/training_metadata.json)。

## 3. 当前可用结果：100例内部留出测试，不是80例验证

固定相同100个病例、15种非空组合、GT、TTA和输入处理协议进行核对。下面为14种缺失组合的病例等权平均，单位为 Dice 百分数；三区域平均不是重新计算体素级 Dice。

| 模型 | WT | TC | ET | 三区域平均 |
|---|---:|---:|---:|---:|
| ModDrop300 | 88.144 | 84.636 | 76.109 | 82.963 |
| **ModDropLoss300** | **88.261** | **84.892** | **76.365** | **83.173** |
| LocalV2 | 88.610 | 84.970 | 76.458 | 83.346 |
| CommV2 | 88.496 | 84.917 | 76.410 | 83.274 |

全模态三区域平均分别为91.302、91.380、91.543、91.624。确实存在不同组合/区域互有高低，不能用一两个组合挑选结论。

**损失一致的主 baseline 应为 ModDropLoss300**；ModDrop300 作为标准区域损失 baseline 同时报告。相对于 ModDropLoss，CommV2 的 missing14 平均差只有 +0.102 个百分点，病例配对 bootstrap 95%区间为[−0.119,+0.319]。CommV2 相对 LocalV2 为 **−0.072** 个百分点，区间 **[−0.247,+0.122]**，尚不能宣称通信优于局部修正。

这些区间以病例为抽样单位，将同一病例的模态组合绑定；不是把1500个 case-mask 当作独立患者。它们反映本次已训练模型的病例抽样不确定性，**没有覆盖训练 seed 的不确定性**。主要结论应再用多个训练种子验证。

数据：[汇总](analysis/vs_ModDropLoss300/summary.csv)、[对 ModDropLoss 的配对差](analysis/vs_ModDropLoss300/paired_vs_reference.csv)、[对 LocalV2 的配对差](analysis/vs_AgentLocalV2Loss300/paired_vs_reference.csv)。这些原始审计表仍含被排除的 SemanticMissing 行，读取时以本文件与 `eligibility.json` 为准。

## 4. 下一步比较顺序

1. 第一批先跑 GeneralistLegacyLocal 与 GeneralistLegacy，与已完成的四专家LocalV2/CommV2构成“4/5专家×局部/通信”2×2消融。
2. SemanticMissing由用户另行补齐；补齐前不影响上述实验。完成后与ModDropLoss比较“单模态专家+融合”的收益。
3. 可选 GeneralistNoComm 与完整 SemanticMissing 比较第五专家的增加。
4. 第二批 GeneralistV2 与 GeneralistLocal 比较包含自身且有门控的新通信；两者参数结构、损失和训练预算一致。
5. Ungated 与主模型比较输出门控；Legacy 与 Ungated 比较保留自身注意力的作用。

test100 只用于预先固定方案的最终报告；本轮不依据其困难病例修改采样器、筛除病例、确定门控阈值或回灌标签。正式模型选择用原80例验证集。报告 missing14、all15、full、k=1/2/3/4、无T1ce、WT/TC/ET及ED/NCR，避免一个汇总数掩盖退步。
