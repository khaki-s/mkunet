# SAM3 域适配实验，2026-11-17

本目录保存本轮实际实验，正式训练教程在 [06 多卡逐条命令](../06_SAM域微调与多卡逐条命令_20261117.md)。旧原模型、已有预测与原Atlas路线均保留。

## 方法

```mermaid
flowchart LR
  X[完整 FLAIR 切片] --> E[冻结 SAM3 图像编码器\n官方1008输入]
  E --> C[缓存三尺度特征]
  A[原五专家模型 WT mask] --> P[自动点 / 框 / dense mask]
  P --> PE[预训练 SAM prompt encoder\n可微调]
  C --> D[预训练 SAM mask decoder\n可微调]
  PE --> D
  D --> S[SAM WT概率]
  A --> B[原mask的SDF伪概率]
  S --> F[固定全局α融合]
  B --> F
  F --> Y[修正WT\n保持原TC与ET]
  G[仅训练GT] -.官方Focal + Dice监督.-> D
```

当前主实验只优化WT，SAM读取FLAIR，不把四模态清单说成四模态特征融合。三头模式分别使用FLAIR/T1ce/T1ce。原生面内范围不裁切；1008为官方图像编码规格，内部72/144/288特征网格为SAM架构本身。它是二维切片式SAM精修，不是完整三维SAM。

融合并不是保证Dice上升的公式，但有可检查的几何约束。设原mask内正、外负的有符号体素距离为d，伪概率为`p_A=σ(d/2)`，最后`p=(1−α)p_A+α p_SAM`。当`α=0.25`时，即使SAM概率取0或1，能翻转的体素仍须满足`|d|≤2 log 2≈1.386`，即主要限制在原边界附近。它保护深部原标签，但也限制了大范围漏分的修复能力。α由验证集统一选择；这是本项目的保守融合适配，不是原SAMRefiner已经验证的医学性能保证。这里d使用体素距离，当前BraTS为等距网格。

提示在训练、验证、部署时都来自原mask，GT不生成部署输入。完全没有原预测的切片保持原状；不能宣称当前版本解决了完全漏检病灶。训练初始mask来自原主干见过的train320，后续可用train内OOF预测检查该分布差异，不能改用val训练。

## 已完成的实测

| 检查 | 结果 | 证据范围 |
|---|---|---|
| 旧冻结SAM+Atlas gate，固定前4个val病例 | WT −0.626、TC −0.020、ET −0.106 pp | 失败对照；不是全val80 |
| 真SAM encoder→decoder反传 | 编码峰值3.768GiB；原生240²；官方1008 | 训练首例一张切片，GT仅算loss |
| 两卡DDP，一例训练、一例验证 | 两卡参数SHA相同；各卡峰值约0.227GiB；无OOM | 接口检查；选择α=0，没有Dice提升 |
| 固定train4/val4，真实DDP训练5轮 | 最佳非零α仍WT −0.124 pp；α=0无提升 | 253张训练切片、256张验证切片；负结果 |
| 官方解码器数值一致性 | 二值输出100%一致；logits MAE 0.00000654 | 相同真实SAM特征、同提示，CPU核验，不读取GT |
| CPU边界检查 | 3项数据集＋9项流程检查通过 | 包括训练累积尾组与GT边界 |

查看 [旧对照评分](frozen_gate_val4_scores/score.json)、[真实模型反传](verification/real_sam_decoder_gpu5.json)、[DDP rank0](verification/ddp_real_2gpu_fixed/resources_rank0.json)、[DDP rank1](verification/ddp_real_2gpu_fixed/resources_rank1.json)。首次DDP发现的CPU Tensor被搬到CUDA问题已修复；失败日志也保留，没有把首次失败记录删除。

五轮预实验详细结果：[pilot4_run.json](verification/pilot4_run.json)。官方路径核验：[sam_decoder_official_parity_cpu.json](verification/sam_decoder_official_parity_cpu.json)。这排除了明显的直接调用/坐标错位，但不能证明MRI域适配已经有效。PyTorch allocated峰值不包括CUDA驱动上下文等全部进程显存；启动前仍留额外余量。

`cache_train16_WT`、`cache_val8_WT`为固定前缀病例的预实验缓存，不是完整320/80。`pilot_train4_val4_decoder_v1`是固定4例训练、4例验证的探索实验；结果以其history和独立预测评分为准，不能当成正式test100结果。正式训练应执行教程中的无`--limit-cases`命令。

## 验收规则

训练使用320，完整val80选择统一checkpoint与α；α=0意味着未改善，不能作为SAM成功证据。完整val80 WT平均变化须为正，TC/ET均值不退步，再固定全部配置运行test100。预测程序不接收GT；GT仅在单独score命令中读取。报告逐例改善/退步与paired bootstrap区间，验证集模型选择后的区间仅供描述，不能替代独立test确认。

训练和推理都不能数学保证每个病例的Dice上升。WT-only协议能保证TC/ET逐体素保持原值，但对WT的改善必须由未见病例实测。
