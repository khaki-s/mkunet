# BraTS2021：缺失模态、协作 Agent 与 LoMix 实施说明

日期：2026-09-23。对应 [代码计划](MISSING_MODALITY_AGENT_CODE_PLAN_20260923.md) 第 10 节前三个阶段。

**三个部分均已实现，并完成技术检查。没有启动新的 300 轮正式训练，尚无新模型的准确率结论。** 原 `semantic_*.py` 保留；其 SHA256 与原 SemanticMoE 代码清单一致。实现使用现有轻量专家和 nnU-Net 主干，未改 vendor UNet 源码。

## 1. 已实现的行为

| 部分 | 实际实现 |
|---|---|
| 缺失模态 M0 | 四通道槽位固定为 T1/T1ce/T2/FLAIR；显式病例 mask；增强之后丢弃模态；单个模型支持 15 个非空组合；router 在 softmax 前屏蔽缺失项；按样本子批次跳过缺失专家；辅助损失先对每例存在专家平均，再对病例平均 |
| 四模态 agent A1 | 单模态 UNet 产生局部预测和约 1/8 decoder 状态；仅存在 agent 之间进行一次区域消息交换；用 `tanh(rho)` 控制预测残差修正；保留通信前独立监督；单模态没有跨模态消息；缺失 agent 的专属消息投影也跳过 |
| LoMix-style3D A2 | 对 joint decoder 三个较高分辨率输出做 `(0,1)`、`(0,2)`、`(0,1,2)` 混合；区域尺度权重 alpha 与辅助损失权重 omega 可学习；保留固定主损失；辅助目标为非负 BCE+1−Dice；参数纳入 optimizer/checkpoint；推理跳过此辅助监督 |
| 真实少文件推理 | 一个实际 NIfTI 即可输入；按名称映射槽位、内存填零；只使用可用影像确定裁剪和归一化；缺失通道跳过归一化；mask 传给每个滑窗和 TTA；使用 nnU-Net 原几何导出 |
| 诊断与评估 | 训练梯度、可用次数、路由、beta、logit RMS、通信注意力、LoMix 权重；固定验证 patch 的 15 组合及通信前后指标；真实病例的 WT/TC/ET/ED/NCR、FP/FN 体积、HD95、输入移除差值和病例配对 bootstrap |

这是基于论文思路的 3D 适配，不称为 SimMLM/LoMix 的严格复现。MoFe、teacher 蒸馏、可靠性校准没有加入本轮实现。

## 2. Trainer 与实验对应关系

注册文件：[nnUNetTrainer_BraTSModalityAgent300.py](../nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSModalityAgent300.py)。每个类使用独立结果目录。

| 实验 | 可运行类名 |
|---|---|
| 普通 nnU-Net + 相同模态 dropout | `nnUNetTrainer_BraTSModDrop300` |
| ExclusiveLoss + 相同模态 dropout | `nnUNetTrainer_BraTSModDropLoss300` |
| M0，缺失模态语义专家 | `nnUNetTrainer_BraTSSemanticMissing300` |
| 可用专家均匀融合 | `nnUNetTrainer_BraTSSemanticMissingUniform300` |
| M0 + mask 条件 beta | `nnUNetTrainer_BraTSSemanticMissingBeta300` |
| A1，消息交换与预测修正 | `nnUNetTrainer_BraTSAgentCommLoss300` |
| 与 A1 相同参数量、只有局部修正 | `nnUNetTrainer_BraTSAgentLocalLoss300` |
| A2，A1 + LoMix | `nnUNetTrainer_BraTSAgentLoMixLoss300` |
| 独立消融：M0 + LoMix、不加通信 | `nnUNetTrainer_BraTSSemanticMissingLoMix300` |

除普通 ModDrop 对照外，以上类保留现有 ExclusiveHierarchyLoss。所有类使用总计 300 轮，沿用原 SGD/Poly、数据增强和逻辑 batch 随机流；首版与原审计 trainer 一样仅支持单 GPU `3d_fullres`。

## 3. 300 轮阶段和恢复语义

- Epoch 0–49：完整输入；joint 主监督和专家平均辅助监督，专家系数 1；融合、通信和 LoMix 关闭。
- Epoch 50–99：启用缺失模态采样与语义融合；专家和融合辅助损失系数各 0.25。
- Epoch 100–299：通信类启用一次消息交换；LoMix 类的系数在 100–119 轮从 0 增至 0.1。

每步先均匀抽模态数，再在该模态数的组合内均匀抽样。完整四模态概率为 1/4，**不是 15 个模式等概率**。采样由 seed、逻辑步、样本索引和独立随机流确定，不消耗原增强 RNG。

断点保存网络、优化器、AMP scaler、阶段 buffer 和下一次 mask 逻辑步。恢复校验 trainer、seed、采样策略、fold、batch、plans、dataset.json 和 split。支持 nnU-Net 正常的 epoch 边界续训；不伪装支持任意 batch 中间的恢复。

在线绿色曲线仍是完整输入 patch 的 pseudo-Dice。默认每 25 轮对固定验证 patch 评估 15 个模式，这只用于诊断；`checkpoint_best` 不代表 15 模式全病例最优。主实验统一用 `checkpoint_final.pth`。

## 4. 文件职责

实现目录：[nnunetv2/utilities/brats2021_audit](../nnUNet/nnunetv2/utilities/brats2021_audit/)。

| 文件 | 职责 |
|---|---|
| [missing_modality.py](../nnUNet/nnunetv2/utilities/brats2021_audit/missing_modality.py) | 15 masks、位编码、输入校验、独立随机采样 |
| [agent_blocks.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_blocks.py) | 兼容原权重键的 decoder 状态、稀疏专家、masked router、条件 beta、消息与修正 |
| [agent_network.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_network.py) | joint/agent 融合、阶段 buffer、原 tensor/list 输出协议 |
| [agent_losses.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_losses.py) | 存在分支归一化、LoMix 辅助监督 |
| [agent_resize.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_resize.py) | 保持三线性插值语义的确定性 CUDA 反向传播 |
| [agent_trainer.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_trainer.py) | 300 轮训练、在线/实际验证、保存恢复及初始化迁移 |
| [agent_diagnostics.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_diagnostics.py) | 路由、梯度、输出边/消息边干预 |
| [missing_predictor.py](../nnUNet/nnunetv2/utilities/brats2021_audit/missing_predictor.py) | 少文件预处理、显式 mask、滑窗/TTA、原几何导出 |
| [agent_evaluate.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_evaluate.py) | 两种评估协议、逐病例统计、输入移除与配对比较 |
| [convert_semantic_checkpoint.py](../nnUNet/nnunetv2/utilities/brats2021_audit/convert_semantic_checkpoint.py) | 严格白名单权重迁移，不迁移优化器、不冒充续训 |
| [agent_check.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_check.py) | 核心 mask、梯度、稀疏执行及原模型等价检查 |
| [agent_integration_check.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_integration_check.py)、[agent_runtime_check.py](../nnUNet/nnunetv2/utilities/brats2021_audit/agent_runtime_check.py) | trainer 恢复、完整 patch、真实文件、b2nd actual validation 和诊断入口检查 |

PyTorch 2.0.1 的原 CUDA 三线性插值反向不支持严格确定性。本实现前向仍调用相同插值，反向使用可分离线性插值矩阵的伴随计算；已与原生 CPU 双精度梯度比较。没有关闭项目现有的确定性设置。

## 5. 使用环境及正式训练

以下环境是本机已验证的环境；GPU 编号应按实际空闲情况选择。这里给出的训练命令**尚未执行**。

```bash
cd /data02/chujingyi/nnUNet
export PATH=/database2/chujingyi_env/lightmunet/bin:$PATH
export LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib:${LD_LIBRARY_PATH:-}
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
export nnUNet_compile=False
export nnUNet_wandb_enabled=False
export BRATS_AUDIT_SEED=0
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export BRATS_DIAG_EVERY=50
export BRATS_ABLATE_EVERY=25

# 先运行 M0；5 是示例 GPU 编号。
CUDA_VISIBLE_DEVICES=5 nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSSemanticMissing300

# A1 / A2 分别使用独立类名。
CUDA_VISIBLE_DEVICES=5 nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSAgentCommLoss300
CUDA_VISIBLE_DEVICES=5 nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSAgentLoMixLoss300
```

训练结束时，新类的 `perform_actual_validation` 会执行 **80 val × 15 模式**，结果写入该 fold 的 `validation_15m/`。这比原来的单模式实际验证耗时更多。它使用同一 checkpoint 和受控预处理协议；单文件使用能力另由真实少文件入口提供。

普通 nnU-Net + ModDrop 与 ExclusiveLoss + ModDrop 应使用相同阶段、预算和 seed 作为主要对照。原脚本 `scripts/brats2021_audit/run_experiment.sh` 带有自动关机命令，本实施说明使用上面的直接入口。

正常续训在相同类名命令后加 `--c`，不跨类续训。若初始化时设置过 `BRATS_AGENT_INITIAL_WEIGHTS`，续训前取消该环境变量；恢复使用新实验 checkpoint 自带的来源记录和权重。

## 6. 真正只输入一个模态

清单可为一个病例对象、病例列表，或 `{"cases": [...]}`。例如只给 T1ce：

```json
{
  "case_id": "example_case",
  "modalities": {
    "T1ce": "/absolute/path/example_t1ce.nii.gz"
  }
}
```

路径替换为真实影像；不需要制造另外三个空 NIfTI。名称支持大小写匹配，规范名称为 T1/T1ce/T2/FLAIR。多个存在模态必须具有一致的 shape/affine。

```bash
python scripts/brats2021_audit/predict_missing_modalities.py \
  --manifest /path/to/available_modalities.json \
  --model-folder "$nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentCommLoss300__nnUNetPlans__3d_fullres/fold_0" \
  --checkpoint checkpoint_final.pth \
  --output /data02/chujingyi/brats_dataset_audit/new_agent_predictions
```

输出包括分割 NIfTI、病例路由记录和带 checkpoint SHA 的 manifest。默认 TTA，`--disable-tta` 可关闭；`--save-probabilities` 可另存概率。输出目录要求为空，避免覆盖已有结果。

## 7. 15 种模式评估与贡献图

默认编码 `T1 + 2*T1ce + 4*T2 + 8*FLAIR`；展示顺序为 `1,2,4,8,3,5,9,6,10,12,7,11,13,14,15`。

### 7.1 受控预处理验证

```bash
python scripts/brats2021_audit/evaluate_15_modalities.py \
  --dataset 137 --fold 0 --split val \
  --trainer nnUNetTrainer_BraTSAgentCommLoss300 \
  --checkpoint checkpoint_final.pth --masks all15 \
  --output /data02/chujingyi/brats_dataset_audit/evaluation_15m/A1/val

python scripts/brats2021_audit/plot_agent_contributions.py \
  --evaluation /data02/chujingyi/brats_dataset_audit/evaluation_15m/A1/val
```

`--baseline-csv /path/to/baseline/per_case_metrics.csv` 可同时输出配对 bootstrap。两边病例、mask 和区域键必须一致。默认用病例作为重采样单位，将同病例的 15 种模式共同重采样。

### 7.2 实际少文件协议

给评估命令增加 `--manifest /path/to/four_modality_source_cases.json --gt /path/to/internal_label_gt`。每个模式只读取其存在的模态，再重新裁剪和归一化。评估全部 15 种模式时，源病例需要有四种模态以便产生所有子集；这与日常推理只提供一份影像不冲突。

100 例留出使用 `--split test --manifest ... --gt ...`；入口检查与该 fold 的 train/val 无交集。GT 必须是内部 `0/1/2/3` 标签，原始 `0/1/2/4` 不可直接传入。

### 7.3 输出和解释

- `per_case_metrics.csv`：病例 × 模式 × WT/TC/ET/ED/NCR，含 Dice、FP/FN mm³、HD95 和空类别状态。
- `summary_by_mask.csv`、`summary_by_cardinality.csv`：逐模式和模态数统计，同时给完整输入、缺失模式宏平均所需数据。
- `routing_per_case.csv`：先在病例内平均滑窗/TTA，再对病例等权统计；包含 beta、有效融合系数和通信前后 logit RMS。
- `input_removal_delta.csv`：真实子集推理之间的 Dice 差，保留负值；移除唯一模态后为空集时记 N/A。
- `routing_heatmap.png/pdf`、`beta_heatmap.pdf`、`effective_weights.png/pdf`、`contribution_delta_heatmap.png/pdf`：从上述真实 CSV 生成。
- `completed/mask_XX/<case>.json`：包含每个完成项的指标、原始滑窗/TTA 路由和预测 SHA；输入、代码、模型及协议完全相同时允许安全续跑评估。

双方都为空的 Dice 按当前 nnU-Net 规则记 undefined，并报告有效病例数；单边为空的 HD95 不伪装成有限好分数，单独统计失败数。图中的 ED/NCR 来自预测标签，不把 WT/TC 路由重新命名成 ED/NCR。

`AGENT_15_MASK_PATCH_PROBE` 还记录完整输入下的 9 个干预：均匀输出融合、4 次删除输出连接、4 次删除发送消息。joint 仍保留原输入，因此这些诊断与实际输入移除明确分开。

## 8. 旧 checkpoint 的显式迁移

默认主实验仍从头 300 轮。需要调试或独立微调时，可先生成仅含权重的迁移文件：

```bash
python -m nnunetv2.utilities.brats2021_audit.convert_semantic_checkpoint \
  --source "$nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSSemanticMoELoss300__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth" \
  --target-trainer nnUNetTrainer_BraTSAgentCommLoss300 \
  --output /data02/chujingyi/brats_dataset_audit/migrated_comm_weights.pth
```

此文件不能当 `--c` checkpoint。新训练可用环境变量 `BRATS_AGENT_INITIAL_WEIGHTS=/path/to/migrated_comm_weights.pth` 显式初始化；必须另设 `nnUNet_results` 目录，与从头训练隔离。训练 manifest/checkpoint 会记录来源、预训练轮数和 SHA；后续续训直接使用新实验 checkpoint，不依赖外部迁移文件。

这种实验应报告为“300 轮预训练 + 适配训练”，不混入从头 300 轮的公平比较。迁移器不会搬旧 optimizer，也不默默忽略旧权重缺失。

## 9. 已执行的检查与证据

| 检查 | 结果与证据 |
|---|---|
| 15 个 mask、采样隔离、空集合拒绝 | 通过；[核心报告](agent_core_checks_20260923.json) |
| 完整输入与原 SemanticMoE 初始化/输出一致 | 通过；缺失分支未执行、有效全零背景 patch 不误判、隐藏通道改值不改变预测、混合 batch 与逐例一致 |
| 梯度与 DS | 缺失专家及专属消息投影无梯度；存在专家、rho、激活后的消息 attention、LoMix 有梯度；DS-off 最终输出一致 |
| 优化器及阶段恢复 | 参数全部纳入 optimizer；49→50、99→100、119→120 边界恢复后下一步网络状态逐位一致；[最终恢复报告](agent_final_resume_20260923.json) |
| 真实计划 CUDA+AMP | `batch=2, patch=128×160×112`、四模态、通信+LoMix 同时启用；峰值分配 **6.70 GiB**、保留 **10.41 GiB**；[完整 patch 报告](agent_full_patch_20260923/report.json) |
| 真实 SemanticMoE checkpoint 迁移 | 完整输入输出最大绝对差 **0.0**；来源 SHA 已记录在完整 patch 报告 |
| 真实单文件推理 | 实际 `BraTS2021_00537_0002.nii.gz`，只给 T2；16 次滑窗/TTA 前向，原 shape/affine 保留；只作为技术检查，不作为缺失训练后的准确率 |
| 单文件和完整病例 15 模式评估 | 合成病例全部通过，几何错位会拒绝，CSV/绘图可生成；[集成报告](agent_integration_20260923/report.json) |
| 实际验证入口、b2nd、诊断、完整 TTA | 直接运行 trainer 的 actual-validation，经 b2nd 读取完成 15 模式；DS/训练模式恢复；八种 TTA 都传入同一 mask；9 个独立分支干预；[运行入口报告](agent_runtime_final_20260923/report.json) |
| 保存后通过正式 CLI 加载 | 新 checkpoint 的 trainer 自动发现、阶段恢复、单文件推理与几何导出通过；真实 `continue_training=True` 可恢复，改变 fold/batch/plans 会拒绝；[最终入口报告](agent_final_entry_20260923/report.json) |

合成验证图位于 `agent_integration_20260923/synthetic_evaluation_15m/`，图上标明 **Synthetic verification fixture — not research results**。它用于验收绘图与数据处理，不是 agent 已学出医学分工的证据。

上述显存是本机 V100、PyTorch 2.0.1、一次完整计划检查的记录，不是训练全过程上界；未重新训练 300 轮，也未对 80/100 个真实病例执行新模型的全部 15 模式。正式准确率和 T1ce/ET、FLAIR/ED 分工的效应量，需要随后训练与固定评估获得。

本轮代码、文档及验证报告的 SHA256 见[交付清单](MODALITY_AGENT_CODE_MANIFEST_20260923.json)。清单同时记录原 SemanticMoE 源文件未改动的核对结果。

## 10. 复跑技术检查

使用第 5 节环境；检查时将 `nnUNet_results` 指向临时目录，不写正式实验目录。每轮集成检查选择新的输出目录，保留已有证据。

```bash
export nnUNet_results=/tmp/brats_agent_check_results
export BRATS_DIAG_EVERY=0
export BRATS_ABLATE_EVERY=0

CUDA_VISIBLE_DEVICES=5 python -m nnunetv2.utilities.brats2021_audit.agent_check \
  --device cuda --output /data02/chujingyi/brats_dataset_audit/new_core_check.json

CUDA_VISIBLE_DEVICES=5 python -m nnunetv2.utilities.brats2021_audit.agent_integration_check \
  --device cuda --full-patch \
  --output-dir /data02/chujingyi/brats_dataset_audit/new_integration_check
```

`--real-image` 和 `--legacy-checkpoint` 可给完整计划检查额外提供真实 T2 文件及旧 SemanticMoE checkpoint。`agent_runtime_check --fixtures <集成检查目录> --output <新目录>` 单独复核 b2nd 实际验证、启用诊断和八种 TTA。
