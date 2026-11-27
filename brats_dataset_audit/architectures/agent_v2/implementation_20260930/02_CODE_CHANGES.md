# V2 已实施的代码改动与目录整理

## 代码位置与运行中的实验

**新的可训练代码在 `/data02/chujingyi/nnUNet-agent-v2`**，Git 分支 `codex/brats-agent-v2-20260930`，基于原仓库当前提交 `e94971d` 建立独立 worktree。正在运行的 SemanticMissing 继续使用 `/data02/chujingyi/nnUNet`。本次没有移动、替换原仓库的运行源码，没有停止任何训练，也没有启动正式训练。

这样既能实际整理模型文件，又避免已运行进程与今后 `--c` 恢复使用不同版本。历史模型继续用原代码；V2 的训练和 test 用新代码，脚本自动设置 PYTHONPATH，避免误导入已安装的原仓库。

## 按架构组织

新工作目录下 `nnunetv2/utilities/brats2021_audit/`：

```text
baseline/        blocks.py, network.py, trainer.py
semantic_moe/    blocks.py, network.py, trainer.py, diagnostics.py
agent_v1/        blocks.py, network.py, trainer.py, losses.py, diagnostics.py
agent_v2/        blocks.py, network.py, trainer.py, losses.py, diagnostics.py
                 checks.py, runtime_checks.py
evaluation/      comparison.py
vendor/          保留原第三方代码与 provenance
missing_modality.py, missing_predictor.py, agent_resize.py, ... # 公共工具
```

baseline 目录还包含公共 ExclusiveLoss 与已有基础变体；ModDrop、SemanticMissing 与 Agent V1 共享缺失训练框架，因此放在 agent_v1 中，通过 trainer 开关区分，避免复制三套逐渐不一致的采样代码。

旧的 `agent_blocks.py`、`semantic_network.py` 等 12 个文件在**新工作目录**中成为兼容导入入口，实际实现移入对应文件夹；完整映射见 [layout_migration.json](layout_migration.json)。模块整理不改参数键。旧检查的导入仍可用。源码指纹改为递归包含子目录，避免只记录兼容入口而漏掉真实模型文件。

## 已完成的模型改进

| 改动 | 旧行为 | 当前实现 | 对应消融 |
|---|---|---|---|
| 恒等残差初始化 | 可学习 ρ 初始为 0，最后层 std=.01 | 固定 tanh(ρ)=0.1，最后层 weight/bias=0；初始输出仍完全不变 | InitV2 / CommV2 |
| 逐 agent 的 refined 监督 | 主要通过最终/融合分支间接监督通信 | 增加 BCE+(1−Dice)，先按可用 agent 平均，再按病例平均 | AuxV2 / CommV2 |
| 辅助权重 warmup | 无 refined 单独项 | 零基 epoch 100 时为 0，119 达到 .1，此后保持 | 所有带 Aux 的 V2 |
| 可拒绝消息（可选） | k=2 时唯一 peer softmax=1，Q/K 不可学习接纳程度 | 加 zero-value null peer；可学习在同伴与不接收之间分配 | NullV2，单独于 P1 |
| null 下的分歧 | 不存在该行为 | `Σ attention·peer_probability − accepted_mass·self_probability`，完全拒绝时分歧为 0 | NullV2 |
| 真残差诊断 | 只分别记录 local/refined RMS | 直接计算 RMS(refined−local)、相对残差、概率变化、分组 gradient RMS | 全部 V2 |
| 通信净效应诊断 | 删除单个 sender 的硬 Dice 为主 | 加完全禁用 peer 的固定输入对照，保留局部修正、joint 与 router | 全部 V2 |
| 恢复合同 | 原 V1 配置与阶段检查 | 额外记录版本、初始化、null 开关、辅助系数及源文件指纹 | 全部 V2 |

固定残差缩放不是永远零：第一步先更新最后层，之后上游参数得到梯度。检查已经验证真实优化器执行后 value/head 更新；null 版本在双模态下的 Q/K 也能更新。P1 不含 null 的双模态 Q/K 仍为零梯度，这是保留原图作为消融的数学事实。

单模态时仍可有局部修正，但 peer 项严格为零；Local-only 保留相同参数、初始化和辅助损失，只关闭跨 agent 消息。参数数目匹配不代表每个参数都有有效梯度，也不宣称两者耗时完全相等。

## 保持的训练条件

300 epochs、250 iterations/epoch、patch、batch、SGD/PolyLR、seed 与数据流、cardinality sampling、0/50/100 阶段、原 ExclusiveLoss 和原 .25/.25 辅助项均保留。V2 没有额外 full/masked 双视图、没有读取旧 SemanticMoE 权重，也没有增加优化器步数。

主损失在通信启用后为：

```text
L = L_original + λ_ref(epoch) · mean_b mean_(m∈S_b) [BCE(z'_b,m,y_b)+1−Dice(z'_b,m,y_b)]
λ_ref(epoch) = 0.1 × clamp((epoch−100)/19, 0, 1)
```

InitV2 将 λ_ref 固定为 0；AuxV2 保留旧的可学习零初始化 ρ 与随机最后层；CommV2 同时使用两项修改。因此可以分离初始化、辅助监督及两者组合的效果。

## 本次实施范围与后续范围

已落实原 V2 plan 的 **P0 严格比较、P1 最小修复与诊断、P2a null peer 的独立可选消融**。没有同时加入区域质量 token、可变 β、多轮 ConvGRU、RL、额外微调或 LoMix；这些继续保留在 [历史 V2 计划](../../../agent_collaboration_review_20260929/03_AGENT_V2_CODE_PLAN.md) 中，等最小通信收益成立后再做。此次也没有改通信学习率，以满足你希望先保持训练方式一致的要求。

## 技术验证

检查结果见 [checks_cuda.json](checks_cuda.json) 和 [checks_runtime.json](checks_runtime.json)。检查使用合成张量/影像和临时 checkpoint，不是患者数据训练，也不提供模型精度结论。

- 全部 15 masks：缺失权重为零、存在权重归一化、缺失专家不执行、篡改缺失通道不影响输出、全缺失拒绝。
- V1/V2 的共享初始权重一致；P1 初始四模态输出逐位相同。
- 真实多步优化：修正头/value 更新；null peer 下双模态 Q/K 更新；单模态 peer 修正为零。
- 六个 trainer 均能发现、构建和完成有限优化步骤；优化器无漏参数/重复参数。
- 49→50、99→100、119→120 阶段边界恢复的下一步参数逐位一致；改变 loss 合同被拒绝。
- 原始 patch 128×160×112、batch 2、四模态、AMP 的两步检查：峰值 allocated **6.55 GiB**、reserved **11.74 GiB**。这是合成检查峰值，非完整训练作业显存保证。
- 配对统计自比较差值为零；重复行、漏行与 TTA 不一致被拒绝。

实际入口检查另外覆盖 continue_training=True、checkpoint 推理加载、通信阶段恢复、仅有一个 T1ce NIfTI、TTA、几何导出和 mask 清理。原仓库与实验文件的未修改状态会记录在最终核查文件中。
