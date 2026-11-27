# BraTS2021：基于 SemanticMoE300 的四模态 Agent 与 15 种缺失组合代码计划

日期：**2026-09-23**。本文保留下一阶段方案的推导与可选方向。**第 10 节前三部分现已实现，技术验收与可运行命令见 [实施说明](MODALITY_AGENT_IMPLEMENTATION_20260923.md)**；尚未启动新的 300 轮正式训练。文献见 [2025–2026 参考文献](MISSING_MODALITY_AGENT_REFERENCES_20260923.md)。格式与数据背景参考 [BRATS2021_3D_NNUNET_CODE_PLAN.md](BRATS2021_3D_NNUNET_CODE_PLAN.md)，历史计划与当前进度的对应关系见第 2.6 节。

## 1. 结论与实施范围

推荐顺序是 **① 将现有 SemanticMoE 扩展为可靠的缺失模态模型；② 增加有消息交换和预测修正的四个模态 agent；③ 独立加入 LoMix 式多尺度辅助监督；④ 按验证结果决定是否加 MoFe/蒸馏/可靠性校准**。

保留当前有效结构：四通道 nnU-Net 联合主干、四个轻量单模态 UNet、WT/TC/ET 语义输出、独立专家监督、显式 joint/专家融合，以及现有 ExclusiveHierarchyLoss。**不会重新退回早期无独立监督的小残差特征 MoE，也不会为了热力图好看强制四个权重不同。**

用户已确认下一阶段以 **300 轮**为统一基础，并将补跑 ExclusiveLoss300；这作为实验安排，不作为阻止当前方案推进的条件。主比较使用相同 fold、seed、patch、优化器和每轮迭代数。第一轮允许 seed=0 做工程筛选；多 seed 是最终结论增强项，不是启动新实验的前置条件。

目标应写成“在相同可用模态集合下，争取优于对应 nnU-Net 对照，同时保护完整四模态性能”。**只有 T1 的输入优于完整四模态 baseline、每个病例所有区域都随模态增加而改善，都不能由网络设计预先保证。** 没有 T1ce 时缺少直接增强信息，统计学习不能恢复每个病例未知的真实增强模式。

## 2. 当前数据、结果和代码：以实际产物为准

### 2.1 已读取的项目资料及其时间关系

| 来源 | 本次使用方式 |
|---|---|
| [原始数据与代码计划](BRATS2021_3D_NNUNET_CODE_PLAN.md)、[500 例影像汇总](dataset_summary.json)、[500 例标签汇总](label_summary_500.json) | 确认数据形状、通道、原始标签及类体积；没有重新读取所有 NIfTI，不能称为本次全量影像复扫。 |
| [9 月 14 日分析](NEXT_STEPS_20260914.md)及[9 月 15 日复核](loss200_followup_20260915/RECOMMENDATIONS.md) | 采用后者对前者的修正：当前 ExclusiveLoss 已有真实 NCR 收益，不把辅助 max 分支局部零梯度说成整个损失无法纠错。 |
| [GateLoss 汇总](gateloss_followup_20260916/summary.json) | 80 例中 GateLoss 相对 Loss 的 WT/TC/ET 变化约 −0.199/−0.556/+0.098 pp，NCR 约 −0.015 pp；不优先重复输入缩放 gate。此为早期 200 轮历史，不与当前 300 轮直接混作消融。 |
| [9 月 17 日备份方案](semantic_moe_300_code_backup/MOE_SEMANTIC_FUSION_PLAN_20260917.md)、[主目录更新版](MOE_SEMANTIC_FUSION_PLAN_20260917.md) | 备份写“待实现”，主目录已更新为“实现”；当前源代码和 9 月 18–19 日训练日志进一步证明 SemanticMoE300 已完成训练。 |
| [种子与初始化说明](SEED_INITIALIZATION_GUIDE_20260918.md) | 延续 seed、主干初始化、逻辑 batch 随机流和阶段恢复设计，不重新发明另一套配置。 |

旧文档中的 `/root/...` 是历史环境路径；本文的实施目标一律使用当前 `/data02/chujingyi/...`。旧文档里的建议、未完成状态和训练命令只作为历史资料，不当成本次执行指令。

### 2.2 数据及标签的固定契约

审计汇总记录 500 例，原始影像形状 `240×240×155`，间距 `1×1×1 mm`；500 例标签读通，原始 NCR/NET 标签为空的病例 13 例。当前 Dataset137 的 `numTraining=400`，fold 0 为 **320 train / 80 val**，另有 **100 例内部留出**。本次通过 summary 中病例 ID 检查：三组 100 例集合相同，且与当前 train/val ID 均无交集。

| 内容 | 本项目约定 |
|---|---|
| 输入顺序 | **T1、T1ce、T2、FLAIR**，索引 0/1/2/3；用户所写 FLAR 统一记为 FLAIR |
| 标准 nnU-Net 后缀 | `_0000.nii.gz`、`_0001.nii.gz`、`_0002.nii.gz`、`_0003.nii.gz`，仍分别对应上述模态 |
| 当前预处理存储 | `nnUNetPlans_3d_fullres/` 中已确认存在病例 `.b2nd`、`_seg.b2nd` 与 `.pkl`；继续复用 `infer_dataset_class` 和 nnU-Net loader，不写死只能读取 `.npz` |
| 原始标签 | 0=其他，1=NCR/NET，2=ED，4=ET |
| 内部标签 | **0=背景，1=ED，2=NCR/NET，3=ET** |
| 网络输出 | 3 个独立 sigmoid 区域通道：WT={1,2,3}、TC={2,3}、ET={3}；不是三类 softmax |
| 导出 | `regions_class_order=[1,2,3]`，按 nnU-Net 当前覆盖规则输出内部 0/1/2/3 |
| patch / batch | `128×160×112` / 2；strides、kernel_sizes 从当前 plans 读取，最后一级 stride 为 `[2,2,1]` |
| 验证类别 | 官方 WT/TC/ET，加独立 ED/NCR/ET；ED 与 NCR 从最终互斥标签计算，不用区域 Dice 相减 |

影像是三维，网络张量为 `[B,4,D,H,W]`；不要把 NIfTI 数组轴和 nnU-Net transpose 后的网络轴默认视为相同。保存时复用原始 properties、重采样和导出流程。

### 2.3 本次核对的 100 例结果

以下是对应 `predictions/summary.json` 的病例平均 Dice，区域键分别为 `(1, 2, 3)`、`(2, 3)`、`(3,)`：

| 模型 | WT | TC | ET | 三项平均 |
|---|---:|---:|---:|---:|
| nnUNetTrainer_BraTSAuditBaseline300 | 0.917426 | 0.928057 | 0.896508 | 0.913997 |
| nnUNetTrainer_BraTSExclusiveLoss200，历史结果 | 0.922626 | 0.932508 | 0.897013 | 0.917382 |
| nnUNetTrainer_BraTSSemanticMoELoss300 | **0.923951** | **0.932943** | **0.898499** | **0.918464** |

SemanticMoE300 对 Baseline300 的 WT/TC/ET 增益为 **+0.652/+0.489/+0.199 个百分点**。ET 四舍五入到四位为 **0.8985**。这些是已有完整模态结果，不是未来缺失模态结果，也没有在本次检验多 seed 显著性。ExclusiveLoss300 重跑后替换对应对照，不追溯改写历史 200 轮记录。

源文件均在 `/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/` 下，上述 trainer 后接 `__nnUNetPlans__3d_fullres/fold_0/predictions/summary.json`。100 例已有被查看和分析的历史，后续选结构和超参数使用 80 val，不能把该 100 例称为从未接触的外部测试。

### 2.4 日志确实显示了分工，但有解释边界

读取 `nnUNetTrainer_BraTSSemanticMoELoss300__nnUNetPlans__3d_fullres/fold_0/training_log_2026_9_18_12_14_34.txt`。Epoch 299 的 `SEMANTIC_ROUTING` 汇总 500 个训练 patch 样本：

| 路由区域 | T1 | T1ce | T2 | FLAIR | beta，专家融合占比 |
|---|---:|---:|---:|---:|---:|
| WT | 0.0891 | 0.0167 | 0.3037 | **0.5906** | 0.4712 |
| TC | 0.0146 | **0.8049** | 0.0042 | 0.1763 | 0.3605 |
| ET | 0.0052 | **0.8262** | 0.0027 | 0.1659 | 0.3469 |

因此“FLAIR/T2 偏 WT，T1ce 偏 TC/ET”已有路由证据。这里应是 **T1ce 对 ET**，不能把它写成 T1。原始影像审计也支持 FLAIR 的 ED 对比、T1ce 的 ET 对比，但这仍不是每个病例必须满足的固定规律。

当前 `SEMANTIC_CONTRIBUTION` 仅使用两个固定验证 patch（00688、00544）。移除 T1ce 专家融合连接时 ET 下降约 1.289 pp，移除 FLAIR 连接时 ED 下降约 1.367 pp，支持继续研究；同时移除 T2 连接后 WT 在该 probe 反而略升，说明必须保留负贡献。**该诊断不移除 joint/router 的输入，也不是 100 例滑窗结论，不能充当缺失模态实验。**

### 2.5 当前实际结构及缺口

源代码位置：[semantic_blocks.py](../nnUNet/nnunetv2/utilities/brats2021_audit/semantic_blocks.py)、[semantic_network.py](../nnUNet/nnunetv2/utilities/brats2021_audit/semantic_network.py)、[semantic_trainer.py](../nnUNet/nnunetv2/utilities/brats2021_audit/semantic_trainer.py)、[semantic_diagnostics.py](../nnUNet/nnunetv2/utilities/brats2021_audit/semantic_diagnostics.py)。

- 四个单模态 UNet 宽度为 `(8,16,32,64,80,80)`，输出 WT/TC/ET；现有专家关闭深监督，未使用低分辨率 head 被冻结。
- router 是 patch 级 `B×3×4`，五层卷积后按 plans 推导 Linear 输入；当前没有缺失 mask，四个专家每次都计算。
- 当前 `z_final=(1-beta)z_joint+beta·sum_m(w_m z_m)`；beta 为每区域一个参数，与缺失集合无关。
- 当前前 50 轮独立预热、后 250 轮联合融合；联合阶段四专家平均辅助 loss 0.25、融合辅助 loss 0.25；主输出及原主干低分辨率深监督保留 ExclusiveLoss。
- 尚缺：训练模态 dropout、显式可用 mask、真实少文件输入、缺失专家跳过、15 模式验证、agent 消息/修正以及完整病例贡献图。

### 2.6 与用户补充参考文件的衔接：从完整模态优化转向缺失模态

参考文件的“结论—数据证据—错误分析—优化方向—代码路线—实验约束”组织方式继续沿用；其中的 200 轮、小型输入 gate 和旧目录是当时的方案，不能覆盖用户本次确认的 300 轮与当前已训练完成的 SemanticMoE。

| 参考文件中的状态或方向 | 目前已确认的进展 | 下一阶段采用的安排 |
|---|---|---|
| 200 轮 baseline，优先分析 NCR 错误 | 已有 Baseline300 和 SemanticMoE300；ExclusiveLoss200 的 NCR 收益有独立审计，用户将补跑 300 轮 | 保留损失定义；统一比较预算为 300 轮，并继续报告 ED/NCR 指标 |
| 四模态完整，缺失只作为文献启发 | 当前完整输入有收益和清晰语义路由；新目标明确要求缺失模态 | 将全部 15 个非空组合变成主要实验，而非仅做四次 leave-one-out |
| 先试输入缩放 gate、浅层残差分支 | 历史 gate 结果没有形成稳定的整体收益；当前已有独立监督的四个 UNet 专家 | 从当前专家结构增加显式 mask、可用分支监督与稀疏执行，不重走浅层 gate 路线 |
| T1ce 对 ET、FLAIR 对 ED 的病例内对比 | 影像审计支持这些描述；最终日志呈现 T1ce 偏 TC/ET、FLAIR 偏 WT | 把这些作为需要验证的分工假设；用 ED/NCR 实际预测与输入移除检验，不硬设 router 权重 |
| 高频/边界模块作为独立方向 | 当前请求重点是模态缺失和 agent 协作 | 第一版先做通信与 LoMix 深监督组合；频率模块保留为后续独立实验 |

这里引用的是已有影像审计结果，本次没有重复扫描全部 2500 个 NIfTI。下一步最小可验收产物是 **M0 的 15 模式结果表及单文件推理入口**；有了它，再判断通信与 LoMix 是否值得保留。附件中的历史训练命令不构成本次启动训练的指令。

## 3. 先定义全部 15 种实验，固定编码

令 `a=[a_T1,a_T1ce,a_T2,a_FLAIR]`，**1=存在，0=缺失**。定义 `mask_code=a0+2a1+4a2+8a3`。向量按模态顺序显示，不按通常二进制字符串的高位到低位显示；同时存向量与整数，禁止仅靠字符串猜顺序。全零输入不是第 16 种有效实验，入口拒绝。

| 展示编号 | 存在模态 | a，T1/T1ce/T2/FLAIR | mask_code |
|---|---|---|---:|
| 1 | T1 | [1,0,0,0] | 1 |
| 2 | T1ce | [0,1,0,0] | 2 |
| 3 | T2 | [0,0,1,0] | 4 |
| 4 | FLAIR | [0,0,0,1] | 8 |
| 5 | T1+T1ce | [1,1,0,0] | 3 |
| 6 | T1+T2 | [1,0,1,0] | 5 |
| 7 | T1+FLAIR | [1,0,0,1] | 9 |
| 8 | T1ce+T2 | [0,1,1,0] | 6 |
| 9 | T1ce+FLAIR | [0,1,0,1] | 10 |
| 10 | T2+FLAIR | [0,0,1,1] | 12 |
| 11 | T1+T1ce+T2 | [1,1,1,0] | 7 |
| 12 | T1+T1ce+FLAIR | [1,1,0,1] | 11 |
| 13 | T1+T2+FLAIR | [1,0,1,1] | 13 |
| 14 | T1ce+T2+FLAIR | [0,1,1,1] | 14 |
| 15 | 全部 | [1,1,1,1] | 15 |

目标是 **一个模型、一套参数，评估 15 种输入**。不是为了支持缺失就训练 15 个 agent 模型；按组合独立训练的 nnU-Net 可作为额外强对照。

## 4. 方向一：先把缺失输入闭环做对（M0）

### 4.1 数据处理：置零在增强后，状态由显式 mask 传递

训练仍读取当前完整四通道预处理数据，按原流程归一化、裁 patch、空间/强度增强。**在增强全部完成后**采样 `a`，执行 `x_S=x_full*a[...,None,None,None]`；网络入口再次确保缺失通道为零。缺失 mask 不做空间插值，GT 和深监督标签不随模态缺失改变。

采样使用独立的随机流，以 `(audit_seed, logical_step, sample_index, stream_id)` 派生；加诊断或通信模块不能改变病例采样/增强序列。断点保存或可确定性重建逻辑步偏移。自然缺失数据以后接入时，使用 `a=physical_available & sampled_keep`，只能进一步删除已有模态，并重采样以保证至少一个存在。

推荐初始采样：均匀选择模态数 `k∈{1,2,3,4}`，再在大小为 k 的组合中均匀选择。因此每个单模态/三模态组合概率 1/16，每个双模态组合 1/24，完整四模态概率 1/4。它与“15 模式均匀”不同，明确写入 manifest；后者可作单独采样消融。训练重视完整输入，评估仍报告 15 模式等权宏平均。

**不要只用 `(patch==0).all()` 推断缺失。** 有效模态的背景 patch 也可能全零。显式 mask 是权威来源；旧接口兼容时至多在病例输入端结合文件清单判断，不能在每个滑窗重新猜测。NaN/Inf 影像先报错，不能靠乘零掩盖坏数据。

### 4.2 mask 必须覆盖所有路径

新增接口（拟实现）：

```python
forward(x, return_aux=False, *, modality_mask=None)
# x: [B,4,D,H,W]; modality_mask: bool [B,4]
# 训练/缺失推理必须传入；旧的完整模态接口可以显式设置全 1
```

joint backbone、router、专家、消息模块、beta 条件分支都只能看到 `x_S` 和 `a`。如果另有全模态 teacher，只能处于训练监督路径，不能把 teacher feature、logit 或完整模态特征拼回 student。

把当前 router 的特征提取和 raw logits 输出分开；在 softmax **之前**屏蔽缺失项：

```python
if not modality_mask.any(dim=1).all():
    raise ValueError("At least one modality must be present")
scores = router_logits(x_S).float()        # [B,3,4]
scores = scores.masked_fill(~modality_mask[:, None, :], -torch.inf)
weights = scores.softmax(dim=-1)
```

计算必须保证：缺失项严格 0、存在项和为 1；单模态时对应权重为 1。固定均匀对照和预热阶段也要用 `a/sum(a)`，不能继续写死 0.25。防止全屏蔽 softmax 产生 NaN。

### 4.3 真正跳过缺失专家及其 loss

每个专家取 `idx=where(a[:,m])`，只对对应样本子批次前向，再用可微 scatter/index-copy 放回 batch。若 idx 为空，不执行该专家。根据当前 joint logit/输入创建正确 shape/device/dtype 的零输出；不硬编码 `.cuda()`、128³ 或 batch=1。

辅助 loss 按每例存在的专家归一化：`mean_b(mean_{m∈S_b}(L_region(z_bm,y_b)))`。缺失专家的零输出不参加辅助 loss、可靠性监督或统计，也不能因占位张量误得梯度。缺失分支记录 `active_samples=0`，这与梯度异常分开解释。当前 trainer 是单 GPU，首版沿用；DDP 的未使用参数另行支持和检查。

保留 joint 分支意味着总计算不是简单的“只剩一个 agent 就变为原来的四分之一”。分别测 joint、各 agent、通信和整体推理时间；不要只凭跳过分支宣称某个加速比例。

### 4.4 beta 随可用集合适配，但完整输入初始化保持旧行为

M0 先保留现有每区域 beta，给出最小缺失对照。之后独立测试：

\[
\beta_c(a,x_S)=\sigma(b_c+\Delta b_c(a,\operatorname{pool}(x_S))),
\]

新增分支末层初始化为 0；迁移 checkpoint 时复制旧 `beta_logit`。这使初始完整输入保持旧融合行为，让训练自行判断缺失时该依赖 joint 还是模态分支。不要预设单模态必然 beta=1。

### 4.5 真正只提供一个 NIfTI 时的入口

原生 Dataset137 推理通常按 4 个通道文件组织，不能简单删掉 `_0001` 后期待标准命令自动理解。新增 `MissingModalityPredictor`，接受病例 JSON 清单，只要求实际存在的文件，例如：

```json
{"case_id":"example_case", "modalities":{"T1ce":"/path/case_t1ce.nii.gz"}}
```

预测入口按名称放到固定槽位，其他通道在内存中填零，携带 `a=[0,1,0,0]`。参考几何来自可用影像；检查所有可用模态 shape/affine 一致；裁剪范围和归一化 mask 仅由可用影像产生，缺失通道跳过统计并保持零。恢复输出时沿用 nnU-Net properties 和导出器。

每个病例的 mask 通过专用 predictor/包装器传给每个 tile 和镜像 TTA；TTA 只翻空间轴，不翻模态位。并发病例不能共享一个会被覆盖的全局 mask；首版逐病例推理或按同 mask 分组。还要覆盖 `perform_actual_validation`，因为只改 `train_step` 不会自动改变 nnU-Net 的实际验证路径。

评估分成两种协议，标注清楚：**受控模拟缺失**可以对既有完整预处理 tensor 置零，便于与文献比较；**实际少文件协议**在读取/裁剪之前限制可用模态，不允许用被隐藏影像的脑区范围或统计。最终实际使用能力以后者为准；不能只测前者就声称整个数据链路支持真实缺失。

**M0 验收**：15 模式均可前向/滑窗/导出；单模态不会 NaN；缺失专家不运行；把隐藏通道替换为随机值且保持 mask=0，预测不变；少文件输入与等价显式零填充输入在同预处理协议下输出一致。

## 5. 方向二：让四个分支具备可验证的协作（A1）

### 5.1 什么才是本方案的 agent

每个 agent 仍由原轻量 UNet 初始化，增加明确的接口与一次状态更新：

| agent 要素 | 分割模型中的实现 |
|---|---|
| 局部观测 | 仅本模态影像 `x_m`，不读取缺失模态 |
| 初始判断 | 独立的 WT/TC/ET logits `z_m^0`，保留直接监督 |
| 局部状态 | 本模态低分辨率特征 `h_m` 和本模态预测摘要 |
| 消息 | 向存在的其他 agent 发送低维空间特征/区域摘要；记录来源 |
| 动作 | 根据本地证据和收到的消息，对本 agent 预测作有界残差修正 |
| 评价 | 训练时由标签评价分割；推理时只用预测/特征，绝不读取 GT |

这是 **可微分的协作分割 agent**，不引入 LLM、文本对话或强化学习作为首版依赖。必须用相同参数量的“只有局部修正、没有跨模态消息”对照来验证协作。

### 5.2 一轮低分辨率消息交换

```mermaid
flowchart LR
  X[可用影像 + 显式 mask] --> J[nnU-Net joint 主干]
  X --> E[四个模态 agent 的独立预测]
  E --> C[仅存在 agent 间交换低分辨率消息]
  C --> R[一次有界预测修正]
  R --> F[按 WT / TC / ET 屏蔽融合]
  J --> B[mask 条件 beta 混合]
  F --> B
  B --> Y[最终三通道区域预测]
```

首版只在 plans 中选一个约 1/8 尺度，消息通道初始取 16，避免四路高分辨率全连接 attention。通过继承/包装保留原 UNet 权重键，额外返回选定 decoder feature，不修改已固定的 vendor 原文件，也不重复跑一遍 UNet 只为取 feature。

对于存在的 m，令消息连接集合 `N_m=S\{m}`。当其非空时：

\[
\pi_{mn,c}=\operatorname{softmax}_{n\in N_m}q_c(h_m,h_n,a),\qquad
M_{m,c}(v)=\sum_{n\in N_m}\pi_{mn,c}V_c(h_n(v)).
\]

单模态时直接令消息为零，不在空集合上 softmax。m、n 两侧都执行 mask；缺失 agent 不发送、不接收、不创建虚构影像。

修正写成 `z_m^1=z_m^0+rho_m*U_m(h_m,M_m,disagreement)`。`rho_m=tanh(r_m)`，初始为 0；U 的末层使用普通小随机初始化，**不能同时把 rho 和 U 输出初始化为零而锁死梯度**。固定一轮交互，随后由分区 gate 融合 `z_m^1`。第 2 轮仅作后续消融，不先引入自适应停止、复杂记忆或策略学习。

独立辅助 loss 作用于 `z_m^0`，保证本模态本身可分割；协作后的 `z_m^1` 通过最终/融合 loss 学习。诊断同时记录 pre-communication 和 post-communication 性能。经通信的 T1-agent 输出可能包含 T1ce 信息，所以其最终融合权重不能再直接解释为“纯 T1 信息贡献”。

### 5.3 可靠性校准是后续开关，不硬编码模态医学偏好

首版不要求 T1ce/ET 或 FLAIR/ED 权重达到指定数值，不使用强制低熵或专家正交损失。若 router 仍忽略有用分支，可从训练 GT 的**独立分支**逐区域局部误差构造 detached 软目标 `t∝exp(-error/tau)`，只在存在模态间归一化，用小权重 KL 训练可靠性头；背景和前景分别归一化。GT 仅作为训练监督，不能成为 router 输入。

这属于参考 PNDC 的自定义校准，不是 PNDC 原式复现。预测熵低也可能自信地错，不能将熵直接叫成真实质量。校准对照须保持同样通信结构，以免无法分辨收益来自哪里。

**A1 验收**：通信前每个 agent 仅访问本模态；通信后仅能看到集合 S 内信息；单模态时退化为局部预测/修正；保留 checkpoint 迁移的完整模态初始等价；通信相对 M0 及同参数无通信控制带来可测收益，否则保留简单 M0。

## 6. 方向三：发挥多尺度组合优势，适配 LoMix（A2）

**尺度组合与模态组合是两个维度。** 15 模态组合通过重新屏蔽输入来评估；LoMix 是同一次前向中不同 decoder 尺度的预测组合。不能拿完整输入的 15 份 logit 加权替代 15 次真实缺失输入推理。

第一版仅在 joint decoder 上做训练期辅助混合，保持当前最终融合 head 和专家结构。当前 nnU-Net 深监督本来就按 `2^-s` 衰减、归一化且末项为 0，并非各尺度等权；比较时以这套真实实现为 DS baseline。

选择最高分辨率及两个较高分辨率尺度（由 shape 自动识别），仅生成 `(0,1)`、`(0,2)`、`(0,1,2)` 三组。将较低尺度 trilinear 上采样到选定监督网格；标签用 nearest。首版使用均值/可学习加权和，不用有符号 logits 的乘积，不枚举所有尺度×模态×算子。

\[
\tilde z_{A,c}=\sum_{s\in A}\alpha_{A,c,s}\operatorname{up}(z_{joint,c}^{(s)}),
\quad \alpha_{A,c,:}=\operatorname{softmax}(\theta_{A,c,:}).
\]

原主损失 `L_main_DS` 权重固定。新增混合监督使用**非负** `L_pos=BCEWithLogits+(1-softDice)`：

\[
L_{mix}=\sum_{j=1}^{J}\omega_j L_{pos}(\tilde z_j,y),\quad
\omega_j=(1-\epsilon)\operatorname{softmax}(u)_j+\epsilon/J.
\]

起点 `J=3, epsilon=0.1, lambda_mix=0.1`，属于待验证配置。归一化防止所有辅助权重一起缩到零，权重下限减轻只选容易组合的退化；仍须记录每个尺度梯度和权重。`alpha` 是输出混合权重，`omega` 是损失权重，都不是模态 agent 贡献。

可学习参数注册在网络的训练期辅助模块中，随网络进入 optimizer/checkpoint；不要在 `_build_loss` 新增参数却漏进 nnU-Net optimizer。若用 concat，Conv3d 必须在 `__init__` 注册。推理只用原最终输出，跳过 LoMix 辅助模块；此时才可以说 LoMix 部分不新增推理分支。

先不启用当前被冻结的专家低分辨率 heads：它们没有在现有模型中学好，直接拿来混合不合理。若后续加 agent DS，单独训练并监督这些 heads，单独报告内存、参数和消融。

**A2 验收**：输出/标签尺度严格匹配；DS 开关不改变最终 head 语义；辅助参数在 optimizer 内且重载可恢复；原主 loss 不被学习权重关掉；收益来自真实 Dice 改善而不是总 loss 权重缩小。

## 7. 损失、300 轮阶段与可选训练机制

### 7.1 基础目标沿用当前有效损失

当前 `ExclusiveHierarchyLoss` 保留区域 Dice+BCE、0.1 互斥项、0.05 层级违例项；不在本方向同时替换它、增加 NCR 采样或改成四类主 head。

对单个模态集合 S：

\[
L_0(S)=L_{Exclusive,DS}(z_{final,S},y)
+0.25L_{region}(z_{agents,S},y)
+0.25\operatorname{mean}_{m\in S}L_{region}(z_m^0,y).
\]

辅助区域 loss 重用现有定义；相应平均按每例实际存在分支处理。总目标按开关逐项增加 `lambda_mix L_mix + lambda_rank L_rank + lambda_KD L_KD + lambda_rel L_rel`，**默认额外项为 0**。A2 只开启 mix；其余一次验证一个，不把全部文献 loss 堆在同一个首轮实验。

### 7.2 主实验为总计 300 轮，不默认从旧 checkpoint 再加 300 轮

“在当前模型基础上”首先指保留其结构、损失和初始化对照。默认同 seed 从头训练，总 300×250=75,000 optimizer steps，batch=2。保留原 SGD/Poly、采样、数据增强与归一化。阶段起点如下，全部是拟定配置：

| Epoch，0-based | M0 / A1 / A2 的安排 |
|---|---|
| 0–49 | 保留当前完整模态独立预热：joint 主监督 + 四专家平均 loss（系数 1）；router 不学习，主输出仍 joint；通信和 LoMix 关闭。 |
| 50–99 | 按第 4 节采样 S，启用 mask 路由与当前 0.25/0.25 辅助项；通信暂不启用，先适应缺失。 |
| 100–299 | M0 继续同配方；A1 启用一轮通信，新增残差从零起步；A2 在 A1 上加入 mix，系数在 100–119 轮从 0 线性升至 0.1。 |

no-communication、uniform 等对照保持相同样本、dropout 随机流和阶段。单主干 ModDrop baseline 前 50 轮完整输入、后 250 轮使用相同缺失分布。固定完整模态 baseline/ExclusiveLoss300 则全程完整输入。

300 轮须在 scheduler 创建前设置；恢复保存 epoch、启用阶段、mask 随机流、优化器、AMP scaler 和当前 beta。不要只改 `num_epochs` 字符串续用错误的 Poly 日程。

**checkpoint 迁移用于调试或单独的微调实验**：复制当前 encoder/decoder、四专家、router 和 beta，新增 mask 条件/通信残差初始化为零，先检查完整输入输出等价。旧 trainer 的 `load_checkpoint` 校验类名，不可用 `--c` 冒充新架构续训；写显式迁移器、白名单 missing/unexpected keys、重建 optimizer。若正式采用旧模型再微调，必须标为“300 轮预训练 + N 轮适配”，并给匹配对照同样预算，不混入从头 300 轮表格。

### 7.3 可选 MoFe：约束组合收益，不制造权重差异

同一增强后 patch 构造 `S_small⊂S_large`；图像位置和强度增强完全共享，只改变模态 mask。两路都用各自真实输入通过 joint/router/通信重新计算，分别监督。每 4 个 optimizer step 加一次配对前向作为初始成本限制，记录额外 forward 数；无 rank 对照也做同样配对监督，以隔离排序项。

拟用稳定变体：`L_rank=mean_c relu(ell_c(S_large)-stopgrad(ell_c(S_small)))`，其中 ell 为每例每区域非负 BCE+1−Dice。初始 margin=0、lambda_rank=0.1；不要将现有含其他辅助项的整个 loss 拿来排序。少模态侧 stop-gradient 避免通过故意抬高少模态损失满足排序，**它不同于 SimMLM 原始双侧梯度公式**；原式作为可选消融。

MoFe 鼓励平均规律，不保证每个病例单调，更不保证学出特定 gate。存在模态噪声或冲突时仍可能有负增益，必须报告。

### 7.4 可选完整模态 teacher

冻结当前 SemanticMoE300 为完整模态 teacher，training-only、eval/no_grad；student 只见 x_S。对齐增强与空间网格后，在训练数据上做区域 **Bernoulli KL** 或软 BCE 蒸馏，而非对 WT/TC/ET 做三类 softmax KL。GT 分割仍是主监督，背景/前景分开归一化；用训练 GT 评价 teacher 误差以降低错误位置蒸馏，而不是无条件相信高置信度。

起点 `lambda_KD=0.1`，单独实验。teacher checkpoint 的训练集必须仅来自 train fold；额外 teacher 预训练和前向成本计入预算，比较对象加同样 teacher 才能隔离 agent 作用。没有缺失模态真实信息时，蒸馏只是统计先验，不能宣称恢复了该病例实际 T1ce。

## 8. 贡献热力图：路由可视化和实际效果要同时有

### 8.1 与附件相同形式的 15×4 图

保存每病例、每模式、每区域、每滑窗/TTA 的 weights 和 beta。先按既定规则汇总为病例级，再对病例等权平均，避免滑窗多或肿瘤大的病例主导结果。第一版 gate 为 patch 级，图注必须写 patch 级路由均值，不能称 voxel 级注意力。

生成 WT/TC/ET 三个 15×4 面板；列默认 T1/T1ce/T2/FLAIR，行用第 3 节顺序。若为了和附件对齐改列为 FLAIR/T1/T1ce/T2，必须同步重排数值、圆点与标签。缺失项严格显示 0，可用项行和为 1；单模态的 1 是 mask 约束，不是发现该模态最重要。

同时提供 beta 图及直接融合系数 `(1-beta)`、`beta*w_m`。这些只是 logit 融合系数，不是因果贡献，不能因权重高就忽略 logits 尺度和 joint 分支。

### 8.2 ED/NCR 必须用独立指标验证

目前只有 WT/TC/ET router，**没有 ED/NCR router**。不能把 `w_WT-w_TC` 叫 ED 权重，也不能把 `w_TC-w_ET` 叫 NCR 权重。第一版用真实 ED/NCR Dice、FP/FN、NCR→ED 与 NCR→ET 混淆验证 FLAIR 或 T1ce 的贡献。

若以后确实需要直接 ED/NCR 门控，单独增加受监督互斥 head 和相应融合，再报告结构变化；不能给当前三行随意改名称。

### 8.3 三种不同的贡献实验

| 实验 | 操作 | 能回答的问题 |
|---|---|---|
| 路由分布 | 记录 mask 后 w、beta、logit RMS 与通信权重 | 模型如何分配融合/消息权重；不是单独效能结论 |
| 分支连接干预 | 固定可用输入，删除某 agent 的融合连接并重归一化；另做删除其发送消息后重算通信 | 该输出边或消息边在当前模型中的作用。必须说明 joint 仍看到相应模态，其他 agent 是否已接收过其信息 |
| 真实输入移除 | 对 `S\{m}` 重新预处理（实际少文件协议）、重新跑 joint/router/agent/通信/TTA | 同模型在缺少该模态时的性能变化，是缺失实验的主要证据 |

对 `|S|>1` 定义 `Delta_m,c(S)=Dice_c(S)-Dice_c(S\{m})`，允许负值；单模态移除后为空集合，默认报告 N/A。15 种预测已经覆盖所有非空子集，不用逐条干预再做重复全病例推理。

还可用 15 个非空集合的每例得分计算四模态精确 Shapley，但必须显式规定 `v(empty)`（例如固定全背景预测）及空 GT 规则；全背景是评价参考，不是让网络执行全零输入。Shapley 衡量该模型和该基准下的预测贡献，不是 MRI 的医学因果效应。

组合互补性可用 `I_mn(S)=v(S+m+n)-v(S+m)-v(S+n)+v(S)`；涉及空集合时沿用同一个基准。单纯两个模态优于其中一个只说明边际收益，不足以证明超加性协同。

### 8.4 必须输出的文件

```text
evaluation_15m/<experiment>/<checkpoint_sha>/<split>/
  manifest.json                 # 数据/代码/checkpoint SHA、mask 顺序、推理设置
  per_case_metrics.csv          # case × 15 × WT/TC/ET/ED/NCR，含体积和错误
  summary_by_mask.csv           # 每模式病例均值、中位数、有效 n
  summary_by_cardinality.csv    # k=1/2/3/4 分组
  routing_per_case.csv          # pre/post communication、w、beta、logit 尺度
  routing_heatmap.png           # 类似附件，真实结果产生
  routing_heatmap.pdf           # 可导出的矢量图
  beta_heatmap.pdf
  input_removal_delta.csv       # WT/TC/ET/ED/NCR 的真实移除差值
  contribution_delta_heatmap.pdf
  paired_comparison.json        # 对照差、病例 bootstrap、改善/退化数
  predictions/mask_01/...       # 与现有 predictions 隔离；其余模式同理
```

热力图使用 matplotlib/seaborn 等标准绘图工具，根据 CSV 生成，不使用生成式图片伪造数值。显示负贡献用以 0 为中心的色图，不截断成全为正。

## 9. 实验矩阵与评价判据

### 9.1 必需对照和逐步增量

| ID | 模型/训练 | 目的 |
|---|---|---|
| B0 | nnU-Net Baseline300，全模态训练；测试置零/少文件 | 与用户现有 baseline 对照；缺失结果是分布外鲁棒性下限，不能单独作为强对照 |
| B1 | ExclusiveLoss300，全模态训练 | 用户安排补跑；确认保留当前损失收益 |
| B2 | 原 SemanticMoE300，全模态训练 | 保护当前完整模态性能；缺失时必须注明是否只加推理 mask、没有缺失训练 |
| B3 | 原 nnU-Net + 相同 ModDrop，300 轮 | **必需强对照**：排除收益只来自模态 dropout |
| B4 | ExclusiveLoss + 相同 ModDrop，300 轮 | 分离 loss 与专家/agent 的作用 |
| M0 | SemanticMoE + mask + 跳过分支 + ModDrop | 最小缺失模态升级；先使用原 beta，再单独消融 mask 条件 beta |
| M0-U | M0，但可用分支均匀融合 | 判断学习路由作用，专家/损失/预算相同 |
| A1-local | M0 + 同参数局部修正，无跨模态消息 | 排除仅增加参数与非线性导致收益 |
| A1 | M0 + 一轮消息交换/预测修正 | 判断协作本身的效果 |
| A2 | A1 + LoMix-style3D 辅助监督 | 判断多尺度组合收益 |
| 可选 | A1/A2 分别单独加 rank、KD、可靠性校准 | 按失败类型选择，不默认全部相加 |

资源受限时先跑 B3/B4/M0/A1/A2，再补关键 uniform/local 消融；无需等多种子齐全才能开发。但没有相应对照时不能声称已分离该机制的收益。为单模态结论加强证据，可补四个仅用对应模态从头训练的 nnU-Net300；完整的 15 个 subset-specific nnU-Net 是更贵的扩展，不是实现统一模型的前提。

### 9.2 指标、checkpoint 和数据使用

主指标是每模式每病例 WT/TC/ET Dice，另报 15 模式等权平均、14 缺失模式平均、四模态单独结果、k=1/2/3/4 分组、最差模式和最差单模态。不能只报一个整体平均掩盖 T1-only 或缺 T1ce 的退化。另报 ED/NCR Dice、NCR/ET 体积小病例、空 NCR FP mm³、NCR→ED/ET、HD95（按 mm）和病例失败数。

空标签规则与当前 nnU-Net evaluator 保持一致并输出有效 n；附加非空 GT 均值及空 GT 假阳性体积。HD95 的空预测/空 GT 单列处理，不能默默删掉失败例。没有参考 mask 的真实使用病例不计算 Dice。

第一轮统一 **checkpoint_final**，镜像/TTA、tile step、重采样、阈值和后处理固定；不为每个模态组合挑不同 epoch。最终可在验证集按预先定义的 15 模式宏平均选择一个统一 checkpoint，或者始终用 final，二者必须全对照一致。当前 100 例 summary 的 checkpoint 来源仍需从预测参数/checkpoint SHA 固定，不能只凭目录名猜 best/final。

训练阶段每 epoch 的在线 patch 指标只能监测收敛；每 25 轮在固定少量 val 病例上轮转全部 mask 作诊断，最终在完整 80 val ×15 滑窗评估。小子集 checkpoint 排名只能叫代理排名，不能冒充全验证最优。

配对比较按**病例重采样**，同一病例 15 模式一起重采样；100×15 不是 1500 个独立病例。报告 95% bootstrap 区间、改善/退化病例数及百分点差。若做 15×3 的显著性声明，考虑多重比较；不从挑出的几个显著模式推出“全部模式显著更好”。

### 9.3 具体成功标准与退路

工程筛选可预先采用“15 模式平均比匹配 ModDrop 对照高至少 0.5 pp”作为保留候选的门槛，并检查完整四模态三项平均相对 SemanticMoE300 不降低超过 0.2 pp；这些是**拟定筛选容差，不是预报成绩或统计显著性阈值**。同时逐项公开三区域和所有模式；若用户要声称“15 模式全部提升”，就必须逐模式满足相同输入条件下的对照，而不是只满足宏平均。

| 结果 | 下一步 |
|---|---|
| M0 已提升，A1 不提升 | 保留 M0，检查消息是否冗余；不为 agent 命名保留无益模块 |
| 通信只提高完整输入，单模态下降 | 看独立分支监督、单模态暴露与 beta；关闭通信应恢复，必要时加强局部监督 |
| 缺失提升、完整输入下降 | 优先检查 full 采样占比和 mask 条件融合；再单独试完整模型蒸馏 |
| 权重看似符合先验，输入移除却无收益 | 只报告路由偏好，检查 logit 尺度、joint 绕过与消息冗余，不能声称贡献得到证实 |
| LoMix loss 下降但 Dice 不升 | 检查辅助权重/梯度；删除 LoMix，不继续扩大组合数 |
| 不均衡缺失率下弱模态掉队 | 才引入 HGA 类梯度分析/对齐，另设非均匀缺失分布实验 |

## 10. 可执行代码职责与实施顺序

以下是本方案的代码职责；前三部分及对应推理、评估和检查现已实现，具体入口见[实施说明](MODALITY_AGENT_IMPLEMENTATION_20260923.md)。原 `semantic_*.py` 和 checkpoint 保留为参照，vendor 源码未改动。

```text
/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit/
  missing_modality.py           # 15 masks、编码、可复现采样、mask 验证
  agent_blocks.py               # agent 状态/消息/修正、mask router、beta
  agent_network.py              # joint + agents，保持原输出协议和权重映射
  agent_losses.py               # 存在分支归一化、mix、可选 rank/KD
  agent_trainer.py              # 300 轮阶段、train/online val/实际 val
  agent_diagnostics.py          # 分支/消息/路由/beta，不误称真实缺失
  missing_predictor.py          # 少文件 manifest、显式 mask、滑窗/TTA
  agent_evaluate.py             # 全病例 15 模式、独立类和配对比较
  agent_check.py                # 缺失契约、梯度、恢复、真实推理检查
  convert_semantic_checkpoint.py # 显式权重迁移，非 --c 续训
/data02/chujingyi/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/
  nnUNetTrainer_BraTSModalityAgent300.py
/data02/chujingyi/nnUNet/scripts/brats2021_audit/
  evaluate_15_modalities.py
  predict_missing_modalities.py
  plot_agent_contributions.py
```

已注册基础对照和主实验：`nnUNetTrainer_BraTSModDrop300`、`nnUNetTrainer_BraTSModDropLoss300`、`nnUNetTrainer_BraTSSemanticMissing300`、`nnUNetTrainer_BraTSAgentCommLoss300`、`nnUNetTrainer_BraTSAgentLoMixLoss300`。Uniform、local、beta 等开关通过独立子类或严格记录的实验配置区分，结果目录不得混用。

1. **P0：冻结参照。** 保存当前代码/数据 split/标签/通道顺序和用于比较的 checkpoint SHA；从旧 checkpoint 读入后核对一次完整输入输出，确认迁移前后变化来自新功能。
2. **P1：M0。** 先完成 mask、分支跳过、loss 归一化、300 阶段和真实缺失 predictor；完成 15 模式契约检查后训练。
3. **P2：A1。** 在相同 M0 上加消息/修正，保留独立分支监督，完成 local/no-message 消融。
4. **P3：A2。** 只增加 joint 的训练期多尺度组合，验证参数进入优化器、DS 尺度、保存恢复和显存。
5. **P4：评估。** 80 val×15 固定评估，选定方案和配置后再跑 100 例×15；根据 CSV 输出贡献图及负贡献分析。

## 11. 编码完成后的必要检查

| 检查 | 明确通过条件 |
|---|---|
| 标签/通道 | raw→internal 映射无原地覆盖；a 与 T1/T1ce/T2/FLAIR 始终一致；区域覆盖导出与原模型一致 |
| 15 masks | 恰好 4+6+4+1，无重复、无空集；编码 round-trip 成立 |
| 隐藏输入不泄漏 | 同 mask 下任意改变隐藏通道，student 输出不变；teacher 输出改变不影响 eval |
| 有效全零 patch | availability=1 的背景 patch 保持“存在”；不能被自动跳过 |
| 稀疏执行 | forward hook 确认缺失分支不运行；mixed-mask batch 的子批次 scatter 与逐例运行一致 |
| loss/梯度 | 缺失分支不计 loss；存在分支有梯度；单模态空消息无 NaN；rho 开启后修正分支能学习 |
| 原模型等价 | 全部存在、通信和条件残差关闭、相同权重时，与旧 SemanticMoE 输出数值一致；AMP 使用预先规定的容差 |
| 深监督 | 每个输出和 target shape 匹配；DS-off 返回最终 tensor；区域 sigmoid 不被换成 softmax |
| optimizer/checkpoint | 全部可训练参数进入 optimizer；严格重载恢复 weights、阶段、mask RNG、AMP；阶段边界前后检查 |
| 真实计划 | 用 batch 2 / patch 128×160×112 做 CUDA+AMP 前后向，检查峰值显存，不以小 patch/meta shape 代替 |
| 少文件输入 | 一个真实模态文件即可完成预处理、滑窗、TTA、原几何导出；参考几何不依赖隐藏模态 |
| 诊断/绘图 | 缺失权重精确 0、可用项和为 1；病例等权；ED/NCR 不伪装成路由行；图值可由 CSV 重算 |

本节是原实现验收清单，已执行的技术检查及其范围见[实施说明第 9 节](MODALITY_AGENT_IMPLEMENTATION_20260923.md#9-已执行的检查与证据)。正式 300 轮性能实验仍待运行。新入口不调用旧脚本的自动关机行为。

## 12. 实现后的调用接口示意

以下主接口现已实现；环境准备、实际参数和独立实验类以[实施说明](MODALITY_AGENT_IMPLEMENTATION_20260923.md)为准。正式训练命令未在本次执行：

```bash
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
export BRATS_AUDIT_SEED=0
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export nnUNet_compile=False

# 类注册并通过 agent_check 后：
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSSemanticMissing300

# 固定一个 checkpoint 评估 15 模式：
python scripts/brats2021_audit/evaluate_15_modalities.py \
  --dataset 137 --fold 0 --split val \
  --trainer nnUNetTrainer_BraTSSemanticMissing300 \
  --checkpoint checkpoint_final.pth --masks all15 \
  --output /data02/chujingyi/brats_dataset_audit/evaluation_15m/M0/val

# 真实缺失文件输入：
python scripts/brats2021_audit/predict_missing_modalities.py \
  --manifest /path/available_modalities.json \
  --model-folder /path/to/trained/fold_0 \
  --checkpoint checkpoint_final.pth --output /path/to/new_predictions
```

最先需要完成的是 **M0 的 mask/数据/推理闭环与 15 模式结果表**；它决定当前有效 SemanticMoE 是否能顺利迁移。之后用 A1 验证协作增益，再用 A2 验证多尺度组合，不将尚未实验的收益写成结果。
