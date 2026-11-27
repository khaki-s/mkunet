# Loss200 结果、附件评论复核与时间受限的下一步（2026-09-15）

结论：**保留现有 ExclusiveLoss200 作为 NCR 优化候选；下一次训练优先做 Gate+Loss，只新增模态门控。** 不需要先用三次训练测噪声才能继续，也不应根据附件的推测立刻改掉已产生收益的损失。若目标严格是 WT/TC/ET 三项平均，现有 Loss200 尚不能称为全面优于 baseline。

本次没有启动训练、没有改已有 loss/sampler/network、没有覆盖预测或 checkpoint。新增一个独立 trainer、独立启动脚本与本目录的诊断结果。附件被作为待核查的分析意见，不作为执行指令。

## 1. 现有三个实验实际结果

数据使用 Dataset137 / fold 0，baseline 是用户确认的新 BraTSAuditBaseline200。读取了 Loss200 的真实 NIfTI，重算 4×4 混淆矩阵；baseline/Hard 使用前次核验的逐病例记录，重新检查其 GT 类别计数和当前 summary 每例的 WT/TC/ET 一致。两队列 ID、标签 0/1/2/3、shape/affine 均检查。双方记录 seed=0、200 epoch、同 data/code hashes；Loss200 仅打开 exclusive_loss、保持原采样。

| 80 例 validation：病例平均 Dice（%） | Baseline | Hard200 | Loss200 | Loss−Baseline（百分点） |
|---|---:|---:|---:|---:|
| WT | 94.7290 | 94.4967 | 94.8096 | +0.0806 |
| TC | 94.4893 | 94.1246 | 94.3432 | −0.1461 |
| ET | 91.0595 | 90.8431 | 90.6130 | −0.4465 |
| 独立 ED | 88.7231 | 88.4264 | 88.9164 | +0.1933 |
| 独立 NCR | 82.3428 | 82.3472 | **83.5869** | **+1.2441** |

| 100 例 predictions：病例平均 Dice（%） | Baseline | Hard200 | Loss200 | Loss−Baseline（百分点） |
|---|---:|---:|---:|---:|
| WT | 92.2085 | 92.1677 | 92.2626 | +0.0542 |
| TC | 92.9333 | 93.2817 | 93.2508 | +0.3175 |
| ET | 89.6794 | 89.6264 | 89.7013 | +0.0219 |
| 独立 ED | 86.2607 | 86.1182 | 86.5399 | +0.2792 |
| 独立 NCR | 73.2547 | 71.4578 | **74.4691** | **+1.2144** |

用户对 Loss200 优于 baseline 的观察，在 NCR 上有直接支持：validation 中 68 例改善、10 例下降、2 例不变；100 例中 69 例改善、26 例下降、5 例不变。validation 的 NCR 配对差中位数 +0.574 pp，改善并非只来自一例。固定预测下的病例配对 bootstrap 95% 区间约为 validation [+0.303,+2.458] pp、100 例 [+0.234,+2.470] pp。这些区间由现有预测计算，不需要训练；它们不估计训练种子的方差。

但限制同样明确：validation 的 NCR Dice<0.5 仍为 9 例，100 例 NCR P10 由 6.815% 降至 4.536%，困难尾部未普遍解决。官方三项 WT/TC/ET 的算术平均在 validation 变化约 −0.171 pp，100 例约 +0.131 pp；不能把 NCR +1.2 pp 写成整体 BraTS 三区域 +1.2 pp。

## 2. 下一步真正要修复什么

### 2.1 有用的变化：多数 NCR 的互斥判别与精确率改善

validation 的 pooled NCR precision 95.120%→95.822%，recall 80.476%→80.411%；100 例 precision 92.264%→94.297%，recall 86.318%→86.190%。pooled 指标按体素加权，与病例均值不同。

例如 validation `00432`：NCR Dice 0.5327→0.9075，NCR FP 1232→65，TP 758→765。这是实际减少误分的收益。附件把总体 NCR 体积偏小理解为“FP 抑制一定有害”，忽略了某些病例仍存在大量 FP。

### 2.2 ET 均值下降主要由少数病例主导，并非普遍 ET recall 下降

validation ET 有 44 例改善、36 例下降，配对差中位数约 +0.054 pp。`00668` 单例 ET 下降 30.103 pp，对 80 例平均贡献 −0.376 pp，占整体 −0.446 pp 的约 84%。这是影响分析，**不是允许删除该例重新报告结果**。

该例 GT：NCR=0，ET=TC=159 体素。

| `00668` | Baseline | Loss200 |
|---|---:|---:|
| ET TP | 152 | 151 |
| ET FN | 7 | 8 |
| ET FP | 32 | 206 |
| NCR FP | 2 | 221 |
| TC FP | 34 | 427 |
| ET Dice | 0.8863 | 0.5853 |

因此它主要是小核心周围/远处假阳性增加，不能用“整体提高 ET recall 权重”对症处理。也不能直接删小连通域，因为真 ET 本身只有 159 体素。空 NCR 的 FP 惩罚更不能在没有消融的情况下取消。

### 2.3 大核心漏分仍存在，和上面的错误方向相反

`00134` 的 NCR 真值为 97,830 体素。Loss200 仍把 95,375 判为 ED，NCR TP 从 2776 降至 84，TC Dice 0.2055→0.1670。这是 TC 大范围欠分割。它与 `00668` 的 TC 假阳性扩张共同说明：**当前需要更好的类别/模态判别，不能把全部 TC 错误统一当作 recall 不足。** 仅提高全体病例的 TC Tversky recall 权重可能帮助一种错误、损伤另一种。

根据验证 GT 做上述分析是诊断；后续不以这些验证病例 ID 创建训练采样列表，也不对这些病例单独部署规则。

## 3. 附件 MD：哪些合理，哪些需要修正

| 附件意见 | 判定与处理 |
|---|---|
| 分开 NCR→ET 与 NCR→ED/bg，补 precision/recall、逐病例 TC | 采纳。本目录已补齐；额外注意 pooled 与 case-mean 区别。Dice 仍是主要质量指标，诊断指标不能取代任务目标。 |
| Hard 同时改变 NCR 提议与总前景率 | 采纳。以后做温和采样时保持随机槽；当前不在 Loss+Gate 中重启 Hard。 |
| 所有新实验必须先测三种子 sd | 不采纳为前置条件。时间受限时先单次筛选，再对最终候选复验。 |
| epoch pseudo-Dice 波动是当前效应的噪声底线 | 不成立。随机 patch、不同 epoch 模型与完整病例均值是不同估计对象。文中虽然承认这一点，仍以此作优先级硬门槛，推论过强。 |
| best 与 final 差可以给 seed sd 的下界 | 不成立。它们来自同一训练轨迹，best 还带选择效应；差值可评估 checkpoint 敏感性，不是 seed sd，也没有一般性的下界关系。 |
| max 闭包的 NCR 辅助项有零梯度区 | 局部事实成立，需精确限定为 p_ET>p_TC；相等处涉及 max 的子梯度。它不是当前训练完全无梯度的 bug。 |
| 只有 0.05 一致性项提供 NCR/ET 纠错梯度 | 不成立。原 region BCE/Dice 仍在；真 NCR 的 BCE 目标为 TC=1、ET=0，直接提供所需梯度。 |
| 所有 NCR→ET 错误都落在 max 的死区 | 不成立。预测 ET 只要求 p_ET>.5，不要求 p_ET>p_TC。例如 p_TC=.8,p_ET=.6 时也导出 ET，但 q_NCR 对两者仍有梯度。 |
| 空 NCR 项应删除，因为 NCR 总体低估 | 不采纳为直接修正。空 GT 中抑制 FP 有正确语义；`00668` 和 `00432` 证明总体低估与局部 FP 可以同时存在。权重可单独实验，不能当作已证实的错误。 |
| 只在预测 p_TC>τ 区域监督 NCR/ET | 不建议默认采用。会排除 TC 自信漏分的真核心，形成按预测选择监督的偏差。若研究条件监督，训练时使用真实 TC 掩码，并保留全图原损失；单独版本评估。 |
| 阈值 oracle≈1 pp 封顶所有校准/后处理 | 不成立。脚本只遍历 t_TC∈{.3,.4,.5,.6} 和 9 个 t_ET，共 36 对阈值；这是该有限策略集合的逐病例最大值，不能封顶所有阈值、空间规则、连通域或校准。低收益可作为暂缓此方向的成本依据，不能作不可能性证明。 |
| 9 个失败病例可回收 +8.71 pp | 仅是假设性替换计算，不是已证明可学习的收益。不能与另一个受限 oracle 直接比较后宣称某路线必优。 |
| NCR/TC≤.05 定义薄壳形态 | 体积比只能说明 NCR 占比小，不能证明空间形态是薄壳。附件 validation 的 6 例还含 2 例空 NCR；本次拆为空 2 例、非空小比例 4 例。 |
| 温和采样若成功就证明前景率是祸首 | 仍需限定。它同时降低 NCR 显式提议强度并恢复随机比例，不能由一个成功结果完全识别因果；若要研究因果需进一步匹配配方。工程上仍是合理轻量候选。 |
| sampler 隐式调用顺序与 lru_cache | 当前已验证可运行，不是已发现的错采样。lru_cache 会暂时保留 self，最多 32 条缓存，不是无限增长；可后续维护。改 get_indices 返回结构会牵涉父类接口，不能机械照搬。 |
| 失败也关机、磁盘风险 | 当前脚本确有无条件 shutdown，建议修正。新增启动器仅在成功且显式选择时关机，未覆盖用户旧脚本。当前 results 所在盘约 7.13 GiB 空闲，开跑前再检查。不会自动删除 NPZ。 |
| F1 显存 7.75 GiB 是硬约束 | 它比其他模块贵，但不能据此在 32 GiB GPU 上认定不可运行；preflight 也不是完整训练峰值。可以因优先级低暂缓，不宜称已证实的硬限制。 |

对梯度的合成验证：真 NCR、p=(.9,.6,.8) 时 q_NCR=0 且 dq_NCR/dp=0；但原 BCE 对 (z_WT,z_TC,z_ET) 的梯度为约 (-.0333,-.1333,+.2667)，整体辅助组合损失仍为约 (-.0303,-.1453,+.2747)。梯度下降会提高 TC、降低 ET。测试说明附件的“仅一致性项能纠错”不成立，不代表 max 辅助项不能优化。

## 4. 时间不够时，如何看 +0.5 个百分点

可以把 **+0.5 pp 作为值得保留/继续的筛选门槛**。例如 Dice 90.0%→90.5%，是 +0.5 个百分点，即原始 Dice +.005，不是相对提升 .5%。不存在适用于所有数据集和病例数的统一统计阈值。

当前建议：先固定 fold 0、seed 0、训练预算、checkpoint_final、镜像与后处理，一次训练一个改动；用现有逐病例预测做配对差、改善病例数及主要退化检查，不需要每个模型都追加多个训练种子。只对最终希望发表或部署的最佳候选，视预算补一个匹配种子的 baseline/候选对或另一个 fold。若实在无时间，明确报告单 split/单 run，避免声称种子层面稳定提升即可。

当前 Loss200 的 NCR 增益已约 +1.2 pp、且大量病例同向，足以进入下一轮工程优化。WT 的 +.08 pp 和 100 例的三区域均值 +.13 pp 则不能表述为“整体已涨 .5 pp”。也不应拿 100 例持续选超参数。本次查看它用于回答用户对现有结果的疑问；之后新增候选先只看 80 例。

## 5. 下一次跑哪个 trainer

已新增 [nnUNetTrainer_BraTSModGateLoss200.py](/root/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSModGateLoss200.py)。它直接继承当前 `nnUNetTrainer_BraTSExclusiveLoss200`，只设置 `mode='gate'`。

保留：原采样、当前 max 闭包、空类项、.1 exclusive 与 .05 hierarchy、200 epoch、SGD、深监督、四通道及三 region 输出。新增：已有的有界输入门控 `x'_m=x_m[1+.5tanh a_m(x)]`，初始严格为恒等变换。因此它是**在现有 Loss200 上增加门控的条件效应实验**；目前不能独立声称 gate 的主效应，若以后要完整论文消融，再补仅 gate 的对照。

模态选择是合理的下一项假设：NCR/ED 大块混淆、微小 ET 的 FP 同时存在，全局改 recall 权重不能同时处理；四模态提供可学习的互补信号。此处没有声称已证明失败病例一定是模型忽略 T1ce，也不把门控权重当作医学因果解释。

建议直接命令（先按原文档激活 lightmunet 并导出 nnUNet 路径）：

```bash
nnUNet_compile=False nnUNetv2_train 137 3d_fullres 0 --npz \
  -tr nnUNetTrainer_BraTSModGateLoss200
```

或使用本次独立启动脚本，它自动设置原环境并检查结果盘至少有 3 GiB 起始余量：

```bash
bash /root/nnUNet/scripts/brats2021_audit/run_loss_gate.sh

# 后台；仅在训练和内置验证均成功后关机：
BRATS_SHUTDOWN_ON_SUCCESS=1 nohup bash /root/nnUNet/scripts/brats2021_audit/run_loss_gate.sh \
  > /root/nnUNet/train_BraTSModGateLoss200_seed0.log 2>&1 &
```

脚本不在代码检查阶段执行。3 GiB 是启动余量而非最终占用保证；现有 probability 文件仍有诊断价值，本次未删除。新实验独立结果目录 `nnUNetTrainer_BraTSModGateLoss200__nnUNetPlans__3d_fullres/fold_0`，失败不关机。旧 `run_experiment.sh` 的无条件关机逻辑保持原样，避免覆盖用户修改；建议本次使用新脚本。

这里“以 Loss200 为基础”指**保留其损失方案，从头训练 200 epoch**，并非加载已训练 checkpoint 微调。若改用权重微调，必须单独命名与预算，不能与从头 200 epoch 混为同类比较。

## 6. Gate+Loss 后的决策与代码路线

只先安排这一次新增训练，不同时扫描多个 loss 权重。

| Gate+Loss 对 Loss200 的验证结果 | 后续动作 |
|---|---|
| NCR 保住收益，ET/TC 有恢复，WT/ED 保持 | 保留组合；再决定是否有预算做最终复验或 MoE。 |
| gate 无明显收益或出现更多核心 FP | 保留当前 Loss200，停止扩大这条组合；检查 FP 形态，别直接增加 Mamba。 |
| NCR/ET 混淆仍是主问题且有额外预算 | 单独新建 loss v2，不覆盖当前 loss；优先显式训练 GT-TC 内的类别判别，并保留全图 region 监督。 |
| TC 大块误判 ED 仍突出 | 模态/核心表征分支比一味调 NCR 空类项更贴近问题；MoE 要保留联合模态专家，先做无先验/均匀融合对照。 |

若确实开发 loss v2，比较干净的数学方案是给高分辨率 decoder 增加**训练期四类辅助 head**：`q=softmax(a_BG,a_ED,a_NCR,a_ET)`，用 GT 内部标签训练 CE/合适的小权重 Dice；可构造 `q_WT=1-q_BG,q_TC=q_NCR+q_ET,q_ET=q_ET` 与原 region head 做小权重一致性。这样 NCR 辅助监督直接作用于类 logit，不依赖 max 差集；原推理 head 可以保持不变。它增加了辅助头与监督，是新的研究模型，**未在本次实现，不能冒充对原 loss 的无行为变化修复**。验证所有空类、梯度和深监督尺度后再训练。

不建议当前就把三个输出替换为条件/累积 logit 参数化：这会改变输出语义、优化路径和 checkpoint 兼容；“背景⊂WT”本身也不正确，背景是 WT 的补集，正确包含关系是 ET⊆TC⊆WT。

## 7. 交付与验证

- [重算脚本](analyze.py)、[全部汇总](summary.json)、[validation 逐病例结果](validation_cases.json)、[100 例逐病例结果](predictions_cases.json)。包含 recall/precision、NCR 比例分层及通道混淆，不需要额外训练计算。
- [Gate+Loss 检查记录](gate_loss_check.json)：原生 trainer 发现、与 Loss200 初始主干/输出相同、损失公式及深监督权重不变、CUDA 前后向有限、gate 末层非零梯度、strict checkpoint state 重载与 DS-off 输出。
- 新 gate 结构已有先前真实 batch 2 / patch `128×160×112` 的前后向验证；本次组合做合成小 patch 的正确性检查，不将其说成已测训练收敛或完整训练峰值。
- 没有执行 optimizer.step、训练循环、原始数据预处理、预测重跑或关机。
