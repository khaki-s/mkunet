可以将现有 GT 生成规则用作教师，训练一个在测试阶段自动生成点和框的网络，同时冻结 nnInteractive。准确名称是“GT 仿真提示监督/教师动作”，不是人工实际标注。现有 val80 轨迹可用来诊断教师与纠错器，但不能直接并入训练集而仍称它是验证集。应在原 train320 上重用相同算法生成训练数据。

建议的部署输入是 MRI＋旧 mask＋可用性＋历史动作。仅输入旧 mask 的网络可以学习形状先验，但无法可靠区分“同形状 mask 对应不同真实图像”的两种错误，更难发现 mask 外完全遗漏的病灶；nnInteractive 本身也仍需 MRI。因此“不需要 GT”是可实现的目标，“只需 mask、不需要图像”不适合作为主要方案。

当前 GT 教师的实际过程如下，入口是 [select_prompt](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive/prompt_sampling.py:101)：

1. 把预测和 GT 统一成内部 BG=0、ED=1、NCR/NET=2、ET=3。对指定 ED/ET/NCR，或者 joint 下三种组织，分别寻找 FN 与 FP。
2. 在当前错误图中找最大的 3D 六连通分量。并列时按固定 RNG 选择。joint 是三组织共同竞争一个总预算，不是每种组织各给五次。
3. 对选中分量做使用物理 spacing 的内部距离变换，在最深位置取点。该点当前类别 `o` 来自旧 mask，目标类别 `n` 来自 GT。
4. 若 `n>o`，选 `head=n-1` 并 include；若 `n<o`，选 `head=n` 并 exclude。head0/1/2 对应 WT/TC/ET。例如 ED→BG 是 WT负点，NCR→ET 是 ET正点，ET→NCR 是 ET负点，NCR→ED 是 TC负点。负 ET 不等于背景。
5. 框是该 anchor 所在 `axis=2` 切片中、相同类别转换的二维连通域外接框，外扩2个体素，单边最大64，并限制在图像中。坐标是原数组坐标、半开区间，切片轴厚度1。负框还根据 GT 缩小到不含该二值头的 GT 阳性像素。
6. point_box 在同一轮、同一错误、同一 anchor、同一 head 和正负方向上同时给一个点和一个框，只触发一次上游预测。历史提示先重放，本轮新提示最后提交；获得新 mask 后重新选择下一轮，最多5轮。

GT 不仅决定点击位置，也决定应改成什么、操作方向与框范围。测试阶段这些都必须由提示网络预测，不能只去掉 GT 坐标却保留 GT 方向、纯负框判定或 GT 回滚。

实际例子来自 val80 的 00061：第一轮 joint point_box，当前 ED→GT背景，给 WT exclude，点 `[139,111,61]`，框 `[132,88,61]` 到 `[159,117,62]`。负框曾按 GT 缩小。这一记录可作训练格式示例，不能作为 train320 的训练样本。

本轮完整验证显示：初始 NCR 在0.7–0.8的7例，即使专门选择 NCR 纠错，五点平均也下降1.0451 pp，五框下降1.0851 pp，五轮点框下降5.3290 pp。说明“教师点位置与类别正确”并不保证它经过冻结 nnInteractive 后有利。第一版可做行为模仿，但正式方法应同时学习动作收益和不执行动作。

拟议架构叫 `PromptPolicy3D`，名称只用于本项目实现，不宣称已训练或是文献模型。整个系统分为冻结的初分割器 F、可训练的提示策略 P、冻结的 nnInteractive R、只读的事后评价器四部分：

```mermaid
flowchart LR
    X[可用 MRI 与模态位] --> F[冻结初分割器 F]
    F --> M[初始 mask 或真实概率]
    X --> P[可训练 PromptPolicy3D]
    M --> P
    H[当前预测与历史动作] --> P
    P --> A[位置 / head / 正负 / 点或框 / 收益 / STOP]
    A --> R[冻结 nnInteractive 与局部约束]
    X --> R
    R --> H
    H --> O[最终分割]
```

训练状态 `s_t=(x_a,a,M_t,H_t)`，可选再加入真实 soft logits 与专家分歧。MRI应按现有流程归一化；类别 mask 转为 WT/TC/ET 三个二值头。当前硬 mask 转出的 ±4.59512 不是原模型置信度，不能据此计算有意义的熵。若不导出真实概率，第一版就明确使用二值 mask，不把它叫校准概率。

建议先做一个小型3D UNet，在全图降采样网格上提候选，再在96³局部 ROI 内精修位置和框。全图阶段很重要：若只截取旧 mask 外接框，完全漏掉的远处病灶永远进不了候选集。两阶段可共享同一提示网络参数并使用尺度标识，第一版也可先全图粗定位加固定尺寸 ROI 精修，避免引入过多模块。

基础输入为18通道：四 MRI、四可用性位、三个当前嵌套 mask、三张历史正提示图、三张历史负提示图、一张编辑 ROI 图；可选专家分歧再加三通道。全图阶段 ROI 图可为全1；局部阶段按实际编辑边界生成。历史提示只来自此前有限动作，不能编码 GT 错误区域。

| 输出头 | 建议张量 | 监督/用途 |
|---|---|---|
| error | `[B,6,d,h,w]` | WT/TC/ET各自 FN、FP；学习错误方向 |
| point | `[B,6,d,h,w]` | 各 head/方向的点热图，教师位置可用毫米高斯或有效内部点集合 |
| box distances | `[B,24,d,h,w]` | 六类动作×同切片上下左右四距离；在候选 anchor 采样 |
| quality/value | `[B,6,d,h,w]` 或候选级 MLP | 提示正确性、预测净收益/有害风险 |
| STOP | `[B,1]` | 是否存在值得执行的动作；结合候选价值阈值 |

box 第一版保持 `axis=2`，预测的不是完整3D包围盒。四距离用 softplus 保证非负，再与 anchor 合成起止坐标，裁剪到原图、控制最大64，并转成半开边界。几何裁剪只保证格式合法，不能保证负框真为纯背景。GT纯度只允许用于训练损失和事后评价，测试不能用于缩框。

输出接口计划为：

```python
@dataclass
class PromptAction:
    head: str                 # WT / TC / ET
    positive: bool
    kind: str                 # point / box / point_box / stop
    voxel_native: tuple[int, int, int] | None
    box_start_native: tuple[int, int, int] | None
    box_stop_native: tuple[int, int, int] | None
    predicted_gain: float
    confidence: float

def propose_prompt(mri, modality_mask, current_mask, history, affine) -> PromptAction:
    # 推理接口没有 gt、错误图、GT bbox 或真实 Dice 参数。
    ...
```

坐标变换必须保存：原始数组 shape/affine、预处理重采样、全图降采样、ROI start/stop。网络坐标先映回原始数组，再生成有限提示；不要将 SimpleITK 的 xyz、NumPy 的轴序和解剖学轴名混用。旋转/翻转增强需同步变换点与框；将 axis2 交换到别轴的增强必须同步变换轴，第一版可禁止这类轴交换以保持接口一致。

拟新增代码的位置与职责如下；这是待实现目录计划，不是已存在的 CLI：

```text
nnunetv2/utilities/brats2021_audit_v2/interactive/autoprompt_v1/
    schema.py              # PromptState/PromptAction，有限字段与坐标约定
    dataset.py             # 只读训练状态和teacher标签，按患者划分
    geometry.py            # 原图/重采样/ROI坐标变换，点与二维框
    teacher.py             # 复用select_prompt，只能在训练导出阶段访问GT
    network.py             # PromptPolicy3D，共享编码器与多输出头
    losses.py              # error、point、box、direction、value、stop
    candidate_policy.py    # top-K、毫米NMS、固定预算与STOP
    frozen_executor.py     # 复用现有backend，单通道选择与有限修改
    rollout.py             # 当前模型状态分布、候选真实响应与价值标签
    inference.py           # 无GT推理入口

scripts/brats2021_audit_v2/
    export_prompt_teacher_train320.py
    train_prompt_policy.py
    collect_prompt_rollouts.py
    evaluate_prompt_policy.py
```

训练数据每条状态需要同时保存 `MRI引用、a、M_t、有限历史、teacher action、ROI/affine、病例与划分、初始模型和后端哈希`。若当前记录仅保存预算0/1/3/5的 mask，则缺少第2/4轮状态，不能拿第3轮 mask 去配第2轮的教师点。train320 新导出时应保存每轮进入动作前的状态，或者保存完整初始状态与动作并可验证重放。

生成训练集时建议在 train320 内交叉拟合初始分割，以得到更接近部署的错误；所有状态按患者分组，同一患者的15组合和多轮轨迹不得跨训练/内部验证。若先用现有 F 对 train320 的已见病例预测作为低成本开发，必须标记为 in-sample，后续验证其错误分布是否偏简单。不能把已有 val80 mask/GT 加入训练来填补错误样本。

训练分两步。首先用 GT 教师训练 error/point/box/action；error 用类别平衡 BCE+Dice，point 用热图 focal/BCE 或有效内部位置概率质量，box 用 SmoothL1+二维IoU，方向可由六通道动作类别联合监督。教师选择的单个中心不是唯一合法点，点损失不应惩罚所有其他正确内部点。

其次，在 train320 上用当前提示器提出少量候选，经冻结 nnInteractive 执行，得到真实分割变化，再用 GT 产生候选价值。包括正收益、负收益、无变化和 STOP；对候选做价值回归/排序。真实收益可采用 ED/NCR/ET 的病例宏平均 Dice 改变量，并额外惩罚非目标组织退步及调用成本，WT/TC作为补充质量约束；空类规则与权重须在 val80选择后固定。

简单训练目标可以写为：

\[
L=L_{err}+\lambda_pL_{point}+\lambda_bL_{box}
+\lambda_vL_{value}+\lambda_sL_{stop}.
\]

这些是计划中的新 loss，不是当前代码已有配置；各 lambda 要先用内部训练验证调试，再在 val80固定。第一版不需要使用强化学习或 DPO；监督学习和离线候选收益已经能构成可检验基线。

多轮训练需要混合 teacher 与当前提示器的动作，逐步增加后者比例，或用数据聚合收集当前策略产生的状态。否则只看永远正确的教师轨迹，一旦部署时错点，后续 mask 就超出训练分布。重复错误、历史撤回、无效提示和低收益停止均需覆盖。

冻结和梯度边界明确如下：

```python
F.eval().requires_grad_(False)
R.network.eval().requires_grad_(False)
optimizer = AdamW(P.parameters(), ...)  # 只包含提示网络和价值头

# 离线teacher行为监督：只通过P反传。
out = P(state_without_gt)
loss = supervised_losses(out, stored_teacher_targets)
loss.backward()
optimizer.step()

# 候选响应采集：R可继续使用inference_mode。
with torch.inference_mode():
    candidate_mask = execute_frozen_R(state_without_gt, predicted_action)
# GT只交给训练用scorer产生value标签，不传入propose_prompt/execute_frozen_R。
```

当前离散点框接口有 `inference_mode`、阈值、裁剪和硬约束，不能把 Dice loss 直接反传经过整个黑盒到提示坐标。不要把“只冻结 R”误解成“无需额外工作即可端到端通过 R 训练 P”。上述教师监督＋离线响应价值训练不需要穿透 R 的梯度。

自动点要有独立的来源和置信度记录，不能一律写为永久 confirmed truth。保留人工确认点的硬约束，自动点应支持撤回/衰减/被新证据修订。冻结权重不新增通道；区分提示来源可先放在外部会话状态和策略层完成。

验收时至少包含：几何坐标往返、teacher与原算法一致、缺失模态不可读、历史提示顺序、P更新而R/F权重与梯度不变、测试推理无法获取GT、负框非法边界拒绝、点框实际计费、STOP与撤回、多轮有限状态重放。质量实验先做规则提示、教师模仿、加入价值与STOP、去掉专家分歧、去掉MRI的mask-only消融、同容量直接残差纠错对照。所有自动实验均从相同初始 mask 出发，GT只作事后评分。

预算口径保持：五点=5个新标注，五框=5个新标注，五轮点框=10个新标注、5次上游预测。不能把后者当成与五点等信息量。动作/候选试跑数与时间都需计入自动方案成本。

本次只交付设计、数据分析和文件计划，没有创建上述训练模块、没有导出 train320 教师集，也没有启动训练。相关六篇2025–2026主会论文见 [参考文献与方法映射](03_六篇2025_2026主会参考.md)。
