# 针对区域失败的下一步代码改造方案

**状态：方案，尚未实现新的训练类。** 本轮已落地的是评估修复与逐病例诊断。先完成当前两个五专家模型的test100，保留现有模型作为对照；新方案另起类、另存结果，用户自行训练。

## 1. 优先解决什么

当前不足有三层：

1. **空间选择不足**：整个patch只有一组WT/TC/ET专家比例，局部错误可能被广播式权重放大。
2. **主干接收信息的位置靠后**：专家只影响最高分辨率最终logits；joint decoder没有直接接受专家证据。
3. **剩余类别歧义**：NCR↔ED、NCR↔ET和小ET假阳性同时存在，不能简单把所有损失改成召回优先。

依据是本次val80的真实错误及当前计算图；不能保证下面任一改动一定改善Dice。

## 2. 第一阶段：空间变化的输出门控

目标是先用较小改动验证“选专家的空间粒度”是否为瓶颈。

### 2.1 保持的部分

保持五个专家、joint UNet、既有Local/Comm修正、300轮、seed及数据增强、模态采样、优化器、已有损失及系数。主baseline使用已训练的两个GeneralistLegacy类。不要同时加LoMix、LLM或新的通用专家。

### 2.2 新增部分

在约1/8尺度上计算空间门控。输入为joint局部特征/粗预测、可用专家局部特征/粗预测及4位物理mask。首轮只测试预测/特征驱动的门控，不添加“用GT选择推理专家”的路径。

设原router的softmax前分数为 $s_{c,m}(x,a)$，新局部门控输出 $\delta s_{c,m}(v)$：

$$
\alpha_{c,m}(v)=\operatorname{maskedSoftmax}_{m}
\big[s_{c,m}(x,a)+\delta s_{c,m}(v)\big].
$$

当前全局beta同样改成残差形式：

$$
\beta_c(v)=\sigma\big[b_c+\delta b_c(v)\big],\quad
z_{F,c}(v)=(1-\beta_c(v))z_{J,c}(v)+\beta_c(v)\sum_m\alpha_{c,m}(v)\widetilde z_{m,c}(v).
$$

新门控最后一层零初始化，使初始输出对应旧融合；原router分数直接复用，避免对0权重取log。缺失专家在softmax前屏蔽；Generalist保留。低分辨率门控上采样后保持非负及按专家归一化，尽量逐专家累加，避免堆叠完整体积的所有专家特征。

此设计由 MoME 的query级选择、QME的可靠性估计启发；上述具体3D残差门控公式是本项目适配方案，**不是声称从作者仓库原样复制的模块**。最先只用原分割损失学习它，以隔离空间门控的作用。

### 2.3 两个匹配实验

计划类名（目前不可用于CLI）：

* `nnUNetTrainer_BraTSAgentGeneralistSpatialLocal300`
* `nnUNetTrainer_BraTSAgentGeneralistSpatialComm300`

两个类除了是否使用跨专家消息，其余实现、参数容量和损失一致。与现有Local5/Comm5形成“全局/空间融合×Local/Comm”对照。

额外低成本消融：只让beta空间变化、只让alpha空间变化；先确定两者哪一个有效，再考虑合并，不必一次跑齐所有排列。

## 3. 第二阶段：把专家证据注入joint decoder

若希望老师要求的“专家真正指导主干特征”，必须新增这条信息路径。

参考 LPMoE 的残差特征交互及 MoME 的query路由，让joint decoder特征作为query，可用专家特征作为key/value：

$$
q_c(v)=W^Q_c h_J(v),\quad k_{m,c}(v)=W^K_c h_m(v),\quad
u_{m,c}(v)=W^V_c h_m(v),
$$

$$
a_{m,c}(v)=\operatorname{maskedSoftmax}_m
\left(\frac{q_c(v)^T k_{m,c}(v)}{\sqrt d}\right),\quad
M_c(v)=\sum_m a_{m,c}(v)u_{m,c}(v),
$$

$$
h'_J(v)=h_J(v)+\lambda W_O\,[M_{WT}(v);M_{TC}(v);M_{ET}(v)].
$$

* 在同一空间位置的专家轴上做attention，复杂度约 $O(VMd)$；不对全3D体积做 $O(V^2)$ attention。
* 首次只注入一个约1/8尺度decoder stage；需要更精细区域证据时再单独比较1/4尺度。
* 输出投影 $W_O$ 零初始化、残差尺度 $\lambda$ 固定非零，使初始网络恒等且可训练；不要同时把投影和可训练残差乘子都初始化为0。
* MRI空间已配准，但不同网络特征通道仍要独立投影和归一化，不能直接把不同专家通道当成同一语义。
* 只取当前可用模态；全能专家也只能使用这些输入。全模态训练样本可以有更多证据，缺失样本不得暗中读取完整输入。

这一步的接收者是**joint decoder**，与当前“专家→专家→修正专家logits”有明确区别。上述同位置3D attention是适配方案；LPMoE原实现是2D deformable interaction，不应称为原论文复现。

首先保持原输出融合不变，单独评估该注入模块；然后才与第一阶段空间门控组合，避免把多项改动的效果混在一起。

## 4. 区域错误与优化方向逐一对应

| 错误类型 | 首选检查/改造 | 不应直接采用的做法 |
|---|---|---|
| 缺T1ce后ET/NCR大片混淆 | mask条件化的局部质量判断，必要时保留joint路径；报告缺失证据下的不确定性 | 固定规定“T1专家永远负责ET”或保证缺失输入达到全输入精度 |
| 小ET+大片FP | 分支校准、局部质量门控、目标级FP/召回分开统计 | 用test100挑一个体积阈值，把小预测直接删掉 |
| NCR→ED大范围混淆 | joint特征接收多模态证据；审查原始标注；统计互斥类别混淆 | 只加边界loss，或根据00134病例ID定制规则 |
| ED在非病灶区域扩张 | 用joint局部query判断专家是否应被采纳，检查置信过高的错误专家 | 只增加ED召回权重 |
| Generalist权重不高 | 切断其输出/消息边的固定输入干预、检查logit尺度 | 强制所有专家平均贡献或把高路由权重当成正确性 |

当前ExclusiveLoss已包含互斥类与层级约束。第一阶段保持损失不变；如果需要额外质量监督，再从QME定义中独立设计分割质量目标，只在训练GT上监督，推理依靠预测质量。损失公式、detach位置、尺度、空区域处理均需另行验证，当前不先填一个未经验证的权重。

## 5. 建议文件组织

```text
nnunetv2/utilities/brats2021_audit_v2/agent_v2/regional_fusion/
    blocks.py       # SpatialExpertGate3D；随后独立加入JointExpertFeatureFusion3D
    network.py      # 新网络forward；保留既有网络类
    trainer.py      # 相同训练预算与既有loss
    diagnostics.py  # 空间门控、区域误差及分支干预
    REFERENCES.md   # 公式、论文、作者源码commit、3D适配差异
```

原四/五专家类、已训练checkpoint及当前结果目录均保留。新类必须明确标识4位物理mask与5位expert mask；训练返回值只放可汇总指标，名称等元数据继续单独记录，避免重现首轮tuple异常。

需要调整执行顺序：joint encoder先输出skip，专家提取状态，joint decoder在选定stage接收消息，再继续解码。不能先完整运行joint decoder，又运行一遍来实现注入，否则步时和比较预算都会变化；需要新decoder包装器显式暴露/注入选定stage。

## 6. 训练前验收

1. 旧参数加载到新模型且新增残差为0时，所有15种mask的输出与旧模型一致，明确容差和AMP设置。
2. 缺失通道数值任意改变，输出不变；隐藏专家不执行；缺失路由严格为0；Generalist不被误屏蔽。
3. forward/backward之外，执行真实epoch-end汇总、验证、15mask探针、保存恢复及下一步参数一致性检查。
4. 实际CLI入口完成一例完整滑窗/TTA/导出/指标/路由CSV；使用真实plans检查GPU峰值和步时，再启动300轮。
5. 验证新特征路径：局部改变专家状态能改变joint注入后的特征；屏蔽专家后无影响；不能只测最终loss下降。
6. 输出门控导出需新增空间统计，而非把空间张量硬塞进旧 `[B,3,M]` 汇总。保留旧摘要可读，同时保存明确命名的新空间摘要。

空间贡献图分成“输入/预测条件下的门控图”和“使用GT评估的事后误差图”。GT可以用于验证诊断，但不得进入推理路由。单纯平均alpha、alpha×beta仍不是因果贡献。

## 7. 实验与决策

先补齐当前Local5/Comm5的test100，报告4/5专家×Local/Comm的完整对照。新的空间门控先用相同val80协议选择，保持病例不变；最终固定方案再跑test100及多seed。

最低报告：full、missing14、all15、k=1/2/3/4、是否缺T1ce，以及WT/TC/ET与ED/NCR；附小体积病例、空GT假阳性、NCR→ED/ET体积混淆。选择方案不能只看总体平均提高而忽略00626这类局部退步。

现阶段不需要先把CommV2“修炼到显著优于Local”才继续。可以在Local5/Comm5两条线上配对测试空间融合；如果两条都获益而彼此仍接近，应把改进归因于融合，而不强行归因于通信。
