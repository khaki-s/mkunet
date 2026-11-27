# 四模型消融结果、结构差异与可汇报结论（2026-11-04）

## 1. 先把结论校正为实际结果

这四个模型都完成了300轮，test100×15均完整。SharedJoint并未训练失败，也不是所有指标都更差：它的全模态ET点估计是四者最高；小Generalist的全模态WT/TC最高；FullSizeGeneralist的15组合平均WT/ET及三区域平均最高。

### 全模态100例：Dice ×100

| 模型简称 | WT | TC | ET | 三个区域平均 |
|---|---:|---:|---:|---:|
| ModDrop baseline | 91.6943 | 93.0550 | 89.1580 | 91.3025 |
| 独立小Generalist | **92.3273** | **93.3242** | 89.1102 | **91.5872** |
| 独立FullSizeGeneralist | 92.3111 | 93.0239 | 89.0717 | 91.4689 |
| SharedJoint | 92.0311 | 93.0080 | **89.1998** | 91.4130 |

### 100例×15组合：每病例、每组合、每区域等权

| 模型简称 | WT | TC | ET | 三个区域平均 |
|---|---:|---:|---:|---:|
| ModDrop baseline | 88.3810 | 85.1973 | 76.9788 | 83.5190 |
| 独立小Generalist | 89.0252 | **85.8530** | 77.5567 | 84.1450 |
| 独立FullSizeGeneralist | **89.1461** | 85.8371 | **77.7158** | **84.2330** |
| SharedJoint | 88.7746 | 85.5238 | 77.3203 | 83.8729 |

不要把“全模态最强”和“缺失模态平均最强”混为一个最优模型。15组合平均按4个单模态、6个双模态、4个三模态、1个全模态各组合等权，**不是把四种模态数量分别平均再等权**。

### 原子区域：ED、NCR/NET、ET

Dataset137内部标签为ED=1、NCR=2、ET=3。这里的NCR是BraTS坏死/非增强核心的合并标签；如果汇报使用“NET”，应标注“本数据集对应NCR/NET合并核心”，不能声称把坏死与纯非增强肿瘤分别评估了。

| 模型 | 全模态ED | 全模态NCR/NET | 全模态ET | 全15 ED | 全15 NCR/NET | 全15 ET |
|---|---:|---:|---:|---:|---:|---:|
| ModDrop | 85.1997 | 72.9050 | 89.1580 | 77.2872 | 56.8677 | 76.9788 |
| 小Generalist | **86.4214** | **74.7860** | 89.1102 | 78.6898 | **62.0850** | 77.5567 |
| FullSize | 86.3404 | 74.6870 | 89.0717 | **78.8810** | 61.8719 | **77.7158** |
| SharedJoint | 85.9377 | 74.5993 | **89.1998** | 78.2608 | 61.4916 | 77.3203 |

**NCR空目标说明：** test100有3例GT不存在NCR；沿用原评价时，预测和GT均空的Dice记为未定义并排除，GT空但预测不空记0。全模态四模型均有100个有效值；全15下各mask有效病例数为98–100（ModDrop为99–100）。因此NCR原表均值的有效分母随模型和mask变化，不宜只凭小数点差异排序。

补充固定同97例GT含NCR的患者，全部15组合NCR平均为：ModDrop **58.4972**、小Generalist **63.4618**、FullSize **63.5531**、SharedJoint **62.8350**。这解释了原表小Generalist略高而固定阳性病例FullSize略高的现象：空GT处理也影响排序。原口径与固定阳性口径均保存在`atomic_region_summary.csv`。

### 模态数量分层：WT / TC / ET，百分数

| 模型 | 1模态（4组合） | 2模态（6组合） | 3模态（4组合） | 4模态 |
|---|---|---|---|---|
| ModDrop | 84.6128 / 79.1874 / 67.9011 | 88.7367 / 85.0033 / 76.6538 | 90.7875 / 89.5336 / 83.4991 | 91.6943 / 93.0550 / 89.1580 |
| 小Generalist | 85.3514 / 79.8675 / 68.5177 | 89.3734 / 85.9081 / 77.5462 | 91.3512 / 89.8882 / 83.7231 | 92.3273 / 93.3242 / 89.1102 |
| FullSizeGeneralist | 85.5679 / 80.0741 / 68.8249 | 89.5059 / 85.8701 / 77.6837 | 91.3936 / 89.7538 / 83.8160 | 92.3111 / 93.0239 / 89.0717 |
| SharedJoint | 85.1191 / 79.6621 / 68.2760 | 89.1097 / 85.4910 / 77.1818 | 91.1132 / 89.5638 / 83.6026 | 92.0311 / 93.0080 / 89.1998 |

## 2. 比较公平性与置信区间

已程序核对：同100病例、同15组合、manifest记录的MRI/GT SHA256完全一致；相同split=test、fold=0、checkpoint_best.pth选择规则、tile_step=0.5、TTA开启且axes=[0,1,2]、FP32 Gaussian滑窗、评价规则一致。四个训练contract均为seed0、300×250 iterations、batch2、patch[128,160,112]、同plans/splits、从头训练、模态数均衡采样；全部日志含epoch299和Training done。

**但不能写“所有训练损失完全相同”。** ModDrop的`exclusive_loss=false`，三个专家模型为true，且专家模型有local/fusion/refined辅助损失。因此当前表格是完整方案对照，不是仅添加一个专家的纯结构因果消融。三个专家方案之间也有第五网络独立/共享、输入显式mask、监督路径等差别。

患者级配对bootstrap（20,000次，seed20261104）：先在每位患者内平均指定组合，再对100位患者重采样；绝不把1500个相关的病例×模态记录当成1500个独立患者。下表单位为绝对百分点。

| 对比 | 范围 | 三区域平均差值 | 95%配对bootstrap区间 |
|---|---|---:|---|
| 小Generalist − ModDrop | 全15 | +0.6260 | [+0.3693, +0.8987] |
| FullSize − ModDrop | 全15 | +0.7140 | [+0.3806, +1.0210] |
| SharedJoint − ModDrop | 全15 | +0.3539 | [+0.0651, +0.6520] |
| SharedJoint − 小Generalist | 全15 | −0.2721 | [−0.5068, −0.0557] |
| SharedJoint − 小Generalist | 全模态 | −0.1743 | [−0.4494, +0.1001] |
| FullSize − 小Generalist | 全15 | +0.0880 | [−0.1179, +0.2661] |

这是单次训练的患者抽样不确定性，不覆盖不同随机种子的训练波动，也未对多重比较做校正。不能据此宣布小Generalist在所有条件下显著优于FullSize或SharedJoint。完整区域级区间见`paired_differences.csv`。

## 3. 第五专家并不只是“和主干一样但小一点”

| 属性 | 主干Joint | 小Generalist | FullSizeGeneralist | SharedJoint第五节点 |
|---|---|---|---|---|
| 参数 | 一套独立主干 | 另一套独立参数 | 另一套独立参数 | 与主干完全共享同一套参数 |
| 输入 | 4个屏蔽后的MRI通道 | 4个MRI＋4个可用性通道 | 4个MRI＋4个可用性通道 | 同主干4通道，不新增8通道网络 |
| 骨架 | nnU-Net plans PlainConvUNet | 项目中vendored SimMLM UNet | nnU-Net plans PlainConvUNet | 同一主干 |
| stage宽度 | 32,64,128,256,320,320 | 8,16,32,64,80,80 | 32,64,128,256,320,320 | 同主干 |
| 监督 | 最终融合主任务＋主干粗尺度DS；主任务含Exclusive约束 | 独立local辅助，参与fusion/refined监督 | 与小Generalist同类辅助 | 不重复计raw-Joint local项；参与融合和refined监督 |
| 前向 | 主干一次 | 额外第五网络一次 | 额外第五网络一次 | 直接复用主干本次logits和decoder特征 |

即使FullSize的拓扑宽度与主干相同，也有输入通道、参数、监督位置和梯度路径差别。“输入信息都来自同一组MRI”不意味着函数输出相同，更不意味着在训练中可交换。

实际plans构建并去重统计总参数：ModDrop **30.789M**，小Generalist **40.586M**，FullSize **69.454M**，SharedJoint **38.661M**。小Generalist第五网络为1.929M，FullSize第五网络为30.793M。FullSize相对小Generalist增加约28.87M参数，15组合三区域均值仅增加0.088个百分点；这是当前单次运行的容量/收益观察，不是普遍定律。

**独立五专家：**

\[
z_G=G_{\theta_G}([x\odot a,a]),\quad z_J=J_{\theta_J}(x\odot a),\quad\theta_G\ne\theta_J,
\]
\[
(\tilde z_1,\ldots,\tilde z_4,\tilde z_G)=C(E_1,\ldots,E_4,G),\qquad
z=(1-\beta)z_J+\beta\left(\sum_{m=1}^4w_m\tilde z_m+w_G\tilde z_G\right).
\]

**SharedJoint：**

\[
(\tilde z_1,\ldots,\tilde z_4,\tilde z_J)=C(E_1,\ldots,E_4,J),\qquad
z=(1-\beta)z_J+\beta\left(\sum_{m=1}^4w_m\tilde z_m+w_J\tilde z_J\right).
\]

只有在`zG=zJ`、状态特征一致、通信结果与权重一致、梯度约束一致等额外条件下才可能等价；现有代码不满足这些条件。主干进入QKV还会改变其他专家收到的消息，不能仅把最后一项名称替换后宣布两者等价。

将通信后Joint写成`zJ + δJ`，固定一次前向的系数后，共享方案的最终输出可分解为：

\[
z=[(1-\beta)+\beta w_J]z_J+\beta w_J\delta_J+\beta\sum_{m=1}^4w_m\tilde z_m.
\]

这表明两条路径包含同一原始Joint预测，不增加一个独立的多模态函数；它并不证明一定发生性能损失，也不意味着共享主干总是占0.84权重。0.84只对应初始化beta=0.2、wJ=0.2，实际训练后系数已经改变。

## 4. 实际路由说明了什么

以下为test100全模态的病例等权路由均值；beta在这些类里按区域学习，但没有启用病例条件beta。

| 模型 | 区域 | beta | 第五节点权重 | T1ce权重 |
|---|---|---:|---:|---:|
| 小Generalist | WT | 0.6171 | 0.1315 | 0.0655 |
| 小Generalist | TC | 0.5403 | 0.0396 | 0.7445 |
| 小Generalist | ET | 0.5571 | 0.0587 | 0.7602 |
| FullSize | WT | 0.7197 | 0.2544 | 0.0577 |
| FullSize | TC | 0.6367 | 0.2735 | 0.4334 |
| FullSize | ET | 0.6670 | 0.2902 | 0.4510 |
| SharedJoint | WT | 0.8488 | 0.2728 | 0.0897 |
| SharedJoint | TC | 0.8595 | 0.3222 | 0.3214 |
| SharedJoint | ET | 0.8381 | 0.3047 | 0.3732 |

小Generalist并没有靠“第五专家直接统治ET输出”取胜：其全模态ET路由里T1ce约76%，第五专家仅约5.9%。第五节点也可能通过消息或训练监督间接影响其他节点，路由权重本身不是因果贡献度。

训练末epoch299的**同一固定val patch**，通信输出与关闭通信修正、保留融合的输出相比，Dice增益如下。该记录来自最后一轮诊断，不能冒充best checkpoint的test100消融。

| 模型 | WT增益pp | TC增益pp | ET增益pp |
|---|---:|---:|---:|
| 小Generalist | +0.00679 | +0.00923 | +0.01713 |
| FullSize | +0.00215 | +0.00456 | +0.00839 |
| SharedJoint | 0 | 0 | 0 |

因此，目前证据还不足以把整体收益归功于QKV通信；需要独立的无通信消融/病例级干预。历史运行里也并非每个Generalist输出移除实验都下降，存在区域与缺失组合依赖。

## 5. 可以讲、也能被检验的解释

**汇报用表述：**“我们原先希望用主干替代第五专家，实现参数共享与统一的多模态交互。实验表明，共享版本保留了相对ModDrop的部分收益，但在缺失模态平均表现上弱于独立专家。独立第五分支不仅增加容量，还引入了显式可用性条件、独立监督和独立的多模态表征；共享会把输出旁路与通信节点绑定到同一参数，使两条路径的误差和优化目标更耦合。结果更支持研究独立分支的互补作用，而非将第五分支解释为多余主干。”

证据与假设应分开：

| 解释 | 当前证据 | 还需验证 |
|---|---|---|
| 独立函数能形成互补预测 | 代码明确独立参数/监督/输入；小模型已有收益 | val80逐病例错误相关性、独立输出与融合输出对比 |
| 显式availability有助于缺失模式 | 独立Generalist为8通道，共享Joint为4通道 | 保持其他条件不变的mask-input消融 |
| 参数共享带来梯度耦合 | 共享主干同时经过旁路、QKV发送/接收和融合监督，这是计算图事实 | 测量各loss梯度夹角；不能直接宣布梯度冲突已经发生 |
| 小网络有更合适的归纳偏置 | 小模型全模态WT/TC略高，FullSize全15均值略高 | 多seed、等预算/参数对照；当前不能声称“大网络必过拟合” |
| 主干吞没专家导致退化 | SharedJoint实际beta约0.84–0.86，并非保持初始化旁路占比 | 需要实际输出和通信干预，不能用初始化0.84解释训练末结果 |

不建议为了“讲故事”写“SharedJoint很差”或“独立第五专家已经被证明是性能提升的唯一原因”。更准确的科学问题是：**多模态上下文应来自独立监督的分支，还是与主预测路径共享？在缺失模态任务中，这种独立性是否比增加容量更重要？** 本表提供趋势证据，尚未完成所有因果消融。

若后续补实验，优先级为：同损失ModDrop对照；固定checkpoint病例级关闭通信/移除第五输出/移除第五发送消息；独立分支取消availability；共享节点stop-gradient或改变辅助监督的单因素对照。当前快速交互demo可以继续使用既有小Generalist结果，无需等待这些训练。

## 6. 文件与复现

- `ablation_summary.csv`：全模态、各模态数、全15与缺失14，PPT主表直接使用。
- `ablation_by_mask.csv`：15组合逐区域表。
- `paired_differences.csv`：患者级配对区间与胜负病例数。
- `routing_summary.csv`：各组合、区域和节点的平均路由。
- `atomic_region_summary.csv`：ED、NCR/NET、ET的原口径与固定GT阳性病例均值，附有效分母。
- `training_audit.csv`、`four_model_analysis.json`：训练/评价合同、来源摘要与末次patch诊断。
- `model_metadata.json`：实际CPU建模参数量与best checkpoint内的epoch字段。
- `case_differences.csv`：逐病例差值，仅作回顾性分析，不用于test调参。

```bash
cd /data02/chujingyi
env LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib \
  /database2/chujingyi_env/lightmunet/bin/python \
  brats_dataset_audit/presentation_demo_20261104/analysis/analyze_four_models.py

env LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib \
  PYTHONPATH=/data02/chujingyi/nnUNet \
  /database2/chujingyi_env/lightmunet/bin/python \
  brats_dataset_audit/presentation_demo_20261104/analysis/inspect_model_metadata.py
```

这两个脚本不启动推理/训练、不修改原始结果。best checkpoint字段均为`current_epoch=298`；四者均按原流程完成300轮。少量采样日志中的AMP跳步四者都出现过，未见Shared独有的持续非有限梯度证据，不能把当前差值归咎于训练退出或数值崩溃。
