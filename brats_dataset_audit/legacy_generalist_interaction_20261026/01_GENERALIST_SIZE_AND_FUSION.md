# 同规模 Generalist：实现与可回答的问题

## 1. 新类与旧类的差别

新增 `nnUNetTrainer_BraTSAgentGeneralistFullSizeLegacyV2Loss300`，继承当前最佳 LegacyV2 训练配方。

不是改写已有结果对应的类。源代码在：

- `/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist_fullsize/network.py`
- `/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist_fullsize/trainer.py`
- `/data02/chujingyi/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentGeneralistFullSizeLegacyV2Loss300.py`

原 Generalist 是 SimMLM vendor UNet，decoder还使用stride=1转置卷积；主干为官方PlainConvUNet。所以“原来只差大小”并不准确。新专家直接由主干同一份 plans 调用官方构造器创建，统一宽度、层数、卷积、归一化和激活。它仍输入四MRI＋四模态可用性通道；主干仅输入四MRI，故不是逐参数完全相同。

| 部分 | 实际 Dataset137 plans 参数量 |
|---|---:|
| 主干 | 30,789,391 |
| 原 Generalist | 1,928,623 |
| 新 Generalist | 30,792,847 |
| 原整网 | 40,586,247 |
| 新整网 | 69,453,543 |

第五专家多于主干的3456参数来自输入通道。保留官方构造的4个未使用粗尺度头但冻结它们；第五专家仍只监督最高分辨率，主干保留多尺度深监督。第五通信投影由64→16改为256→16；其余四专家、router、beta、attention、loss和300轮阶段不变。

所有保留模块先按旧顺序初始化，再在隔离RNG中替换第五专家及投影；同seed下788个保留状态张量逐一哈希匹配。新第五专家不复制、不共享主干权重。这应命名为**第五专家架构/容量消融**，不是纯加宽消融。

## 2. 现有融合到底怎样发生

对于区域 $c\in\{WT,TC,ET\}$，主干输出 $z_{J,c}$，五个专家先各自得到输出，再经专家间通信得到 $\tilde z_{m,c}$：

\[
z_{E,c}=\sum_{m=1}^{5}w_{c,m}\tilde z_{m,c},\qquad
z_{final,c}=(1-\beta_c)z_{J,c}+\beta_c z_{E,c}.
\]

缺失单模态专家的权重为0，Generalist始终看当前可用输入；每个区域可用专家权重总和为1。权重是每个样本/区域的路由系数，当前不是体素级空间注意力。

这不是把五个特征直接cat到主干中间层。融合发生在最高分辨率logits；主干与专家各有独立参数，主干没有进入五专家通信图。最终分割损失通过融合对各支路反传，同时存在专家辅助损失。

**只交换加权的括号是等价的：**

\[
\sum_m w_{c,m}\big[(1-\beta_c)z_{J,c}+\beta_c\tilde z_{m,c}\big]
=(1-\beta_c)z_{J,c}+\beta_c\sum_mw_{c,m}\tilde z_{m,c}.
\]

前提是使用同一个beta及相同已确定的专家输出、权重，且专家权重归一化。若插入新的非线性交互、改变路由依赖或使用专家特定beta，就是另一个模型，需重新定义并控制变量。

因此本次先回答“强Generalist是否有效”，不能据此断言“主干先交互”比“专家先融合”好。新第五专家虽然与主干同规模，仍是辅助分支，不是真正主干参与通信的替身。

## 3. 手动训练

```bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
unset BRATS_AGENT_INITIAL_WEIGHTS
CUDA_VISIBLE_DEVICES=2 nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSAgentGeneralistFullSizeLegacyV2Loss300
```

采用独立目录从头训练，不将旧小Generalist checkpoint当作新模型续训。seed使用与旧实验一致的 `BRATS_AUDIT_SEED`（默认0），核对旧training contract后设置；不要为了减少显存只改新模型batch或patch后仍称严格同训练设置。

保持阶段：epoch0–49预热，50–99加入模态丢弃及融合，100–299加入原专家通信及refined辅助监督。实际原计划patch `[128,160,112]`、batch2；新增约2887万参数，GPU显存尚未实测。

## 4. 最小实验表

| 实验 | 用途 |
|---|---|
| 已完成 LegacyV2，小Generalist | 自动分割基线 |
| 新FullSizeLegacyV2，同plans Generalist | 第五专家架构/容量对照 |
| 同一已训练LegacyV2＋交互修正 | 独立研究提示帮助，不能混入无提示自动分割对比 |

先在原val80核对协议和选checkpoint，再固定设置评估test100×15；报告各模态数量分组、全模态、小ET病例和资源开销，不能只挑最好组合。此前test100已用于探索这一事实应保留，避免将后续模型选择描述为从未接触测试集的盲测。

测试检查的是实现可用性，不是性能提升：CPU真实网络宽度＋小空间合成patch覆盖15组合前/反向、旧权重/RNG一致性、checkpoint、trainer发现及现有predictor路径。检查细节见verification_fullsize.json。
