# 主干就是第五节点：SharedJoint LegacyV2（2026-10-30）

新类：`nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300`。

## 1. 此次落实的结构

只有**一套主干＋四套单模态专家**。第五通信节点直接引用主干本次前向得到的logits和
decoder特征；没有独立Generalist、没有第二次主干前向，也不把主干复制注册为第五专家。
主干仍输入四通道已屏蔽MRI，不增加八通道输入，不detach其通信特征。

实际Dataset137 plans参数量：

| 部分 | 参数量 |
|---|---:|
| 主干（只一套） | 30,789,391 |
| 四个独立单模态专家合计 | 7,708,444 |
| 原独立小Generalist LegacyV2整网 | 40,586,247 |
| 新SharedJoint LegacyV2整网 | 38,660,696 |

原独立第五专家的1,928,623参数被移除，Joint状态投影由64→16变为256→16多3072参数；
净减少1,925,551参数。旧FullSize模型约6945万参数，新模型没有那套额外同规模UNet。

```text
四MRI（按真实可用性屏蔽） ─→ 主干UNet ─→ 原始zJ ─────────────────×(1-β)─┐
                                     └→ zJ/hJ ─┐                     │
T1    ─→ 原单模态专家 ─→ z1/h1 ────────────────┤                     │
T1ce  ─→ 原单模态专家 ─→ z2/h2 ────────────────┤                     │
T2    ─→ 原单模态专家 ─→ z3/h3 ────────────────┤                     ├→ 最终logits
FLAIR ─→ 原单模态专家 ─→ z4/h4 ────────────────┘                     │
                                五节点原Legacy QKV通信              │
                                  ↓                                │
                   通信后五节点按WT/TC/ET路由加权融合 ───────×β───────┘
```

\[
\tilde z=C_{Legacy}(z_1,z_2,z_3,z_4,z_J;h_1,h_2,h_3,h_4,h_J),
\]
\[
z_{final,c}=(1-\beta_c)z_{J,c}+\beta_c\sum_{m\in\{1,2,3,4,J\}}w_{c,m}\tilde z_{m,c}.
\]

保持原peer-only QKV及残差修正；缺失单模态节点不参与，Joint始终参与。
日志和路由CSV的第五列为`Joint`，明确不叫额外独立Generalist。主干特征经256→16投影，
四专家各自64→16；Joint既向专家发消息，也接收专家消息。

融合前50–99阶段未启通信，此时Joint有效权重为 $(1-\beta)+\beta w_J$。
初始化全模态等权w=0.2、beta=0.2时，Joint合计0.84，各专家0.04。
这两条计算路径都回到同一套主干权重，不是分别训练两个主干。

## 2. 训练保留什么，监督如何去重

| epoch（0起） | 阶段 | 主要训练关系 |
|---|---|---|
| 0–49 | 全模态预热，融合/通信关闭 | 主干原DS监督＋四专家独立辅助监督；第五节点是主干，不再重复加raw-Joint专家loss |
| 50–99 | 原模态丢弃，启用五节点融合 | 原main＋0.25×四专家local均值＋0.25×融合loss |
| 100–299 | 上述＋原QKV通信 | 追加原refined辅助监督，原20轮ramp至0.1；监督五个通信后节点 |

seed、增强、optimizer、300轮、模态采样、patch/batch和原Loss种类/系数保持。
local辅助监督从“五独立专家均值”改为“四独立专家均值”，避免把同一个raw-Joint重复当新网络训练。
通信后的Joint已被修正，仍参与refined监督。这是结构共享后的监督去重，不能说与旧五独立专家的
每个loss项逐项相同。没有新增损失项，没有复制主干权重，没有测试时训练。

## 3. 训练命令

在原可训练环境执行，GPU编号可替换；与旧实验使用相同BRATS_AUDIT_SEED（默认0）。

```bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
unset BRATS_AGENT_INITIAL_WEIGHTS
CUDA_VISIBLE_DEVICES=2 nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300
```

结果写入新目录：

```text
/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0
```

不要使用旧FullSizeLegacy或独立Generalist checkpoint加`--c`续训新类。
旧类/结果保留作消融，新架构从头训练。代码复用原训练流程，不自动启动训练。

## 4. test100×15评价命令

先在原val80确定协议和checkpoint规则，固定后执行；下面显式使用`checkpoint_best.pth`。
清单为已经核对过与train320/val80不重叠的100测试病例，同一组数据覆盖15组合。

```bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
SHARED_MODEL=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300__nnUNetPlans__3d_fullres
CUDA_VISIBLE_DEVICES=2 python scripts/brats2021_audit_v2/evaluate_generalist_15_modalities.py \
  --dataset 137 --trainer nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300 \
  --model-folder "$SHARED_MODEL" --fold 0 --split test \
  --checkpoint checkpoint_best.pth --masks all15 \
  --manifest /data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/manifests/test100_full.json \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs \
  --output "$SHARED_MODEL/fold_0/test100_15_modalities" --device cuda &
```

此命令保留默认TTA，不保存概率。如需后续交互，另按原流程保存全模态概率，不能从硬标签还原置信度。
已有结果目录不能覆盖；若先前运行中断，应保留记录另选新输出目录。

## 5. 代码与检查

- 架构：`nnunetv2/utilities/brats2021_audit_v2/agent_v2/shared_joint/network.py`
- 训练/去重损失：同目录`trainer.py`
- 五节点诊断：同目录`diagnostics.py`
- 新入口：`nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300.py`
- 检查：`scripts/brats2021_audit_v2/test_shared_joint_legacy.py`

实际plans参数量与检查结果见`verification_shared_joint.json`。检查覆盖15组合、主干只算一次、
live tensor共享及双向通信梯度、预热loss去重、epoch collate、checkpoint与既有predictor。
官方PlainConvUNet内部原有decoder.encoder路径别名保持不变；没有给第五节点新增参数别名，
传入optimizer的参数对象仍唯一。

未运行真实患者训练、GPU显存测试或质量评价；不能承诺新类比现有最佳LegacyV2更好。
