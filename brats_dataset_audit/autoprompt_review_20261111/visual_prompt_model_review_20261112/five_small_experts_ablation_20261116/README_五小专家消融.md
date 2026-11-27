# 五个小专家、完全移除大主干J的LegacyV2消融

新增可被nnU-Net发现的训练类：

```text
nnUNetTrainer_BraTSAgentGeneralistExpertsOnlyLegacyV2Loss300
```

它回答的问题是：**四个单模态小专家＋独立小Generalist，保留原LegacyV2通信和路由，是否能够在没有大主干J的情况下获得相近分割效果？** 当前只完成代码和技术检查，尚无该类的患者训练结果，不能预先声称性能相同或更好。

## 直接启动

选择空闲物理GPU，通过 `BRATS_GPU` 指定。下面示例为GPU1；本次检查时六张GPU均在工作，没有替你启动正式训练。

```bash
cd /data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/visual_prompt_model_review_20261112/five_small_experts_ablation_20261116
BRATS_GPU=0 nohup ./run_training.sh > train.log 2>&1 &
```

查看日志：

```bash
tail -f train.log
```

脚本直接使用 `/database2/chujingyi_env/lightmunet/bin/python` 和当前 `/data02/chujingyi/nnUNet` 源码，不需要重新安装nnU-Net或切换conda环境。默认Dataset137、3d_fullres、fold0、nnUNetPlans、300epochs、seed0。数据和结果环境变量若已有设置会保留；当前标准结果目录为：

```text
/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/
nnUNetTrainer_BraTSAgentGeneralistExpertsOnlyLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/
```

相同代码/参数的epoch边界续训：

```bash
BRATS_GPU=1 nohup ./run_training.sh --c > resume.log 2>&1 &
```

训练结束后沿用原agent系列的 `perform_actual_validation`，在fold0验证集做15种模态组合评价。单独评价best：

```bash
BRATS_GPU=1 ./run_training.sh --val --val_best
```

等价训练命令（在lightmunet环境且指向本仓库时）：

```bash
nnUNetv2_train 137 3d_fullres 0 \
  -tr nnUNetTrainer_BraTSAgentGeneralistExpertsOnlyLegacyV2Loss300 \
  -p nnUNetPlans
```

## 网络到底保留什么

| 项目 | 原独立小G LegacyV2 | 新ExpertsOnly LegacyV2 |
|---|---|---|
| 大主干J | 一个PlainConvUNet | 完全移除，不构建、不注册、不前向 |
| 单模态小专家 | T1、T1ce、T2、FLAIR，各一个 | 相同四个小专家 |
| 独立G | 小UNet，4 MRI＋4 availability图 | 保留同样的小G |
| 每个小UNet宽度 | `[8,16,32,64,80,80]` | 相同 |
| 物理输入 | `[B,4,D,H,W]`，缺失置零 | 相同 |
| 缺失标志 | 显式4位；G广播到空间后拼接 | 相同 |
| 通信 | 1轮、peer-only、无输出gate | 相同；epoch100开始 |
| 残差尺度 | 固定0.1，纠错头末层零初始化 | 相同 |
| 路由 | 按WT/TC/ET的五节点权重 | 保留；缺失物理节点权重0，G一直有效 |
| 主干旁路/可训练beta | 有 | 无 |
| 主输出 | J旁路与专家混合的logit加权 | 直接是五个小专家的logit混合 |
| 唯一总参数（实际plans） | 40,586,247 | **9,796,853**，约减少75.86% |
| 主输出深监督 | 最高层final＋J粗尺度 | 仅最高分辨率final，无J粗尺度 |

这里的“五个”不是五套都吃四模态：前四个分别只读自己的MRI，G读取 `concat(x_a,broadcast(a))` 的8通道。五个分支参数相互独立，训练和通信则是联合进行。

```mermaid
flowchart LR
    X[4模态MRI + 显式缺失标志] --> P[4个单模态小UNet]
    X --> G[独立小G：4MRI + 4可用性图]
    P --> C[LegacyV2单轮专家通信]
    G --> C
    X --> R[WT/TC/ET路由器]
    C --> F[按区域加权logits求和]
    R --> F
    F --> O[WT / TC / ET 三区域输出]
```

公式为：

\[
\widetilde z_m=z_m+0.1\Delta_m,\qquad
z_{final,c}=\sum_{m\in O_b}w_{b,c,m}\widetilde z_{m,c}.
\]

网络没有J参数，也没有beta参数。沿用已有预测/评价工具时，路由记录中的 `beta=1`、`joint_weight=0` **只是兼容旧CSV字段的固定值**，不是新模型学出来的beta；此时 `effective_weight=weight`。

0–49轮还未开启通信，实际输出为可用物理专家和G的均匀平均；50轮起改用学习到的路由，100轮起改用通信后logits。所有阶段都实际输出专家混合结果，没有隐藏的主干回退。

## 训练设置与必要差异

从头训练、seed0、300epochs、250iterations/epoch、batch2、patch128×160×112，沿用SGD（lr0.01、momentum0.99、Nesterov、weight decay3e−5）、PolyLR、梯度裁剪12、CUDA AMP，以及epoch50开始的cardinality-uniform模态丢弃规则。没有用旧模型checkpoint初始化。

由于不再构建J，随机数消耗次序与原六网络模型不同：保留的是相同专家结构和初始化规则，并不保证相同seed下每个初始张量与旧六网络模型逐项相同。实际五专家初始哈希会记录到训练日志。

损失直接复用原Generalist LegacyV2的计算方法和系数：

\[
L=\begin{cases}
L_{main}+L_{local},&0\le t<50,\\
L_{main}+0.25L_{local}+0.25L_{fusion},&50\le t<100,\\
L_{main}+0.25L_{local}+0.25L_{fusion}+\lambda(t)L_{refined},&100\le t<300,
\end{cases}
\]

其中 `local`、`refined`仍先逐患者、再对该患者可用的物理专家＋G平均；\(\lambda(t)=0.1\min[1,\max(0,(t-100)/19)]\)。主输出损失仍为 `L_R + 0.1 exclusive + 0.05 hierarchy`，但现在只在最高分辨率上计算。

**删除J后，main和fusion监督同一张最终融合输出。**为保留原aux显式系数，没有暗中删掉0.25 fusion；因此epoch50后可合并写成：

\[
L=1.25L_R(z_{final},y)+0.1L_{exclusive}(z_{final},y)
+0.05L_{hierarchy}(z_{final})+0.25L_{local}+\lambda(t)L_{refined}.
\]

这是必须如实记录的训练差异。该类是“移除大主干的五小专家系统”的容量消融，不应将其描述成在深监督和所有梯度预算上与原模型完全匹配的单因素因果证明。若后续需要严格区分J容量与粗尺度监督的作用，可另做保留J但关闭粗尺度监督的匹配对照。

## 怎样理解实验动机

输出系数大只能说明该输出路径在当前模型中权重较高，不能证明主干提供的参数、监督或互补信息可以删除。SharedJoint的第五节点本身还包含J，因此它的beta也不能直接当作“独立小专家占比”。这个新类用真实删除J的方式验证假设，比较时沿用相同fold、同一best/final选择规则及全模态/15组合评价。

## 代码位置

- [nnU-Net注册类](/data02/chujingyi/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentGeneralistExpertsOnlyLegacyV2Loss300.py)
- [网络及五专家构建](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/experts_only/network.py)
- [训练器与无DS/验证适配](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/experts_only/trainer.py)
- [五专家诊断](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/experts_only/diagnostics.py)
- [训练启动脚本](/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/train_five_small_experts_legacy_v2.sh)
- [合成数据技术检查](/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/test_five_small_experts_legacy_v2.py)

原Generalist/SharedJoint注册类、forward和loss源码未改。为让原滑窗/TTA工具能够导出没有J的新模型路由，只在公共 `agent_v1/diagnostics.py::output_summary` 增加“J不存在”分支；旧模型携带J时的字段与计算保持原样，并通过既有路由回归测试。

## 已完成的验证

- 实际Dataset137 plans构建：独立5个小UNet、没有encoder/decoder主干属性、没有beta参数、无分支参数共享，唯一参数9,796,853。
- 全15种模态组合前向、缺失节点路由为0、路由和为1、单模态＋G通信无NaN、隐藏缺失图像的数值改变不影响结果。
- G实际输入为4张已屏蔽MRI＋4张空间常量可用性图。
- 异构batch反传、可用专家梯度、QKV多发送者梯度均正常。单物理模态＋G只有唯一peer，softmax=1，Q/K零梯度是预期行为。
- 真实trainer在合成小patch上执行warmup/fusion/communication阶段优化、主损失及aux、tensor标签验证、epoch日志与15组合patch探针。
- **99→100边界**保存/恢复模型及优化器，下一步参数逐位一致。
- checkpoint注册类发现与strict加载，单个T1ce合成NIfTI的滑窗/TTA、几何导出与五节点路由CSV兼容。
- 既有SharedJoint/Generalist路由回归3项通过；Python编译、Bash语法、启动脚本CLI帮助检查通过。

记录：[CPU检查JSON](cpu_checks.json)、[CPU检查日志](cpu_checks.log)、[既有路由回归](legacy_route_regression.log)。所有优化步骤只用随机合成张量，未训练患者数据，未生成可作为研究结果的Dice。

当前没有空闲GPU，未执行完整patch/batch2的CUDA检查。空闲后可先运行一次合成数据检查（不会进行正式训练）：

```bash
cd /data02/chujingyi/nnUNet
CUDA_VISIBLE_DEVICES=1 \
PYTHONPATH=/data02/chujingyi/nnUNet \
PYTHONNOUSERSITE=1 \
MPLCONFIGDIR=/tmp/brats_five_experts_mpl \
LD_LIBRARY_PATH=/database2/chujingyi_env/lightmunet/lib \
nnUNet_raw=/data02/chujingyi/data/nnUNet_raw \
nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed \
nnUNet_results=/tmp/brats_five_experts_check_results \
/database2/chujingyi_env/lightmunet/bin/python \
  scripts/brats2021_audit_v2/test_five_small_experts_legacy_v2.py \
  --full-patch-smoke \
  --report /data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/visual_prompt_model_review_20261112/five_small_experts_ablation_20261116/full_patch_cuda_check.json
```

正式训练输出与所有旧模型目录分开，不覆盖原Generalist或SharedJoint结果。
