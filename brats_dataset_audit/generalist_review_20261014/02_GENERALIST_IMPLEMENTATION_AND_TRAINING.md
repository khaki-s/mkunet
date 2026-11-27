# 四个专用专家 + 一个全能专家：已实现代码与训练方案

## 1. 已实现的范围

在 `nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/` 新增独立网络、模块、损失归一化、诊断和 trainer。原有 SemanticMissing、CommV2、LocalV2 类不改动。没有启动正式训练；LLM交互分割仅有计划，不包含在这些新类里。

原网络已经有一个看全部可用输入的 joint nnU-Net。此次新增的 **Generalist 是第五个独立轻量 UNet 专家**，有自己的参数、直接监督、融合权重和通信状态；不是给 joint 改名。总结构为一个 joint 主干，加五个专家；因此参数量和计算量高于原四专家模型，需要同时报告资源成本。

按实际plans构建：原CommV2为38,626,562个参数，新五专家为40,586,247个，增加1,959,685（约5.07%）。Generalist自身1,928,623个参数。参数只增加约5%不代表运行时间/显存也只增加5%，尤其单模态输入时还要运行一个完整Generalist分支。

## 2. 输入、标签、结构

| 项目 | 约定 |
|---|---|
| 外部图像 | 四个固定槽位：T1、T1ce、T2、FLAIR |
| 物理 mask | B×4，1存在、0缺失；非空15种组合 |
| 四个专用专家 | 各自只读取对应存在模态；缺失样本跳过该专家 |
| Generalist | 读取零填充后的四通道图像，以及四个广播 availability 位，共8个内部通道 |
| 专家 mask | B×5，最后一位恒为1；不允许四种物理模态全缺失 |
| 输出区域 | WT=(1,2,3)、TC=(2,3)、ET=(3) |
| 导出内部标签 | ED=1、NCR=2、ET=3；原始BraTS标签1/2/4映射为内部2/1/3 |

Generalist 不接触被遮蔽模态。增加 availability 通道是本项目的接口设计，不是模拟出额外影像，也不被声称为原论文的模块。单模态时有“该模态专家+Generalist”两个计算节点，但仍然只观察一种影像，不能宣称增加了观测信息。

```mermaid
flowchart LR
    X[四槽位图像 + 显式物理 mask] --> Z[缺失通道置零]
    Z --> J[joint nnU-Net]
    Z --> S[存在的 T1/T1ce/T2/FLAIR 专家]
    Z --> G[独立 Generalist + availability 通道]
    S --> C[可选：五节点注意力与残差修正]
    G --> C
    C --> F[按 WT/TC/ET 的五专家路由融合]
    J --> O[与 joint 按 beta 融合]
    F --> O
    O --> Y[三区域预测与内部标签导出]
```

令物理集合为 S，专家集合 A=S∪{g}。融合为：

\[
w_{cm}=\operatorname{softmax}_{m\in A}(r_{cm}(x\odot a)),\quad
z^{E}_{c}=\sum_{m\in A}w_{cm}z'_{mc},\quad
z_c=(1-\beta_c)z^J_c+\beta_c z^E_c.
\]

缺失专家的权重严格为0；Generalist 的权重由学习决定，不强制它主导。β仍为每区域可学习参数，初始0.2，保持原V2设定。路由是 patch 级，不是体素级解释。

## 3. 通信改了什么，依据在哪里

主新类使用 **包含自身的注意力 + 接收者相关的 sigmoid 输出门控**；详细数学、原论文和实现对应见 [通信依据](03_COMMUNICATION_MATH_AND_REFERENCES.md)。QKV来自通信模块，不是 UNet 专家自带。

原V2排除自身；只有两个 agent 时每人只有一个同伴，注意力恒为1。新机制保留自身作为候选，可学习“依赖自己还是依赖其他专家”。再用 NeurIPS 2025 Gated Attention 的 headwise 输出门控控制消息幅度。原有低分辨率空间 value、区域差异输入和0.1残差解码保留为3D任务适配。

这不是对某篇论文完整系统的复现。新增通信尚无本数据集效果结果，不能因它引用顶会论文就承诺提高 Dice。

## 4. 实际总损失：不加入未经核查的“agent reward”

主损失保留原 nnU-Net 深监督及 ExclusiveHierarchyLoss：

\[
L_{main}=\sum_s\omega_s\left[L_{region}(z^{(s)},y^{(s)})+0.1L_{exclusive}+0.05L_{hierarchy}\right].
\]

最高分辨率使用最终融合，其余尺度仍为 joint decoder 原输出。`L_region` 是继承的 nnU-Net Dice+BCE（其 Dice 项采用负 Dice 约定）；负的日志 loss 不等于损失错误。Exclusive/Hierarchy 是既有项目方法，不冒充本轮借用的顶会损失。

直接专家监督与融合监督：

\[
L_{local}=\frac1B\sum_b\frac1{|A_b|}\sum_{m\in A_b}L_{region}(z_{bm},y_b),\qquad
L_{fuse}=L_{region}(z^E,y).
\]

通信/局部修正输出采用现有V2的非负 Dice+BCE：

\[
\ell_+(z,y)=\operatorname{BCEWithLogits}(z,y)+\frac13\sum_c
\left[1-\frac{2\sum_v\sigma(z_{cv})y_{cv}+10^{-5}}{\sum_v\sigma(z_{cv})+\sum_vy_{cv}+10^{-5}}\right],
\quad L_{ref}=\frac1B\sum_b\frac1{|A_b|}\sum_{m\in A_b}\ell_+(z'_{bm},y_b).
\]

以代码的0起始 epoch e 表示：

\[
L=\begin{cases}
L_{main}+L_{local},&e<50;\\
L_{main}+0.25L_{local}+0.25L_{fuse}+\lambda(e)L_{ref},&e\ge50,
\end{cases}
\quad \lambda(e)=0.1\,\operatorname{clip}((e-100)/19,0,1).
\]

无修正类的 λ 恒为0。所有新类关闭 LoMix，与当前V2主对照保持一致。0.25、0.1、0.05等均来自当前项目的既有设定，不是从论文结果倒推出的最佳系数，也没有在test100上调过。

**代码依据：**[SimMLM ICCV 2025 的 Dice+BCE](https://github.com/LezJ/SimMLM/blob/c9be74ba913db08013b8e573ce6cbda25da9ea1a/loss/dice_bce_loss.py) 和 [MoFe 源码](https://github.com/LezJ/SimMLM/blob/c9be74ba913db08013b8e573ce6cbda25da9ea1a/loss/blended_loss.py)已读取。前者与这里的直接分割监督相符；这里用 BCEWithLogits 提升数值稳定性。**没有实现 MoFe**：它需要同一病例多/少模态的成对预测，直接加入会改变 forward 预算，应另立实验。自然场景 [LiMoE CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_LiMoE_Mixture_of_LiDAR_Representation_Learners_from_Automotive_Scenes_CVPR_2025_paper.html)的语义混合监督可作思路参考，但检查到的公开仓库主要是预训练路径，未找到可直接复用的SMS完整实现，不能声称这里复现了它的损失。

新增第五专家后，平均分母从k变为k+1；保持总辅助系数不变，不代表每个旧专家的梯度系数不变。Generalist每个样本都更新，单模态专家只在其模态存在时更新。该差异与增加专家的实验一起明确报告。

## 5. 注册类与消融

所有类可由 `nnUNetv2_train` 自动发现，均300轮、相同optimizer、增强、缺失采样和学习率计划。

| 类名后缀（均加 nnUNetTrainer_BraTS） | 5专家 | 修正 | 通信源 | 输出门控 | 用途 |
|---|---|---|---|---|---|
| AgentGeneralistNoComm300 | 是 | 无 | 无 | 不使用 | 第五专家是否有用 |
| AgentGeneralistLocalV2Loss300 | 是 | 有 | 仅自身 | 有 | 新通信的同参数局部对照 |
| **AgentGeneralistV2Loss300** | 是 | 有 | 自身+所有存在专家 | 有 | 主候选 |
| AgentGeneralistUngatedV2Loss300 | 是 | 有 | 自身+所有存在专家 | 无 | 门控消融 |
| AgentGeneralistLegacyV2Loss300 | 是 | 有 | 仅其他存在专家 | 无 | 原通信公式扩为5节点 |
| **AgentGeneralistLegacyLocalV2Loss300** | 是 | 有 | 消息全部置零 | 无 | 原LocalV2公式扩为5节点 |

不带Legacy的新 Local 控制定义为“仅自身注意力”，不同于旧 LocalV2 的“消息全部置零”。**第一批只需优先跑 GeneralistLegacyLocal 与 GeneralistLegacy**，与已有四专家LocalV2/CommV2组成严格的2×2结构消融。无需先把旧Comm调到显著胜出。之后才试含self/门控的GeneralistLocal与GeneralistV2配对。Ungated仍构造相同gate参数，关闭其作用，避免门控开关改变其他参数初始化。

阶段保持：人类计数第1–50轮完整输入、joint输出监督与专家预热；第51–100轮按模态数量均匀随机缺失、启用融合；第101轮起启用修正，直接修正监督系数到第120轮达到0.1。缺失采样先均匀选k∈{1,2,3,4}，再在k模态组合中均匀选，不是15个mask等概率。

## 6. 用户手动训练命令

先确认沿用原训练环境。以下只是命令文本，本轮未执行训练：

```bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
export BRATS_AUDIT_SEED=0
unset BRATS_AGENT_INITIAL_WEIGHTS

# 第一批：旧Local/Comm各加一个Generalist，分别由用户安排GPU。
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistLegacyLocalV2Loss300
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300

# 第二批候选：第一批评估后再决定，不要求一次全跑。
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistLocalV2Loss300
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistV2Loss300
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistUngatedV2Loss300

# 可选：补完SemanticMissing后，单独识别第五专家而无修正支路的收益。
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistNoComm300
```

这些新类从头训练，不能直接给旧CommV2 checkpoint做 `--c`。如果未来要从旧权重微调，需要单独的权重迁移与训练预算实验。新类正常中断后，可对相同新类加 `--c`，严格核对seed/数据/代码/配置。

更换训练seed时，为每个seed使用不同 `nnUNet_results` 根目录，避免同名trainer/fold覆盖。主方案确定后建议seed 0/1/2，并让各对照使用相同seed集合。

## 7. 推理与五专家贡献记录

普通四模态完整输入可走nnU-Net标准预测。**真实缺失输入必须使用显式mask入口**；仅把通道置零再调用标准predict，网络会默认四模态都在。

新增脚本：

```bash
python scripts/brats2021_audit_v2/evaluate_generalist_15_modalities.py --help
python scripts/brats2021_audit_v2/predict_generalist_missing_modalities.py --help
```

评估时使用原100例manifest、内部标签GT和同一`available_files`协议；参数格式与原脚本相同。按当前历史比较选择 `--checkpoint checkpoint_best.pth`，不要混用best与final。新实验输出到新的`test100_15_modalities`目录。验证新类训练结束时的自动15组合验证只针对80例val。

例如第一批五专家Comm训练完成后手动执行：

```bash
python scripts/brats2021_audit_v2/evaluate_generalist_15_modalities.py \
  --dataset 137 --fold 0 --split test \
  --trainer nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300 \
  --checkpoint checkpoint_best.pth \
  --manifest /data02/chujingyi/brats_dataset_audit/test100_four_modalities_manifest.json \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs \
  --output /data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities
```

五专家Local对应替换trainer与output为`nnUNetTrainer_BraTSAgentGeneralistLegacyLocalV2Loss300`。保持TTA开启，不为不同mask选择不同checkpoint。当前best按完整输入验证曲线选择，这是现有比较的共同规则，不是按test100或每个缺失组合挑最好权重。

共享评估函数 `agent_evaluate.aggregate_case_routes` 仅扩展了第五专家的权重导出，4专家路径保持一致。旧 `scripts/brats2021_audit_v2/evaluate_15_modalities.py` 实际导入旧命名空间，**新类请用这次新增的 generalist 脚本**，否则旧聚合函数不认识第五列。

记录包含：五列region routing、β、effective weight=βw、五专家梯度、Q/K/value/gate梯度、message attention、输出门控、joint/generalist单独预测，以及移除某专家输出边/发送边的验证patch干预。**权重不是因果贡献**；单模态时Generalist也只看同一模态，不能把它的权重解释为另一种模态贡献。

## 8. 文件与兼容边界

| 文件 | 内容 |
|---|---|
| `agent_v2/generalist/blocks.py` | 第五UNet、五路路由、包含自身的门控通信 |
| `network.py` | joint+五专家前向、物理mask与expert mask分开 |
| `losses.py` | 任意存在专家集合的逐患者平均 |
| `trainer.py` | 300轮新类公共实现、五专家诊断与严格续训契约 |
| `diagnostics.py` | 五列路由、梯度、输出与消息干预 |
| `training/.../nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py` | 六个可发现的公开类 |

原V2会对整个`brats2021_audit_v2`目录哈希，因此即使不改旧类，新增文件也会改变旧V2恢复时的代码指纹。已保存本轮修改前的[source_before](source_before/)与[哈希](evidence/source_before_sha256.json)；旧V2若需续训应使用与其训练记录匹配的原代码环境，不能删除哈希检查强行加载。SemanticMissing的原命名空间未修改。

完整验证范围与资源限制见[验证报告](06_VERIFICATION.md)。目前只有有界CPU验证，没有占用正在训练的GPU做完整patch显存测试；新增专家的实际显存峰值需用户首次运行记录，不能把不同batch大小的结果直接合并为严格控制实验。
