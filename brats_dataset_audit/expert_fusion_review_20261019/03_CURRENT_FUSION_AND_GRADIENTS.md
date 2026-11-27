# 现在四/五专家究竟怎样影响 UNet

## 1. 当前执行路径

此处对应 LocalV2/CommV2 及本次两个 GeneralistLegacy 类。仓库早期另有 skip feature MoE，但这些类构建的是 `baseline` joint 主干，不能把另一个模块的实现当成当前模型的路径。

```mermaid
flowchart LR
    X[4通道输入和显式mask] --> J[Joint UNet encoder + decoder]
    X --> E[4个单模态UNet专家]
    X --> G[第五Generalist：仅五专家模型]
    E --> C[Local局部修正 / Comm跨专家消息]
    G --> C
    X --> R[区域路由：每patch的WT/TC/ET权重]
    C --> M[专家logits加权求和]
    R --> M
    J --> F[主干与专家logits融合]
    M --> F
    F --> L[最高分辨率分割损失]
    J --> D[低分辨率deep supervision]
```

代码：[四专家forward](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v1/network.py:50)、[五专家forward](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/network.py:31)。

## 2. 实际融合公式

令 $c\in\{WT,TC,ET\}$，$v$ 为体素，$m$ 为专家。通信或局部修正后的专家 logits 为 $\widetilde z_{m,c}(v)$：

$$
z_{E,c}(v)=\sum_{m\in A}w_{c,m}(x,a)\,\widetilde z_{m,c}(v),\qquad
z_{F,c}(v)=(1-\beta_c)z_{J,c}(v)+\beta_c z_{E,c}(v).
$$

* `w` 是 `[B,3,4]` 或 `[B,3,5]`，由输入和mask决定，缺失单模态专家权重为0，其余权重和为1。
* `w` 没有 D/H/W 维度，同一patch内所有位置使用相同的专家比例；不同滑窗的比例可以不同。
* 当前类 `conditional_beta=False`，$\beta_c=\sigma(b_c)$ 为三个可训练标量，跨病例、mask、位置共享。
* `fuse()` 对 logits 做加权求和，接着与主干 logits 混合；没有在这里拼接专家特征，也不是对 softmax/sigmoid 后概率做平均。
* 仅最高分辨率输出被替换为融合结果；低分辨率 deep supervision 仍来自 joint decoder。

所以它已有“按输入、按语义头选择专家”的能力，但没有“同一病灶中心与边界选择不同专家”的空间路由。

## 3. 通信 QKV 在哪里

专家各自输出约1/8尺度 decoder 特征。Q/K 来自这些特征的空间平均；按接收专家、区域头和发送专家计算注意力。V 保留空间特征图，融合后的消息及专家预测分歧经过卷积，修正**专家自己的 logits**。

因此不能简单说“通信完全没有空间信息”：消息本身有空间信息、修正卷积也有局部感受野。但是“从哪个专家接收多少”的注意力系数没有体素维度，且消息接收者是专家，joint UNet 没有参与 Q/K/V。

当前没有 `expert feature → joint skip/decoder feature` 的注入边，也没有以专家预测为教师、专门监督 joint 分支的蒸馏项。

## 4. 对主干的梯度是什么

记最高分辨率主损失为 $L_0(z_F,y)$，deep supervision 权重为 $d_s$。当前 router 和 beta 不读取 joint 特征，专家参数与 joint 参数独立，因此：

$$
\frac{\partial L}{\partial z_{J,c}(v)}
=d_0(1-\beta_c)\frac{\partial L_0}{\partial z_{F,c}(v)}
\quad\text{（最高分辨率路径）}.
$$

joint 参数同时接收低分辨率 DS 梯度：

$$
\nabla_{\theta_J}L
=d_0 J_J^T[(1-\beta)\odot\nabla_{z_F}L_0]
+\sum_{s>0}d_s\nabla_{\theta_J}L_s.
$$

专家的直接辅助损失、专家融合辅助损失及 refined auxiliary loss 不直接更新 joint 参数。它们改变专家预测后，会通过共同的最终损失影响 joint 学到的结果；这属于耦合优化，不等于显式教师指导或特征交互。

beta 越大，最高分辨率 joint 路径中的显式链式因子越小。但不同模型的总梯度大小还取决于损失导数、激活和低分辨率DS，不能只凭beta判断梯度消失或性能因果。

## 5. 已训练模型实际学到了什么

Comm5 在完整验证病例上的 $\beta$：WT=0.6169、TC=0.5403、ET=0.5570；这些值在缺失组合里相同。其对应 joint 直接系数约为0.3831、0.4597、0.4430。

全模态的平均专家内部路由：

* WT：FLAIR=0.5109，Generalist=0.1348。
* TC：T1ce=0.7419，Generalist=0.0415。
* ET：T1ce=0.7534，Generalist=0.0626。

这说明当前路由确实存在分工，并非一直均匀权重。但是 Generalist 的直接最终系数为 $\beta_cw_{c,G}$，全模态约为 WT=0.0832、TC=0.0224、ET=0.0349。专家 logits 尺度和通信路径也会影响输出，不能把这些数值称为独立因果贡献或强行要求 Generalist 占20%。

依据：[validation_routing.csv](analysis/validation_routing.csv)。若要验证真实贡献，应固定输入和参数，分别切断专家输出边与发送消息边，比较逐区域 Dice/FP/FN；只看权重热图不够。

## 6. 对下一步改造的含义

要实现“专家指导主干哪里改”，至少有两个独立问题：

1. **输出在哪里更信任哪个分支？** 学习空间变化的专家权重和 joint/expert 混合系数。
2. **joint 中间特征怎样接受专家证据？** 让 joint decoder 的局部特征作为 query，从可用专家特征取信息，再残差注入解码器。

第一种仍是输出融合；第二种才新增显式的专家→主干特征路径。两者应分开消融。
