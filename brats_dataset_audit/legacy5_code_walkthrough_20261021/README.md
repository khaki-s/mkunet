**Legacy5：专家通信、主干融合与权重图讲解**

日期：2026-10-21。针对用户指定的 `nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres`，不是其他 Generalist 新版配置。本次只读取源码、checkpoint 和已保存评估，生成说明材料；没有修改训练网络、重训或重新运行测试推理。

交付文件：

- [23页 PPTX](Legacy5_专家通信与融合_代码和权重详解.pptx)：正文可编辑，公式和图表为清晰图片；含逐页演讲者备注。
- [PDF](Legacy5_专家通信与融合_代码和权重详解.pdf)：与 PPT 使用同一版式定义生成，便于预览和分享。
- [逐页讲解稿](讲解稿.md)：每页的说明和完整代码／数据路径。
- [全精度权重 CSV](weights_15_masks.csv)：三种区域、15种模态组合、五个专家。
- [权重统计校验](weight_verification.json)、[PPT结构及版面检查](presentation_verification.json)、[checkpoint核查](checkpoint_verification.json)、[代码哈希及原始探针证据](evidence.json)。

**1．先准确回答：交流后融合到了主干哪里？**

当前前向过程是：**专家间的低分辨率特征消息交换 → 修正专家自身 logits → 专家内部输出加权 → 与 joint UNet 的最高分辨率 logits 混合。**

主干 encoder、skip、decoder 中间特征没有接收专家消息。主干先独立完成预测，训练时通过最终融合损失接收梯度。这是输出层融合和共同优化；如果汇报“将专家特征注入主干 decoder”，就超出了当前代码实际实现。

![总计算图](figures/01_architecture.png)

源码关键顺序见 [generalist/network.py:31](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/network.py:31)：

```python
joint_outputs = self.decoder(self.encoder(x))
joint = joint_outputs[0]  # 训练时启用 deep supervision
local, states = self.semantic.local_predictions(x, joint, mask, communicate)
refined, attention = self.communication(local, states, expert_mask)
weights, beta = self.semantic.weights(x, mask), self.semantic.beta(x, mask)
moe = self.semantic.fuse(refined, weights)
blend = beta[:, :, None, None, None]
final = (1-blend)*joint.float() + blend*moe
```

这里为展示启用融合／通信的训练后阶段，省略了分阶段条件。`local_predictions` 参数中的 `joint` 主要用作输出形状、设备／精度和零张量模板，没有把 joint 的中间特征交给专家。

**2．模型组成和真实开关**

模型由一个独立 joint UNet、四个单模态 UNet 专家和一个独立 Generalist 构成，总共六个分割分支。每位专家都预测 WT／TC／ET，专家不是按肿瘤类别拆分的。

Generalist 读取四通道已遮蔽 MRI，加四通道广播的物理模态可用性，总共8通道。缺失的图像不会作为隐藏信息提供给它。物理 mask 为4位，expert mask 追加 Generalist 后为5位。

训练目录的 [agent_experiment.json](/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/agent_experiment.json) 确认：

| 选项 | 本模型取值 | 含义 |
|---|---|---|
| `communication` | true | 执行专家通信 |
| `local_only` | false | 可接收同伴消息 |
| `include_self` | false | 注意力排除自身 |
| `output_gate` | false | 不启用新版的注意力后 sigmoid gate |
| `conditional_beta` | false | beta 不依赖病例／mask |
| `residual_mode` | fixed_identity | 固定残差尺度，初始修正为零 |
| `null_peer` | false | 没有额外拒收消息节点 |
| 通信轮数 | 1 | 同步一轮消息传递 |

不能因为通用类的默认参数写了 `output_gate=True`，就认为 Legacy 实验启用了它；[注册类:25](/data02/chujingyi/nnUNet/nnunetv2/training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py:25) 明确覆盖为 false。

**3．专家交流：用什么消息，谁听谁？**

把 batch 维省略，每位专家产生：

\[
z_m\in\mathbb R^{3\times128\times160\times112},\qquad
h_m\in\mathbb R^{64\times16\times20\times14}.
\]

`z_m` 是三个区域的完整分辨率 logits；`h_m` 是约1/8尺度 decoder 特征。提取位置由 plans 的 stride 和 `feature_level` 决定，本 plans 实际为 level 3、64通道。[FeatureUNet:28](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v1/blocks.py:28)

每位专家先用自己的1×1×1卷积投影：

\[
H_m=P_m(h_m)\in\mathbb R^{16\times16\times20\times14}.
\]

对投影后的特征做空间平均，生成各区域 Q／K：

\[
\bar H_m=\operatorname{GAP}(H_m),\quad
q_{m,c}=W^Q_c\bar H_m,\quad k_{j,c}=W^K_c\bar H_j.
\]

接收者 m 对发送者 j 的注意力为：

\[
A_{m,c,j}=\operatorname{maskedSoftmax}_{j}
\left(\frac{q_{m,c}^{T}k_{j,c}}{\sqrt{16}}\right),
\quad j\in\mathcal A,\ j\ne m.
\]

通俗理解：接收者的 Q 表达它从同伴摘要中选择消息的条件，发送者的 K 提供匹配依据；这些向量没有“某个维度一定代表边界”等人工指定语义。它们由分割损失训练。

代码 [generalist/blocks.py:147](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py:147)：

```python
pooled = torch.stack([h.mean((2, 3, 4)) for h in projected], 1)
q = self.query(pooled).reshape(b, n, 3, d).float()
k = self.key(pooled).reshape(b, n, 3, d).float()
scores = torch.einsum('bmcd,bncd->bmcn', q, k) / math.sqrt(d)
edges = mask[:, :, None] & mask[:, None, :]
edges = edges & ~identity  # Legacy: 不接收自身消息
attention = scores.masked_fill(~edges[:, :, None, :], -torch.inf).softmax(-1)
```

展示片段省略了代码对无发送者行的稳定处理。`attention` 的实际形状是 `[B,5,3,5]`，依次为接收者、区域、发送者；每个有效接收者／区域沿发送者轴归一化。

全模态时有五个节点，每位可以接收另外四位的消息。单物理模态时有“该模态专家＋Generalist”两个节点，各只有一个同伴，注意力必然为1；此时没有选择发送者的空间，但空间消息和修正网络仍可学习。

所有专家使用通信前的 `local` 和 `states`，因此是一轮同步交流。循环里的前一个 `refined` 不会作为下一个专家的输入。

**4．消息既包括空间特征，也包括预测分歧**

共享的1×1×1 `value` 卷积产生三个区域的空间 V，每区域16通道。按注意力聚合：

\[
M_{m,c}(v)=\sum_{j\in\mathcal A,\ j\ne m}A_{m,c,j}\,V_{j,c}(v).
\]

另一条路径先降采样 logits，再 sigmoid：

\[
p^L_{j,c}(v)=\sigma(\mathcal R(z_{j,c})(v)),\qquad
D_{m,c}(v)=\sum_j A_{m,c,j}p^L_{j,c}(v)-p^L_{m,c}(v).
\]

这里公式针对有效接收者，其注意力行和为1。源码使用 `mass` 保证无源情况也正确。

`M` 传来同伴的空间信息；`D` 提示同伴与自己在哪里意见不同。比如 D 为正，表示同伴聚合后的前景概率高于自己。最终增减仍由修正网络学习，不能把 D 的符号直接当作应该增减标签的真值。

**A 没有体素维度，但 M、D 和修正量有空间变化。** 当前机制不等于逐体素选择不同发送者，也不能说它完全没有局部信息。[源码:169](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py:169)

**5．67通道怎样变成修正后的专家输出**

每位接收专家拼接：自己的 H 为16通道，三个区域消息共48通道，分歧为3通道，合计67通道。

\[
S_m=[H_m;M_{m,WT};M_{m,TC};M_{m,ET};D_m],
\]
\[
\Delta z_m=\mathcal U(C_m(S_m)),\qquad
\widetilde z_m=z_m+0.1\Delta z_m.
\]

`C_m` 是各专家独立的 `Conv3d(67,16,3)` → `LeakyReLU` → `Conv3d(16,3,1)`；U 上采样到完整 patch。`rho` 是 buffer，`tanh(rho)=0.1`，并非可训练 gate。修正头末层零初始化，使初始通信保持原专家输出。0.1乘的是 logits 残差，不表示只改10%的像素，也没有给残差幅度设置严格上界。

![专家内部通信及修正](figures/02_receiver_detail.png)

[实际拼接和残差代码:184](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py:184)：

```python
state = torch.cat((projected[m], message.flatten(1, 2), disagreement), 1)
delta = resize_trilinear(self.correct[m](state), local[m].shape[2:])
refined.append(local[m].float() + self.rho[m].tanh() * residual)
```

**6．参考图的权重是什么：A、w、beta 和 beta×w 必须区分**

| 符号 | 含义 | 维度／变化范围 |
|---|---|---|
| A | 每位专家接收多少同伴消息 | `[B,接收者5,区域3,发送者5]`；patch 内无空间维度 |
| w | 专家集合内部采用谁的修正后 logits | `[B,区域3,专家5]`；随 patch／输入变化，缺失专家为0 |
| beta | 最终输出采用多少专家集合 | 三个可训练全局标量；所有病例、mask、位置共享 |
| beta×w | 每位修正后专家 logits 的最终直接系数 | 与主干系数1−beta一起组成最终混合 |

用户参考图的“average gating weights”画法，在本项目对应 **w**。当前每个专家前面没有各自独立的 beta；每区域只有一个 beta，专家内部再按 w 分配。

router 独立读取已遮蔽 MRI，经5个 `Conv/IN/ReLU` 阶段和线性层产生15个分数，reshape 为3×5。缺失专家在 softmax 前屏蔽。它没有读取通信注意力 A，也没有读取 joint 特征或专家修正后的预测。

\[
w_{c,m}=\operatorname{maskedSoftmax}_{m}(s_{c,m}(x)),\qquad
\beta_c=\sigma(b_c),
\]
\[
z_{E,c}(v)=\sum_mw_{c,m}\widetilde z_{m,c}(v),\qquad
z_{F,c}(v)=(1-\beta_c)z_{J,c}(v)+\beta_c z_{E,c}(v).
\]

两级加权都作用于 logits；这里没有把专家特征拼接进 joint，也没有在最终融合阶段先 sigmoid 再平均。

**7．真实权重图和读法**

热图来自 `checkpoint_best` 的 test100×15 已保存路由。每病例先平均其滑窗／TTA，然后100病例等权平均；不能把所有病例的窗口混在一起，否则窗口多的病例会被加大权重。

列顺序为 FLAIR、T1、T1ce、T2、Generalist，区域顺序为 ET、TC、WT，尽量对应用户参考图。左侧黑／空心点表示物理模态是否存在；Generalist 始终有效。

![专家内部路由 w](figures/05_router_weights_15m.png)

其中三个可直接解释的例子：

- 全模态 ET：T1ce 的平均 w 为0.760211，Generalist 为0.058721。
- 全模态 WT：FLAIR 的平均 w 为0.512604，Generalist 为0.131534。
- 仅 T2 的 ET：T2 的平均 w 为0.5205左右，Generalist 为0.4795左右。物理模态只有一种，计算分支仍有两个。

beta 的真实值来自 best checkpoint；与最后训练轮的 checkpoint 会有细小区别：

| 区域 | beta | 主干系数1−beta |
|---|---:|---:|
| ET | 0.557118595 | 0.442881405 |
| TC | 0.540299773 | 0.459700227 |
| WT | 0.617056668 | 0.382943332 |

将主干与专家最终直接系数一起画出：

![最终系数](figures/06_effective_weights_15m.png)

全模态 ET 的例子：

\[
\text{T1ce最终直接系数}=0.557118595\times0.760211\approx0.423528.
\]

所以图中的0.7602是专家集合内部比例；它对最终输出的直接系数约0.4235，主干自身系数约0.4429。Generalist 还有发送消息影响其他专家的间接路径，不能只看它的直接系数判断有无作用。

![全模态最终系数条形图](figures/04_best_output_coefficients.png)

上述系数不是准确率，也不是因果贡献；不同分支 logits 尺度和消息路径都会影响输出。两位小数只是展示，行和可能因舍入略偏离1，完整数值见 CSV。

训练最后一轮的固定验证 patch 还保存了真实通信注意力：

![通信和路由的差别](figures/03_saved_attention_and_routing.png)

这个探针的非对角 A 大约为0.2491—0.2509，接近对四位同伴均匀分配；而 w 有明显区域偏好。它能说明两者的区别，不能据此推广所有病例，更不能把它冒充 best 的测试集平均。接近均匀也不代表消息完全无用。

**8．训练时怎样影响主干**

融合启用后实际损失为：

\[
L=L_{main}+0.25L_{local}+0.25L_{expert\ fusion}+\lambda_eL_{refined}.
\]

`L_main` 最高分辨率使用 final，低分辨率仍使用 joint 的深监督输出；同时包含当前启用的 ExclusiveHierarchyLoss。local／expert fusion 用区域基础损失，refined 用显式 BCE+(1−Dice)。每个病例先对可用专家平均，再对病例平均。[训练损失:57](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/trainer.py:57)

当前 w、beta 不读取 joint 特征，因此最高分辨率主损失对 joint 输出的直接梯度为：

\[
\frac{\partial L}{\partial z_{J,c}(v)}
=d_0(1-\beta_c)\frac{\partial L_0}{\partial z_{F,c}(v)}.
\]

再沿主干 decoder／encoder 回传，并加上低分辨率深监督梯度。专家改变 z_F 后，会改变损失导数，长期共同训练可能改变主干学到的参数。专家辅助损失自身没有直接指向 joint 参数的梯度路径。

固定输入和主干参数时，仅改变专家通信，不会改写这次已经算出的原始 joint 特征和 joint logits；会改变的是最终融合结果。当前也没有单独的专家→joint 蒸馏损失。

分阶段训练：epoch0—49主干和专家分别监督；epoch50起启用融合及缺失模态训练；epoch100起通信。refined辅助系数由0爬升，epoch119达到0.1。这里 epoch 按代码零起始计数。

**9．汇报可用的准确描述**

“本模型在独立主干之外设置四个单模态专家和一个 Generalist。通过区域分头的同伴注意力，在低分辨率特征上聚合空间消息，并结合预测分歧残差修正各专家 logits；随后由区域条件 router 融合专家输出，再用三个可学习的 beta 与 joint UNet 输出进行混合。专家影响主干的训练来自共同的融合损失，当前没有中间特征注入。”

**10．验证与复用**

关键 forward、通信、FeatureUNet、router 和 trainer 的当前源码 SHA256 与该训练目录保存记录一致。只在 CPU 读取 checkpoint，确认了 best 的 `stage_epoch=297`、通信启用，以及投影16×64、Q/K为48×16、修正头16×67×3×3×3等形状。best 测试热图统一使用该 checkpoint；末轮探针明确标为 epoch299。

统计检查包括：22,500行无重复、每组100病例、缺失专家 w 严格0、每病例每区域专家 w 和约1、effective≈beta×w、同一区域 beta 跨mask恒定。

PPTX 的 XML 和所有内部资源关系已检查。PDF／PNG 预览使用与 PPT 同一版式定义生成，并进行逐页可视检查；当前环境没有 Office／LibreOffice，未声称已用其原生渲染器验收。PPT 使用常见中文字体，其他电脑可能由系统替换字体，PDF 可用于固定版式分享。

复用脚本为 `build_figures.py`、`build_presentation.py`、`pptx_writer.py`。图表另附 SVG，方便改配色、放大和论文排版。单区域放大图见 `figures/05_router_weights_15m_ET.*`、`_TC.*`、`_WT.*`。
