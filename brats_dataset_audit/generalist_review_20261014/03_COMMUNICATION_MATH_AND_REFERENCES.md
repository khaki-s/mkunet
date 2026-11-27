# CommV2 通信：数学核查、论文依据与新增候选的边界

## 1. 可以成立的结论

目前CommV2与LocalV2接近，跨专家通信的增益尚未被本次实验支持。这不等于通信必然无效，也不意味着应该持续增加模块直到test100出现正差值。先用匹配的消融识别收益来源。

原通信是本项目构造的可微专家消息传递：单模态UNet输出局部logit与低分辨率状态，QKV决定消息聚合，残差头修正logit。它不是UNet本身带的注意力，也不是已经复现并验证的某个2025顶会agent完整模型。原来的“空间value+区域差异+局部残差+0.1系数”组合，不应整体署名给TarMAC或某篇LLM论文。

## 2. 原 QKV 的确定性限制

记第i个专家状态为hᵢ，Pᵢ为1×1×1投影，uᵢ=GAP(Pᵢhᵢ)，每个区域c生成qᵢc、kᵢc、空间value Vᵢc。原代码为：

\[
s_{ijc}=q_{ic}^{T}k_{jc}/\sqrt d,\qquad
a_{ijc}=\frac{\exp(s_{ijc})}{\sum_{l\in A\setminus\{i\}}\exp(s_{ilc})},\qquad
M_{ic}=\sum_{j\in A\setminus\{i\}}a_{ijc}V_{jc}.
\]

不存在的发送者和接收者被屏蔽；无同伴时输出零消息。这里sqrt(d)是在独立、单位方差分量近似下控制内积方差的标准缩放，并不保证学习后的向量满足这些假设。

**当只存在两个专家时**，对每个接收者只有一个候选发送者，因此a=exp(s)/exp(s)=1。softmax导数为：

\[
\frac{\partial a_j}{\partial s_l}=a_j(\mathbf 1_{j=l}-a_l)=0.
\]

这条消息选择路径的Q/K梯度为0；value、投影和修正头仍可能学习。**单模态时**没有同伴，通信成为局部修正。四专家的15种输入里，4个单模态组合和6个双模态组合都没有可学习的“同伴之间选择”。这只说明Q/K的选择退化，不是整个模块完全没有梯度。

此外，原attention是每patch、每区域、每接收者一组权重，空间上共享。它能决定总体更信任谁，却不能直接表示“边界A信任T2，局部B信任T1ce”。低分辨率消息也可能与局部分支重复；这些是合理机制假设，尚不能从相近的最终Dice单独证实。

## 3. 顶会依据：分别支持到哪一步

| 工作 | 来源与实际代码 | 支持的部分 | 不支持的夸大结论 |
|---|---|---|---|
| TarMAC: Targeted Multi-Agent Communication | [ICML 2019原文](https://proceedings.mlr.press/v97/das19a.html) | 接收者query、发送者key/value的目标式通信，原公式候选含自身 | 不是2025/26论文；本轮未核实到作者官方代码库，不当作“完整开源实现” |
| Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)；[作者源码](https://github.com/qiuzh20/gated_attention/blob/f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2/modeling_qwen3.py#L351) | SDPA聚合结果乘query相关sigmoid gate；提供headwise和elementwise实现 | 它是LLM注意力论文，不是模态agent或BraTS论文；不能转移其效果结论 |
| R3DM: Enabling Role Discovery and Diversity Through Dynamics Models in Multi-agent Reinforcement Learning | [ICML 2025](https://proceedings.mlr.press/v267/goel25a.html)；[作者库](https://github.com/UTAustin-SwarmLab/R3DM/tree/a88688dcd5dd828e4df9a4acc8f99515746010d6) | agent分工应与任务行为相联系，而不是只画权重图 | 依赖轨迹/动力学/回报的目标不宜直接塞进静态分割loss；本轮未实现 |
| CoSDH | [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_CoSDH_Communication-Efficient_Collaborative_Perception_via_Supply-Demand_Awareness_and_Intermediate-Late_Hybridization_CVPR_2025_paper.html)；[作者库](https://github.com/Xu2729/CoSDH) | 自动驾驶多agent根据发送方供给与接收方需求选择空间协作区域 | 当前代码没有实现CoSDH；它更适合作为后续空间选择性通信的依据 |
| RDcomm | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c32aaa92fcd18a0482d2800473cf1894-Abstract-Conference.html)；[作者库](https://github.com/gjliu9/RDcomm)当前只有Coming soon README | 面向任务信息、减少重复消息的通信设计；在3D检测及BEV分割实验 | 尚无可复用完整实现；率失真分析有自己的假设，不是BraTS Dice提升定理 |

作者代码已保存可访问仓库的commit、文件树和抽查源码，见[literature/repositories](literature/repositories/)。公开仓库存在不等于本机复现过论文结果。

## 4. 已实现的候选：自身候选 + 输出门控

新增Gated主候选在A=S∪{g}上保留self：

\[
a_{ijc}=\operatorname{softmax}_{j\in A}(s_{ijc}),\quad
g_{ic}=\sigma(W_{gc}u_i),\quad
\widetilde M_{ic}=g_{ic}\sum_{j\in A}a_{ijc}V_{jc}.
\]

这里使用headwise gate：每个接收者、每个WT/TC/ET head一个值，广播到空间位置。参考官方`modeling_qwen3.py`中`attn_output * torch.sigmoid(gate_score)`；不是把一个可学习全局标量重新命名为智能体。

Generalist加入后，即使只有一个物理模态，也有两个可用计算节点。保留self使softmax有两个候选，通常不再恒为1。若两者表征完全相同、投影退化等，梯度仍可能为零，不能保证必然学出分工。

区域差异路径为：

\[
D_{ic}=g_{ic}\left[\sum_j a_{ijc}p_{jc}-\left(\sum_ja_{ijc}\right)p_{ic}\right],\quad
z'_i=z_i+0.1R_i([P_ih_i,\widetilde M_i,D_i]).
\]

差异路径也乘gate，避免“消息被抑制，但通过另一条差异输入仍泄漏”的问题。gate=0是理论极限，sigmoid有限参数一般不能精确到0；它控制接收幅度，不能被解释为有/无贡献的硬判决。

这个组合仍然是项目适配：原文的token注意力改为专家状态注意力，原来的三维value和残差头继续保留，区域差异门控不是原论文公式。支持的是设计机制和实现来源，不是已完成的效果证明。

## 5. 残差初始化与总loss为什么能训练

修正头最后一层W初始化为0，残差系数固定0.1，因此初始z'=z。若G=∂L/∂z'，则：

\[
\partial L/\partial W=0.1\,G H^T.
\]

只要G与输入H非退化，末层可在第一步更新。第一步传到更前层的梯度含W，故为0；W离开0后，Q/K/gate等才获得梯度。若同时把可学习残差系数也设为0，则会出现双零阻断风险。当前实现没有同时置零二者。

直接修正监督L_ref通过相同z'回传，给每个存在专家提供不经过融合路由缩小的监督路径。它仍是Dice+BCE，不是通信策略的RL reward。总loss及每项系数见[实现文档第4节](02_GENERALIST_IMPLEMENTATION_AND_TRAINING.md)。

验证已检查：初始残差恒等、零发送者不会NaN、缺失专家不参与、数次更新后Q/K/value/gate都有非零梯度。**非零梯度是可训练性的检查，不能当有效通信的证据**。

## 6. 先做严格2×2，再试新通信

无需先“调好Comm”才能加入Generalist。先保留旧公式，只改变有无第五专家：

| | 四专家 | 五专家 |
|---|---|---|
| 原局部修正，无跨专家消息 | 已有 LocalV2 | **GeneralistLegacyLocalV2Loss300** |
| 原同伴通信 | 已有 CommV2 | **GeneralistLegacyV2Loss300** |

新LegacyLocal完全沿用原LocalV2的零消息/零差异定义，新增第五专家之外不引入self/gate变更。两种五专家新类均有相同构造的参数和直接监督；gate被禁用。

即便保留旧通信公式，第五专家也可能改变通信的作用：两个物理模态加Generalist后有三个节点，每个接收者开始有两个同伴可选；一个物理模态加Generalist仍只有两个节点，旧peer-only注意力依然恒为1。这解释了为什么可以直接做五专家对照，而不必先证明四专家Comm有效；它并不预言实际Dice一定提高。

之后再比较含self的`GeneralistLocalV2Loss300`与`GeneralistV2Loss300`，并用Ungated分解门控因素。若旧五专家Local与Comm仍接近，优先保留Local作为简单基线，同时把新通信作为独立假设检验；不需要把所有备选一次跑完。

在逐病例配对差和多seed支持下，才考虑使用“通信提高鲁棒性”的表述。更强证据包括：训练好的模型在固定输入下关闭消息后变差，且相对于同参数Local重新训练也有收益。单看attention热图、参数梯度或一个平均Dice不能证明这一点。
