# 五专家如何影响主干，以及本轮改变了什么

## 1. 原模型不是直接cat，也不是五路无权相加

当前GeneralistLegacy的流程：

```text
四个可用MRI及mask → joint UNet → z_joint
每个单模态 → 对应专家 → local logits及低分辨率状态
四个已mask MRI + 四位可用性 → Generalist → 第五专家
Local/Comm → 修正专家自己的logits
区域router → 每个patch的WT/TC/ET专家权重
专家加权logits + joint logits → 最终输出
```

公式：

$$
z_{E,c}(v)=\sum_{m\in\mathcal A}w_{c,m}(x,a)\widetilde z_{m,c}(v),\qquad
z_{F,c}(v)=(1-\beta_c)z_{J,c}(v)+\beta_c z_{E,c}(v).
$$

`w` 是 `[B,3,5]`；同一patch内没有空间维度。当前Legacy类的beta是三个可训练标量。Comm有空间消息，但其Q/K来自专家状态空间池化，修正对象仍是专家自身输出。**joint中间特征此前没有接收专家信息**。

原代码：[generalist/network.py](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/generalist/network.py)。

## 2. 新增的是真实专家→主干特征路径

新包：[agent_v2/feature_injection](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/feature_injection/network.py)。

```mermaid
flowchart LR
  X[MRI和显式mask] --> JE[Joint encoder]
  X --> E[四个单模态专家＋Generalist]
  JE --> JD[Joint decoder约1/8层]
  JD --> Q[局部Query]
  E --> KV[同位置专家Key/Value]
  Q --> A[官方MultiheadAttention]
  KV --> A
  A --> R[零初始化输出投影＋残差注入]
  JD --> R
  R --> HD[继续高分辨率解码]
  HD --> F[保留原logit融合]
  E --> LC[原Local/Comm修正]
  LC --> F
```

每个低分辨率位置 $v$，由主干提出query，各个专家提供独立投影后的key/value：

$$
A_{r,m}(v)=
\operatorname{softmax}_{m\in\mathcal A}
\frac{q_r(v)^\top k_{r,m}(v)}{\sqrt{16}},
\quad
h'_J(v)=h_J(v)+W_O\operatorname{MHA}\big(q(v),K(v),V(v)\big).
$$

具体设置：embedding 48，3个潜在attention head；head **没有被强行命名为WT/TC/ET**。注意力只跨最多5个专家，不跨整幅3D的所有体素；缺失专家严格屏蔽，Generalist保留。`W_O`是新增1×1×1卷积，零初始化，残差系数固定为1。

这是对老师“不要直接cat上去”的具体回应：**主干根据自身局部状态挑选专家证据，投影后残差注入；不是把专家特征原样拼到主干通道。** 网络中仍有nnUNet原来的encoder-decoder skip concat，这是原主干结构，与新增专家注入不同。

源码直接实例化 `torch.nn.MultiheadAttention`，复用官方 `UNetDecoder` 已初始化的层，单遍解码，不用全局hook、不完整重跑一次decoder。已有logit融合、loss和数据采样不变，便于把收益归因到新增特征路径。

## 3. 为什么仍然有“加”

残差连接的最终形式仍然是 `h + update`，但 `update` 已经过局部QKV选择、缺失屏蔽、多头变换和输出投影。问题不是禁止任何加法，而是避免未经选择的多专家信息直接堆叠或等权相加。

零初始化意味着初始函数与旧模型相同；第一个更新先训练输出投影，之后梯度能进入attention及专家状态。现在即使只对 **joint分支** 计算loss，专家也能通过新特征路径得到梯度。这是原模型没有的直接指导路径。

本轮未同时加入新的质量loss、空间输出beta、LoMix或LLM，避免一次改变多个因素。空间输出路由仍可留作后续独立消融。

## 4. 顶会依据与复用边界

- [Controllable-LPMoE，ICCV2025](https://github.com/CSYSI/Controllable-LPMoE)：参考主干与局部先验的特征交互、残差注入。原论文使用2D deformable interaction，本版没有假装直接复现其CUDA模块。
- [MoME，CVPR2025](https://github.com/konyul/MoME)：参考接收者query选择专家、缺失分支屏蔽。检测object query改为同位置3D decoder query属于本项目适配。
- 实际注意力计算调用官方PyTorch类；解码器复用 `dynamic_network_architectures`。来源、固定commit、许可和公式详见 [REFERENCES.md](/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2/agent_v2/feature_injection/REFERENCES.md)。

## 5. 你可以启动的新训练

在原lightmunet环境、原nnUNet环境变量下，自行选择空闲显卡：

```bash
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistFeatureLocal300
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAgentGeneralistFeatureComm300
```

从头训练300轮，seed及训练协议继承原五专家。epoch索引0–49预热；索引50起启用原融合及新特征注入；索引100起启用原Local/Comm修正。Local和Comm新增参数相同。

旧模型不要作为新类的 `--c` checkpoint。将来若做warm start，应单独报告迁移和总训练预算。本轮保留了原模型及源码，用于“旧Local5/Comm5 vs FeatureLocal5/FeatureComm5”对照。

诊断含空间attention均值/空间标准差、注入更新与主干特征RMS比、模块梯度；原输出路由仍独立记录。`disable_feature_injection=True` 可切断新路径做同权重干预。新类里的 `joint_only` 已含专家注入，不能再称为纯UNet。
