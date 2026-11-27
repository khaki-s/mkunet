**BraTS2021：seed 设置与 nnU-Net 初始化一致性说明**

核对日期：2026-09-18。本文依据当前本地代码与已有检查结果编写，本次仅新增说明文档，不修改代码或启动训练。

**结论：当前代码已经固定 seed，不需要再到 config 中添加设置。**

当前公共 trainer 从环境变量 `BRATS_AUDIT_SEED` 读取种子；未设置时默认是 `0`。为了让每次实验的设置清晰可见，建议启动时显式写 `BRATS_AUDIT_SEED=0`。这是使用已有配置入口，不需要修改 Python、nnUNetPlans.json 或 SimMLM 的 config。

**实际生效的配置在哪里？**

[trainer.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/trainer.py) 中已有：

```python
self.audit_seed = int(os.environ.get('BRATS_AUDIT_SEED', '0'))
```

该值在创建 trainer 时读取；随后 `initialize()` 会先调用 `seed_experiment(self.audit_seed)`，再调用父类初始化网络。

[reproducibility.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/reproducibility.py) 中已有：

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
```

因此，当前真正控制网络初始化的入口是 `BRATS_AUDIT_SEED`，不是一个尚未使用的 config 字段。只在某份 JSON 或 SimMLM config 中写入 `seed=0`，如果 trainer 没有读取它，就不会产生作用。

目前只是复用 SimMLM 的 UNet 类，没有运行其原始训练 pipeline，也没有从其训练 config 读取种子。无需去修改参考代码的 config。

**为什么添加模块以后，原 nnU-Net 主干仍能相同初始化？**

仅设置相同数字还不够，随机数的使用顺序也必须一致。例如，同一个 seed 下，如果某个版本先初始化专家，另一个版本直接初始化主干，主干使用的随机数位置就可能不同。

当前实现的顺序是：

1. 设置共同 seed。
2. 按 nnU-Net 原始流程构造并初始化联合主干。
3. 在 `torch.random.fork_rng(devices=[])` 上下文内构造新增模块。
4. 离开上下文时恢复 CPU torch 随机状态，新增模块的初始化不改变外部后续随机流。

网络参数在构造阶段先在 CPU 上初始化，再由 trainer 放到训练设备；这里的 CPU RNG 隔离对应这一构造流程，不表示训练改为 CPU 模式。

相关实现见 [network.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/network.py) 和 [semantic_network.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/semantic_network.py)。

| 当前对照 | 同一 plans、seed 下的关系 |
|---|---|
| `nnUNetTrainer_BraTSAuditBaseline300` 与 `nnUNetTrainer_BraTSExclusiveLoss300` | 原主干初始权重一致；损失定义不同 |
| 上述两者与 `nnUNetTrainer_BraTSSemanticMoELoss300` | 原主干初始权重一致；后者增加专家和融合模块 |
| 学习路由版与 `nnUNetTrainer_BraTSSemanticMoEUniformLoss300` | 原主干、对应模态专家和 router 的初始参数一致；均匀版 router 冻结并使用固定权重 |

这里的“专家初始化一致”，指学习路由版的 T1 专家与均匀版的 T1 专家一致，T1ce、T2、FLAIR 依次对应。**不是要求同一个模型里的四个专家彼此拥有完全相同的初始参数。** 当前四个专家按固定顺序独立初始化，两种消融版本使用同一顺序。

初始化相同也不意味着后续权重始终相同：ExclusiveLoss、辅助监督和学习路由会改变梯度，这是消融实验要观察的差异。固定 seed 用于控制随机因素，不保证新增模块一定提高 Dice。

**启动时具体需要做什么？**

使用已有 [run_experiment.sh](/root/nnUNet/scripts/brats2021_audit/run_experiment.sh)，无需额外修改 config。脚本已经包含：

```bash
export BRATS_AUDIT_SEED="${BRATS_AUDIT_SEED:-0}"
export PYTHONHASHSEED="$BRATS_AUDIT_SEED"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

注意：如果当前终端先前设置了 `BRATS_AUDIT_SEED=42`，脚本会沿用 42，不会自动覆盖成 0。因此建议明确写出实验种子。例如：

```bash
BRATS_AUDIT_SEED=0 bash /root/nnUNet/scripts/brats2021_audit/run_experiment.sh semantic_moe_loss
```

这是实际训练命令示例；脚本沿用你原来的训练结束关机流程。本文没有执行它。

其他对照也显式使用 `BRATS_AUDIT_SEED=0`，只替换模式名：

| 实验 | 脚本模式名 |
|---|---|
| Baseline300 | `baseline` |
| 有效的 ExclusiveLoss300 | `loss` |
| 语义 MoE 学习路由 | `semantic_moe_loss` |
| 语义 MoE 均匀对照 | `semantic_moe_uniform_loss` |

如果绕过脚本，直接调用 `nnUNetv2_train`，可在当前终端、启动 Python 进程之前设置：

```bash
export BRATS_AUDIT_SEED=0
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export nnUNet_compile=False
```

这不会自动启动训练。三个变量的职责不同：`BRATS_AUDIT_SEED` 是当前 trainer 读取的实验种子；`PYTHONHASHSEED` 控制 Python 的哈希随机化，单独设置它不能固定 torch 参数；`CUBLAS_WORKSPACE_CONFIG` 配合 CUDA 确定性运算，不负责生成初始权重。

**如何确认初始化确实相同？**

每个实验的训练日志包含 `BACKBONE_INITIALIZATION`，其中记录：

```text
seed
sha256.encoder
sha256.decoder
deterministic_algorithms
```

比较四个新实验的 seed 和两个主干 SHA256 即可。记录也保存在各自 fold 目录的 `audit_experiment.json` 中；语义 MoE 的 `semantic_experiment.json` 另有 `expert_initial_sha256`，可逐个对比两版的对应专家。

**不要比较整个 checkpoint 文件的哈希来判断主干初始化。** 两版网络包含的状态、训练后的参数、优化器和日志都可能不同；应比较初始化时记录的主干权重哈希。

已有 [brats2021_semantic_checks.json](/root/nnUNet/documentation/brats2021_semantic_checks.json) 记录了实际 Dataset137 plans、seed=0 下的检查。四个 trainer 的主干哈希相同：

```text
encoder: f8814d7d64cc1282c4a0e6c2c8a6c85b4abc4ad8ef8eba0b7db9046a1afe7ae0
decoder: 36efd30bb863958a6646ce114d2aa16053102f6e7e6b744c09df7238fdf93c6f
```

这些是该次检查环境与 plans 下的参考值。最直接的核验仍是比较你实际新启动的几个实验彼此的记录。

**数据采样和增强也已经控制了吗？**

当前公共 trainer 还采用按逻辑 batch 编号派生种子的策略：

```text
batch seed = SeedSequence(实验 seed, train/val 流编号, 逻辑 batch 编号)
```

每个 batch 分别设置 Python、NumPy 和 CPU torch RNG；多进程增强器按固定顺序返回 batch。这样添加模块或改变前向耗时，不会仅因工作进程完成顺序不同而改变训练 batch 顺序。

已有检查确认：ExclusiveLoss300 与两版语义 MoE 的首个真实增强训练 batch，在图像、所有深监督标签和病例编号上完全一致。这是实际抽样验证，不等于已经逐一检查未来 300 轮的每个 batch。

完整实验比较仍要使用相同数据、fold、plans、patch、batch size 和训练迭代数。当前任务以同设置的 ExclusiveLoss300 作为模块增益的直接参照即可；这里不要求你额外开展多 seed 方差实验。

**断点恢复与旧结果怎么理解？**

从头训练时，seed 决定随机初始化。使用 `--c` 继续训练时，网络和优化器由 checkpoint 恢复，真正的起点是已经训练过的参数，不是重新抽取初始权重。

两版语义 MoE 的恢复逻辑会检查保存的初始化 seed 与当前 `BRATS_AUDIT_SEED` 是否相同；继续 seed=0 的实验时仍使用 seed=0。数据流按保存的 `current_epoch × iterations_per_epoch` 恢复 epoch 边界的逻辑偏移。

恢复日志中也可能出现 `BACKBONE_INITIALIZATION`：它记录的是临时构造网络后、加载 checkpoint 前的随机初值，不能据此判断恢复后的实际权重与另一个实验相同。

旧的已完成实验或已经启动的训练进程，不会因为现在设置一个环境变量就追溯变成相同的采样/增强序列。上述控制针对使用当前代码启动的实验。不同 GPU、PyTorch/CUDA 版本等环境变化，也不应仅凭 seed 相同就承诺训练结果位级一致。

已有检查涵盖初始化、合成梯度、恢复和真实增强 batch；完整 patch 的 CUDA/AMP/显存检查尚未执行。这不影响已验证的主干初始权重一致性，但不能将其表述为完整 GPU 训练复现已经验证。

**你现在采用的设置**

保持当前代码和 config，后续 Baseline300、ExclusiveLoss300、学习路由 MoE300、均匀 MoE300 均在启动命令显式使用 `BRATS_AUDIT_SEED=0`。首次启动后核对 `BACKBONE_INITIALIZATION` 的两个主干哈希，即可确认本次消融的初始主干一致。
