# Hard200 之后：代码优化方向与实验方向（2026-09-14）

本文基于 `nnUNetTrainer_BraTSHard200` 与 `nnUNetTrainer_BraTSAuditBaseline200` 的实际产物，新增了四项本次现做的诊断，然后据此调整
[四方向文档](/root/nnUNet/documentation/brats2021_four_directions.md) 的优先级。所有新诊断只读现有结果，没有重新训练、没有改动 checkpoint、没有修改任何 trainer 代码。

先说结论：**当前实验设计无法分辨你正在比较的效应量。** 这比"下一个模块选哪个"更紧急。

---

## 一、四项新诊断

诊断脚本都在 [hard200_followup_20260914/](hard200_followup_20260914/)，可复跑。
两组 `debug.json` 的实质差异只有 `class_sampling`；`code_hashes`、`data_hashes` 完全一致，
`batch_size=2`、`oversample_foreground_percent=.33`、`initial_lr=.01`、`num_epochs=200`、
`250/50 iteration`、`DC_and_BCE_loss + MemoryEfficientSoftDiceLoss`、`batch_dice=False` 均相同。
两个 `validation/` 都没有传 `--val_best`，因此都来自 `checkpoint_final`，provenance 一致。

### 1. 噪声底线高于全部待测效应量（最重要）

从训练日志取收敛尾段 50 epoch 的验证 pseudo-Dice 逐 epoch 波动
（[noise_floor.py](hard200_followup_20260914/noise_floor.py)）：

| tail-50 epoch 逐 epoch 波动 | WT sd | TC sd | ET sd | TC 峰谷 |
|---|---:|---:|---:|---:|
| baseline | 0.40 pp | **1.77 pp** | 0.74 pp | 6.86 pp |
| Hard200 | 0.44 pp | **1.71 pp** | 0.79 pp | 6.03 pp |

而 80 例 validation 上你正在比较的全部效应量是 **0.0 ~ 0.4 pp**（NCR +0.004、WT −0.23、TC −0.36、ET −0.22、ED −0.30），
五个区域的配对 bootstrap 区间**全部跨零**。TC 的 epoch 间 sd 约为最大观测差的 5 倍。

pseudo-Dice 每 epoch 只在 50 个 patch（batch 2，共 100 个样本）上算，波动天然大于最终滑窗 case-mean Dice，
所以上表不能直接当作 case-mean Dice 的种子间 sd。但方向明确：**从未有人测过本项目 case-mean Dice 的种子间 sd。**
在拿到这个数之前，任何单种子 A/B 的 ±0.3 pp 都无法解释。

附带一个真实混淆：baseline 尾段仍在漂移（tail 后半 − 前半：TC +0.90 pp、WT +0.34 pp、ET +0.37 pp，约 1.8 SE，属"可能仍在动"而非定论），
Hard200 已平（TC −0.06 pp、WT −0.05 pp）。两次运行并非在同等收敛状态下被比较。

### 2. 阈值/后处理这条路的天花板只有 ~1 pp

两个 run 的 `validation/*.npz` 都存了完整分辨率的 WT/TC/ET sigmoid（训练时 `--npz`）。
nnU-Net 的导出规则是 `regions_class_order=[1,2,3]` 的覆盖级联，因此
**NCR 恰好等于 `{p_TC>t} \ {p_ET>t}`，NCR/ET 边界就是一个阈值。**
于是可以零训练成本扫描（[threshold_sweep.py](hard200_followup_20260914/threshold_sweep.py) →
[threshold_analysis.py](hard200_followup_20260914/threshold_analysis.py) →
[oracle_analysis.py](hard200_followup_20260914/oracle_analysis.py)）。
脚本内置校验：`t=0.50/0.50` 重算的逐例 NCR/ET Dice 与已导出 NIfTI 的值一致（误差 < 2e-3），确认扫的就是 nnU-Net 自己的导出规则。

| 80 例 NCR case-mean Dice | 默认 0.50/0.50 | 全局最优阈值 | 逐例 ORACLE（不可达上界） |
|---|---:|---:|---:|
| baseline | 0.8234 | 0.8266（t_TC .60 / t_ET .40，+0.32 pp） | 0.8339（+1.04 pp） |
| Hard200 | 0.8235 | 0.8256（t_TC .60 / t_ET .50，+0.22 pp） | 0.8345（+1.11 pp） |

**逐例 oracle 是偷看每例 GT 的上界，也只有 +1.04 / +1.11 pp。** 任何阈值策略、自适应阈值、校准、
NCR 相关后处理规则的收益都被这个数字封顶。ET 的 oracle 上界更低（+0.41 / +0.74 pp）。
结论：不要投入 NCR/ET 后处理或阈值搜索。同时这也否掉了一个诱人的解释——
Hard200 并不是"排序变好只是阈值偏了"：在各自最优阈值下 NCR 仍是 0.8266 vs 0.8256（−0.10 pp，CI [−1.23, +0.70]）。

> 注意：阈值是在这同一批 80 例上选的，上表带选择偏差，只用于回答"天花板有多低"，不能当作可报告的成绩。

### 3. NCR 误差是两条机制不同的通道，当前干预打错了通道

区域编码是嵌套的：`NCR = TC \ ET`，`ED = WT \ TC`。所以每个真 NCR 体素的去向可以严格归因
（[channel_split.py](hard200_followup_20260914/channel_split.py)、[failure_taxonomy.py](hard200_followup_20260914/failure_taxonomy.py)）：

- **通道 A（TC 内部劈分错）**：真 NCR → 预测 ET。voxel 留在 TC 里，TC Dice 看不到。
- **通道 B（TC 范围错）**：真 NCR → 预测 ED 或背景。voxel 整个漏出 TC，是 TC 欠分割。

| 汇总真 NCR 质量去向 | → ET | → ED | → bg | 正确 |
|---|---:|---:|---:|---:|
| 80 例 baseline | 7.95% | 11.13% | 0.44% | 80.48% |
| 80 例 Hard200 | 8.36% | 11.53% | 0.40% | 79.72% |
| 100 例 baseline | 8.65% | 3.78% | 1.25% | 86.32% |
| 100 例 Hard200 | **11.11%** | 3.77% | 1.28% | 83.84% |

**Hard200 只恶化了通道 A（100 例 +2.46 pp），对通道 B 完全没有影响（3.78% → 3.77%）。**
这与 recall/precision 分解一致，且两个队列同向：

| | NCR recall | NCR precision | ET recall | ET precision |
|---|---:|---:|---:|---:|
| 80 例 baseline → Hard200 | 0.8048 → 0.7972 | 0.9512 → 0.9534 | 0.9310 → 0.9358 | 0.9187 → 0.9122 |
| 100 例 baseline → Hard200 | 0.8632 → 0.8384 | 0.9226 → **0.9506** | 0.9258 → 0.9338 | 0.9105 → 0.8995 |

即**"多给 NCR 中心"让模型对 NCR 更保守、对 ET 更激进**，与意图相反。
而且 NCR 预测/真值体积比在**两个队列的每一个体积分层里都下降**（唯一稳健的方向性信号，
见 [stratify.py](hard200_followup_20260914/stratify.py)）。

通道 B 是 TC 问题，有直接证据：`corr(NCR Dice, TC Dice) = +0.49 / +0.62`，
`corr(误差漏出 TC 的比例, TC Dice) = −0.53 / −0.49`。按 TC Dice 分组：

| baseline 分组 | n（80 / 100 例） | 平均 NCR Dice | NCR 误差中漏出 TC 的比例 |
|---|---:|---:|---:|
| TC Dice < 0.85 | 3 / 10 | 0.4964 / 0.3148 | 63.7% / 63.9% |
| TC Dice ≥ 0.85 | 68 / 75 | 0.8601 / 0.8278 | 12.6% / 16.3% |

### 4. 可回收的 Dice 质量几乎全在尾部少数病例，且分成两种可识别形态

80 例里只有 9 例 NCR Dice < 0.5。**把这 9 例提到队列中位数 0.932，队列均值 0.8234 → 0.9105（+8.71 pp）**，
是阈值 oracle 上界的 8 倍。按 NCR/TC 体积比分层，两种形态分得很干净：

| baseline 分层（NCR/TC 体积比） | n（80 例） | 平均 NCR Dice | n<0.5 | 真 NCR→ET | 真 NCR→ED |
|---|---:|---:|---:|---:|---:|
| ≤ 0.05（ET 核内薄壳/残迹） | 6 | **0.2361** | 5 | 45.7% | 9.8% |
| 0.05 – 0.35 | 40 | 0.8654 | 2 | 8.5% | 0.5% |
| > 0.35（NCR 主导核） | 34 | 0.8777 | 2 | 7.7% | 15.1% |

- **形态 I：薄壳**（NCR/TC ≤ 0.05，如 `00628` 217 vox、`00373` 103 vox、`00340` 275 vox）。
  一两百个体素散在大 ET 核里，Dice 对几个体素极度敏感。这是通道 A，且逐例 oracle 阈值也救不动（`00628` oracle 仅 0.045）。
- **形态 II：TC 范围灾难**。`BraTS2021_00134` 真 NCR 97,830 vox（占 TC 的 89%），
  **95% 被判成 ED**，NCR Dice 0.055，同例 TC Dice 0.205。这不是边界误差，是整块坏死核被读成水肿。
  100 例里 `00085`（52% → ED）、`00588`（50% → ED，47% → bg）同型。

这重新界定了问题：**四方向文档把 NCR 当成"稀有类采样不足"，但数据显示它是"两条通道 + 尾部少数灾难病例"，
而通道 B / 形态 II 的杠杆是 TC，不是 NCR 专属损失。**

---

## 二、代码优化方向

### C1（先修，否则 H0L 大概率复现这次的方向性错误）损失里两处会压低 NCR 的实现

[blocks.py:22-31](/root/nnUNet/nnunetv2/utilities/brats2021_audit/blocks.py#L22-L31) 的 `regions_to_exclusive`：

```python
et = p[:, 2:3]
tc = torch.maximum(p[:, 1:2], et)      # NCR 通道 = tc - et
```

NCR 通道等于 `max(p_TC, p_ET) − p_ET`。在 `p_ET ≥ p_TC` 的体素上它恒为 0，
且 **`∂NCR/∂p_TC = 0`**。也就是说 `L_exclusive` 的 NCR 项**恰好在 NCR/ET 混淆发生的地方没有梯度**——
正是通道 A 的误差所在。目前唯一的反向压力是权重 0.05 的 `relu(p_ET − p_TC)` 一致性项。

同文件 [blocks.py:56](/root/nnUNet/nnunetv2/utilities/brats2021_audit/blocks.py#L56)：

```python
exclusive = torch.where(size > 0, dice_loss, q.mean(axes)).mean()
```

真 NCR 为空的 patch 走 `q.mean()`，这是一个**纯 NCR 假阳性抑制项**，单向把 NCR 概率往 0 压。
诊断 3 已证明 NCR 在每个体积分层都被**低估**（体积比 0.88–0.93）。在已经低估的类上再加单向 FP 抑制，方向是反的。

建议：
1. 换掉 `max` 闭包，或给一致性项 warmup 并提高权重，让 NCR/ET 边界体素有梯度。
   更彻底的做法是把输出头改成**累积 logit 参数化**（背景 ⊂ WT ⊂ TC ⊂ ET 单调），
   使 `ET ⊆ TC ⊆ WT` 成为结构约束而非事后惩罚——但这会改变主干输出语义，属于独立实验，不要和 H0L 混跑。
2. NCR 的空类项权重与非空 Dice 项分开设置（或对 NCR 用偏 recall 的 Tversky，β > α）。
3. 先加一行诊断：每 epoch 记录增强后各类为空的 patch 比例，以及各类体素占比。
   四方向文档只验证了**增强前**中心提议比例符合 .5/.25/.125/.125，增强后的实际类别暴露量仍是未知量。

### C2 采样器的隐式状态耦合

[sampling.py:125-143](/root/nnUNet/nnunetv2/utilities/brats2021_audit/sampling.py#L125-L143) 用
`self.sample_index` 在 `_oversample_last_XX_percent` / `_probabilistic_oversampling` 里写、在 `get_bbox` 里读。
这依赖父类 `generate_train_batch` 先调 `get_do_oversample(j)` 再调 `get_bbox(...)`。
当前 nnU-Net 版本确实是这个顺序（已核对 [data_loader.py](/root/nnUNet/nnunetv2/training/dataloading/data_loader.py)），所以现在是对的。
但一旦 upstream 调换顺序或缓存 `force_fg`，会**静默**取错类别中心而不报错。
建议把类别决策放进 `get_indices` 返回的显式结构，或在 `get_bbox` 里断言 `sample_index` 与当前 j 一致。

顺带：`_coordinates` 用 `@lru_cache` 装饰实例方法，会把 `self` 留在类级缓存里。当前每 worker 进程 32 例 ≈ 15 MB，不影响结果，但属于该清理的引用泄漏。

### C3 Hard200 配方混淆了两个变量（沿用文档已有结论）

`P = .5 P_stock + .25 P_NCR + .125 P_ED + .125 P_ET` 同时改了两件事：抬高 NCR 提议，
并把总前景中心提议率从 baseline 实际的 50%（batch 2 + `oversample=.33` 的离散规则 = 一随机一前景）抬到期望 75%。
诊断 3 显示受损的是 NCR/ET 劈分而非 TC 范围，这**与"随机/背景 patch 变少导致边界校准变差"一致，也与"NCR 中心本身有害"一致**，现有数据分不开。
文档已提出的温和配方 `P = .5 P_random + .4 P_stock_fg + .1 P_NCR`（总前景率仍 50%）是正确的隔离方式。

### C4 `run_experiment.sh` 的两个运维风险

[run_experiment.sh](/root/nnUNet/scripts/brats2021_audit/run_experiment.sh) 结尾：

```bash
set +e
nnUNetv2_train 137 3d_fullres 0 --npz -tr "$trainer" "$@"
train_status=$?
/usr/bin/shutdown -h now
```

- **无论成功失败都关机。** 训练第 3 分钟就崩的话，机器照样关掉，现场和报错都要等下次开机才看到。建议 `shutdown` 只在 `train_status -eq 0` 时执行，或至少先把日志尾部落盘。
- **磁盘余量已经是硬约束。** `/root/autodl-tmp` 只剩 **8.9 GB（已用 83%）**，而每个 run 写
  2 × 235 MB checkpoint + `validation/` 的 1.5 GB npz ≈ 2 GB。**大约只够再跑 4 个 run。**
  写满会让 `shutdown` 抹掉现场。建议开跑前加一条余量检查，并在评估完成后清掉 `validation/*.npz`
  （但注意：npz 就是诊断 2 能零成本做出来的原因，删之前先把要扫的指标扫完）。

### C5 评估脚本按诊断结果补三项

[evaluate.py](/root/nnUNet/nnunetv2/utilities/brats2021_audit/evaluate.py) 目前报 Dice / 体积 / NCR→ED、NCR→ET / 配对区间。缺三项，都是本次诊断证明有判别力的：

1. **逐类 recall 与 precision 分开报。** 诊断 3 里 NCR 均值没动，但 recall −0.76 pp / precision +0.22 pp 同向出现在两个队列——均值把它藏掉了。
2. **按 NCR/TC 体积比分层**（≤0.05 / 0.05–0.35 / >0.35），而不只按 NCR 绝对体积。诊断 4 里前者把形态 I 干净地分了出来，后者在两个队列上结论相反。
3. **通道 A / 通道 B 分解**（真 NCR 误差里留在 TC 内 vs 漏出 TC 的比例），以及每例 TC Dice。这是判断某个改动打中哪条通道的唯一直接读数。

### C6 100 例 predictions 的 provenance 缺口

`baseline/predictions/predict_from_raw_data_args.json` 记录的输出目录是 `.../predictions_2d_test`，
但文件实际在 `.../predictions/`；Hard200 的记录是 `.../predictions`。两者都没有记录 `-chk`。
所以**无法从产物确认 100 例是不是用同一种 checkpoint 推出来的**（内容本身经过 ID/shape/affine 配对校验，是一致的；只是记录对不上）。
相比之下 80 例 `validation/` 由训练循环内部生成、两边都是 `checkpoint_final`，provenance 可查。
**后续一律以 80 例 validation 作为选择依据**；重跑 100 例时显式传 `-chk` 并保留 args JSON。

---

## 三、实验方向（按"先能测出来"排序）

### E-1｜先测噪声底线，这是解锁其余全部实验的前提（最高优先）

不测出种子间 sd，接下来每一个 run 都无法判读。两个选项：

**E-1a 便宜的方差探针（约 20 分钟，0 次训练）。** 现有两个 run 各有 `checkpoint_best` 与 `checkpoint_final`
（baseline 相差 4 分钟 / 约 4 epoch，Hard200 相差 22 分钟 / 约 19 epoch）。对 4 个 checkpoint 各跑一次 80 例推理并过同一评估脚本。
同一 run 内 best 与 final 的差就是"同一训练轨迹上几个 epoch 的抖动"，给出 sd 的下界。
若这个下界已经接近 0.3 pp，那么 Hard200 的全部结论立即降级为"未测出差异"，不必再补种子。

```bash
# 显式指定 checkpoint，不要覆盖已有 validation/
nnUNetv2_train 137 3d_fullres 0 -tr nnUNetTrainer_BraTSAuditBaseline200 --val --val_best --npz
```

> ⚠️ nnU-Net 的 `--val_best` 会写进**同一个** `validation/` 目录且不作区分。执行前先把现有
> `validation/` 改名备份，否则会覆盖掉诊断 2 依赖的 npz。

**E-1b 正式的 3 种子 E0（约 11.4 小时，3 次训练）。** 文档第 3 条已经建议"预先固定 0/1/2 三个种子，各种子重跑 E0"，但尚未执行。
`BRATS_AUDIT_SEED` 已就绪，用不同 `nnUNet_results` 根目录隔离。产出即"case-mean Dice 的种子间 sd"，
之后所有候选都以此判读。单 epoch 约 68 s，200 epoch ≈ 3.8 h。注意 C4 的磁盘余量。

**先跑 E-1a，再决定 E-1b 的规模。** 若 sd 大到 ±0.5 pp，则文档第 5 条"NCR +2 pp"的门槛是可测的，
但"ED/ET/WT 下降不超过 0.5 pp"这半条判据在单种子下不可测，必须改成多种子或放宽。

### E0｜把 H0L 改成打通道 A，而不是现在的写法

`nnUNetTrainer_BraTSExclusiveLoss200` 恢复 baseline 采样、只改损失，隔离性是对的，仍应是第一个新训练。
但按 C1，**先修那两处再跑**，否则它的 NCR 空类 FP 抑制项与本次已诊断出的 NCR 低估同向，很可能重现这次的方向性错误。
改动后的最小主张：在**预测 TC 内部**监督 NCR/ET 劈分（条件交叉熵，只在 `p_TC > τ` 的体素上算），
这样既避开空类 FP 陷阱，又正好落在通道 A。判据用 C5 的三项，而不是 NCR 均值。

```bash
bash /root/nnUNet/scripts/brats2021_audit/run_experiment.sh loss
```

### E1｜温和 NCR 采样消融（仅在 E-1 显示可测之后）

实现 C3 的 `P = .5 P_random + .4 P_stock_fg + .1 P_NCR`，总前景率锁定 50%。
它同时也是"随机/背景 patch 变少是否为真因"的对照：若温和配方不再恶化通道 A，说明祸首是前景率而非 NCR 中心。
主看 NCR recall、体积比、通道 A/B 分解。

### E2｜新方向：直接打 TC 范围（通道 B / 形态 II）

这是本次诊断新增的、四方向文档里没有的方向，而它对应的是**可回收质量最大的那批病例**（诊断 4 的 +8.71 pp）。
通道 B 是 TC 欠分割，而 TC 是有监督的区域头——杠杆比 NCR 专属损失直接得多。候选（各自独立跑）：

- TC 的 boundary-weighted 或偏 recall 的 Tversky 项，只动 TC 通道。
- 针对形态 II 的模态证据检查：`00134` 把 89% 的核判成 ED，先看该例 T1ce/FLAIR 的强度分布，
  判断是"模态证据本身矛盾"还是"模型没用上 T1ce"。**这一步会决定 M1 模态门控值不值得跑**——
  如果形态 II 的病例确实存在模态证据被忽略，M1 才有机制依据；否则 M1 缺少针对本项目误差的动机。

### E3｜暂缓 gate / moe / frequency / mamba

理由不是模块不好，而是三条：
（1）在 E-1 给出 sd 之前，它们的结果同样读不出来；
（2）诊断 4 显示剩余损失集中在少数尾部病例的 TC 范围失败，而这四个模块都是全局表示改动，与该误差形态没有直接对应；
（3）文档自己已注明 MoE 的三个类别 query 槽只有间接监督，"ED/NCR/ET 专家"不保证成立，需要分层空间权重 + 屏蔽专家消融才能解释。
`moe_uniform` / `moe_no_prior` 这对对照的设计是对的，但排在 E2 之后。

F1 另有一条硬约束：preflight 记录它的峰值 allocated 显存 7.75 GB（对比 E0 5.15 GB），是四个模块里最高的。

### E4｜病例级分诊（研究性，尚无验证）

形态 II 在推理时可能是可识别的（TC 置信度低、`p_TC` 与 `p_WT` 大面积不一致）。
如果能用**不偷看 GT** 的规则把这批病例挑出来，再做第二阶段精修，比全局改架构更贴合诊断。
但"该规则存在且有效"目前**完全未验证**，只作为 E2 之后的备选，不要现在实现。

---

## 四、需要修正的判据

1. **主判据换成 80 例 validation 的 NCR recall / precision / 通道 A-B 分解 + 逐例 TC Dice**，NCR 均值只作参考。
   本次 NCR 均值 +0.004 pp 完全掩盖了两个队列同向的 recall↓/precision↑。
2. **每个数都要带种子间 sd。** 在 E-1 之前不要宣布任何候选"通过"或"退化"。
3. **放弃阈值/后处理方向**（诊断 2，oracle 上界 ~1 pp）。
4. **100 例继续冻结。** 除 provenance 缺口外，它与 80 例在若干指标上方向相反
   （背景→ED 在 80 例 +227 vox、100 例 −338 vox；NCR/TC ≤ 0.05 分层在 80 例 +2.75 pp、100 例 −5.98 pp）。
   两队列难度不同（NCR 均值 0.823 vs 0.733），不能互相替代。

## 五、本文未验证的部分

- 上述 sd 来自训练日志的 pseudo-Dice（每 epoch 50 patch），**不是** case-mean Dice 的种子间 sd。E-1 才能给出后者。
- 通道 A/B 的**归因**是严格的（区域嵌套的代数结果）；但"Hard200 为什么只恶化通道 A"仍是假设，
  已排除的是"只是阈值偏移"（诊断 2）和"训练先验抬高导致多预测 NCR"（观测到的是少预测）。
- C1 的两处是代码事实（`∂NCR/∂p_TC = 0` 可由 `max` 直接读出；空类项就是 `q.mean`），
  但"修好后 NCR 会改善"未经训练验证。
- 形态 II 的成因未查（未看任何 MRI 强度），E2 第二条就是去查它。
- 阈值扫描与 oracle 上界在选阈值的同一批 80 例上算，带选择偏差，只用于判断天花板。
