> 当前执行请优先使用 [05 原生192训练与多卡命令](05_原生192_Atlas训练与多卡命令.md)。本方法保持 nnInteractive 原生192³；验证主要目标按用户要求更新为 WT 平均 Dice 提升。

# Atlas式 dense 自动后处理：完整可执行实验

日期：2026-11-13。固定原有 320 train / 80 val / 100 test。**这条实验首先回答“冻结 nnInteractive 的 dense 候选与当前强 nnU-Net mask 是否可以学到有用的选择性融合”**。它不使用之前从头训练的小自动点网络，不需要测试病例 GT，也不要求人工点框。默认不使用 SAM3；先检验已有医学基础模型的互补性。

它属于自动 dense-mask prompt 精修，不能称为“自动点框提示效果”，也没有 0/1/3/5 点预算。对一例最多执行三个 nnInteractive mask-prompt 调用（WT、TC、ET各一次；空的初始头保持为空）。代码不会凭空发现完全缺失的类别。

## 1. 与论文怎样对应

- 直接调用 AtlasSegFM Step2 同样的 `nnInteractiveInferenceSession.add_initial_seg_interaction(current_binary_mask, run_prediction=True)`。
- 当前 nnU-Net mask 代替原文的配准 atlas mask，这是任务适配，未实现跨病例配准。
- 冻结 nnInteractive；WT 看 FLAIR，TC/ET 看 T1ce。随后作者原 `FusionAdapter(img_ch=4)` 读取全部四模态MRI和两份预测，选择哪里保留原mask、哪里采用候选。
- 直接加载作者的 FusionAdapter、SDF soft mask、oracle gate 目标与损失，不重新创造替代架构。
- 训练使用 train320 离线 pairs；原文 one-shot support/cycle 的测试时适应没有复现。公开 demo 的 query-GT 依赖已隔离。

[源码/论文差异核验](research/AtlasSegFM_ReSAM_源码核验.md)。[固定train4实测](verification/Atlas候选固定train4实测.md)显示自动点仍未获得ET正收益；但[两源逐体素oracle诊断](verification/probe_atlas_train4/两源融合Oracle诊断_仅train4.md)显示dense候选有部分互补信息。oracle不是可部署成绩，以下真实训练能否利用它仍须val80验证。

## 2. 输入、输出与训练边界

```text
train320 MRI + 当前 nnU-Net mask
  → 冻结 nnInteractive，逐头自动 dense 候选（此处不读GT）
  → 候选全部固定后加载 train GT，保存离线pairs
  → 用原Atlas损失训练三个区域的FusionAdapter

val80 / test100 MRI + 当前 nnU-Net mask（无GT部署manifest）
  → 同一个冻结nnInteractive
  → 已训练FusionAdapter
  → 三头概率层级投影
  → final.nii.gz
  → 单独score命令才读取GT
```

每个 adapter 的 gate=1 表示原mask，gate=0 表示nnInteractive。没有“GT不好就撤回”的推理步骤。两源都错的体素无法靠二源凸logit融合纠正。

独立融合后先令 `TC=max(TC,ET)`、`WT=max(WT,TC)`，再以 0.5 阈值还原 BG/ED/NCR/ET。这样保证 ET⊂TC⊂WT，联合结果可能低于分别计算的单头oracle上限。

## 3. 一次设置路径

以下命令逐条执行。GPU编号1是示例，运行前选空闲卡；进程内部统一使用 `cuda:0`。不需要重新下载权重。

```bash
export BRATS_ATLAS_ROOT=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113
export BRATS_ATLAS_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
export BRATS_ATLAS_CLI=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_atlas.py
export BRATS_ATLAS_GPU=1
```

查看本次独立入口：

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" --help
```

## 4. 可选：先用四个训练病例检查导出

此命令不是完整训练结果，仅检查真实病例导出和磁盘占用。与正式目录分开。

```bash
env CUDA_VISIBLE_DEVICES="$BRATS_ATLAS_GPU" PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" collect \
  --manifest "$BRATS_ATLAS_ROOT/manifests/train320.json" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/pilot_train4_pairs" \
  --limit-cases 4 --device cuda:0
```

当前pairs为每个区域一个NPZ，包含完整四模态MRI，因此会重复储存MRI。先看4例目录的大小，再估算正式320例所需磁盘空间。所有候选只由图像和现有mask产生，GT只供后续监督标签。

## 5. 正式收集 train320 dense pairs

```bash
env CUDA_VISIBLE_DEVICES="$BRATS_ATLAS_GPU" PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" collect \
  --manifest "$BRATS_ATLAS_ROOT/manifests/train320.json" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/train320_pairs" \
  --device cuda:0
```

输出 `adapter_pairs.json` 与 `collection.json`；每病例保存三个dense候选和三个训练NPZ。重复相同命令会校验已完成病例的文件哈希，接着运行未完成病例。模型、源码、输入或参数改变必须换输出目录。不要同时启动两个进程写同一个输出目录。

每例重新创建并释放nnInteractive session，减少跨病例隐藏状态与GPU缓存累积；代价是加载耗时会计入每例总时间。

## 6. 只训练 FusionAdapter

```bash
env CUDA_VISIBLE_DEVICES="$BRATS_ATLAS_GPU" PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" train \
  --pairs "$BRATS_ATLAS_ROOT/atlas_dense/train320_pairs/adapter_pairs.json" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/adapter_train320_v1" \
  --epochs 30 --patch-size 64 64 64 --device cuda:0
```

这里没有更新原nnU-Net或nnInteractive，只有三个小的Atlas原类gate模型。沿用源码 Adam lr=3e-3、milestones=[15,25] 和原损失；patch采样是本工程适配。每个区域每轮遍历其训练pairs。当前训练命令不支持优化器断点续训，训练输出目录必须不存在；中断后请换新的输出目录。

输出：

- `checkpoint_last.pth`：三个区域adapter及训练来源/源码/nnInteractive权重绑定。
- `metadata.json`：训练病例、所有pair哈希、配置。
- `losses.json`：各头训练损失。

## 7. val80 无GT推理，然后单独评分

推理只接收 `.deployment.json`，其中没有GT路径。这里不训练任何参数。

```bash
env CUDA_VISIBLE_DEVICES="$BRATS_ATLAS_GPU" PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" predict \
  --manifest "$BRATS_ATLAS_ROOT/manifests/val80.deployment.json" \
  --checkpoint "$BRATS_ATLAS_ROOT/atlas_dense/adapter_train320_v1/checkpoint_last.pth" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/val80_v1" \
  --device cuda:0
```

每病例输出 `baseline.nii.gz`、`final.nii.gz`、三个 `dense_HEAD.nii.gz`；总清单为 `predictions.json`，包含实际nnInteractive调用次数、变化体素和耗时。重复同命令可校验后继续未完成病例。

评分是CPU读取已保存结果，才读取val GT：

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" score \
  --predictions "$BRATS_ATLAS_ROOT/atlas_dense/val80_v1/predictions.json" \
  --manifest "$BRATS_ATLAS_ROOT/manifests/val80.json" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/val80_v1_scores"
```

查看：

- `score.json`：WT/TC/ET/ED/NCR的均值、平均变化、改善/退步病例比例、耗时。
- `per_case_readable_percent.csv`：百分数与百分点保留三位小数的宽表。
- `per_case.csv`：三位小数长表及both-empty标记；JSON的`per_case`保留原始精度。

主表保留与现有指标一致的口径：两者均空Dice为None，平均值/变化只用前后Dice均非None的配对病例，明确报告有效样本数。另报告both-empty按1处理的全病例变化作为保守辅助指标，并单独统计GT为空时新增的FP体素/病例；不让这些幻觉被主表排除后掩盖。报告仅为自动dense后处理一次，不能与一个点或一个框直接当同等信息量比较。

## 8. 验证通过后冻结协议，才评价 test100

当前准入条件：完整 val80，WT 主表平均 Dice 正提升（容差 1e-6 pp）；TC/ET 提升为进一步目标，ED/NCR 和空区域 FP 继续报告，不再作为默认否决条件。需要三主区域均提升时使用 `--criterion all-three`。该条件是用户本次指定的评价目标，不是论文保证。

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" lock \
  --score "$BRATS_ATLAS_ROOT/atlas_dense/val80_v1_scores/score.json" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/val80_passed_lock.json" --criterion wt-primary
```

若条件未满足，命令明确失败，不会创建test通行锁。先分析val或完善训练，再固定新的独立方案；不要根据test重新调阈值。

仅在上述命令成功后执行：

```bash
env CUDA_VISIBLE_DEVICES="$BRATS_ATLAS_GPU" PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" predict \
  --manifest "$BRATS_ATLAS_ROOT/manifests/test100.deployment.json" \
  --checkpoint "$BRATS_ATLAS_ROOT/atlas_dense/adapter_train320_v1/checkpoint_last.pth" \
  --validation-lock "$BRATS_ATLAS_ROOT/atlas_dense/val80_passed_lock.json" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/test100_v1" \
  --device cuda:0
```

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 \
  "$BRATS_ATLAS_PY" "$BRATS_ATLAS_CLI" score \
  --predictions "$BRATS_ATLAS_ROOT/atlas_dense/test100_v1/predictions.json" \
  --manifest "$BRATS_ATLAS_ROOT/manifests/test100.json" \
  --output "$BRATS_ATLAS_ROOT/atlas_dense/test100_v1_scores"
```

test预测会检查与val锁绑定的checkpoint、基础模型权重、初始nnU-Net checkpoint、源码和协议，变化后拒绝沿用旧锁。没有使用GT决定是否保留某个test病例的修正。

## 9. 本次已经验证到哪里

[CPU集成记录](verification/atlas_cohort_cpu.json)中使用合成3D病例、假的冻结基础模型接口、真实上游FusionAdapter，走通 collect→train→predict→score→lock；同时验证哈希续跑、GT部署输入拒绝、val不能成为train、不完整val80不能解锁、无锁不能test、文件篡改拒绝以及每病例session释放。

合成测试中的提升只是流程验证，不能作为模型性能结果。固定train4真实GPU候选与oracle诊断已经完成；**尚未正式训练320例的adapter，尚未运行本方案val80或test100。**

复测CPU集成：

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 "$BRATS_ATLAS_PY" \
  /data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/test_foundation_atlas.py
```

