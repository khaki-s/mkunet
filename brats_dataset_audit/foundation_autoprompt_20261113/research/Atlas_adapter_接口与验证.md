# 可选 Atlas 原类后处理：接口和验证

这是一条独立消融：先固定自动提示器及 nnInteractive 候选，再学习每个体素采用原 mask 还是候选。不能把它带来的提升计入“只训练提示器”的效果。代码直接加载作者 `FusionAdapter` 和三个配套函数；与原文不同的是训练采用固定 train320 离线 pairs，不做支持病例配准或测试时自适应。

## Python 接口

```python
get_adapter(img_ch=4, base_ch=16, device="cpu")
make_features(mri, baseline_binary, fm_binary)
# -> image[B,4,D,H,W], fm_soft[B,1,D,H,W], baseline_soft[B,1,D,H,W]

fit_adapter(
    samples_metadata, output,
    epochs=30, device="cuda", patch_size=(64,64,64),
    steps_per_epoch=None, base_ch=16, seed=20261113,
    splits_path="/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json"
)
# -> output/checkpoint_last.pth

fuse_adapter(checkpoint, current, fm, mri, head, device="cuda")
# current/fm: native multilabel maps[D,H,W]
# mri: [4,D,H,W], T1,T1ce,T2,FLAIR
# head: 0/1/2 or "WT"/"TC"/"ET"
# -> {probability[D,H,W], binary[D,H,W], gate[D,H,W], metadata}
```

`gate=1` 保留原 mask，`gate=0` 采用 nnInteractive。head 是区域通道，不是标签值：`ET` 的 head index=2，而 NIfTI 标签值=3。

内部标签必须是 0=BG、1=ED、2=NCR、3=ET。外部 BraTS 标签 4 必须先完成现有转换。调用者负责使用现有统一的层级投影与多类合并方法，不能独立阈值三个头后忽略 ET⊂TC⊂WT。

## 离线 pair 数据

manifest：

```json
{
  "schema": "foundation_adapter_pairs_v1",
  "split": "train",
  "source_manifest": "/absolute/path/train320_manifest.json",
  "cases": [
    {"case_id":"BraTS2021_xxxxx", "file":"pairs/case_round0_action0.npz"}
  ]
}
```

每个 NPZ：

| 字段 | 形状 | 说明 |
|---|---|---|
| mri | 4,D,H,W | 四模态原始体积，保持配准与同一坐标 |
| baseline | D,H,W | 当前原多类 mask |
| proposal | D,H,W | 该次候选经冻结 nnInteractive 后的多类 mask |
| gt | D,H,W | train320 的真值，只训练读取 |
| head | 标量整数 | 0 WT、1 TC、2 ET |

同一患者可以有多次候选。训练按 manifest 记录轮转/抽样；每条记录从分歧/前景附近抽 patch 的概率为 75%，其余位置均匀抽样。没有在 val80/test100 上训练；根据原固定 split 验证 case_id。病例内容与 ID 的对应由生成该 manifest 的已校验导出器负责。

采用作者原 Adam LR=3e-3、原 milestones=[15,25]、原损失。参数包含每个训练过的区域独立模型；如果只提供 ET pairs，推理 WT 会显式拒绝，而不是使用未训练参数。当前版本没有断点续训，输出目录必须是新目录。

## 独立 CLI

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 /database2/chujingyi_env/nninteractive/bin/python \
  /data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_atlas_adapter.py \
  train --pairs /path/to/train_pairs.json --output /path/to/new_adapter_run \
  --epochs 30 --patch-size 64 64 64 --device cuda
```

推理 NPZ 仅含 `mri,baseline,proposal,head`；如存在 `gt/ground_truth/label/labels` 字段立即拒绝。推理不是从训练 pair 文件“忽略GT字段”继续跑，而是使用独立部署输入。

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 /database2/chujingyi_env/nninteractive/bin/python \
  /data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_atlas_adapter.py \
  predict --checkpoint /path/to/new_adapter_run/checkpoint_last.pth \
  --input /path/to/deployment_pair_without_gt.npz \
  --output /path/to/fused_head.npz --device cuda
```

以上 `/path/to` 是独立接口示意；主流程的确切导出命令由总教程提供。推理返回一个区域的概率和二值图，GT 评分在之后的独立 scorer 执行。

## 数学边界与计算

这里由 hard mask 计算有符号距离场 pseudo-probability，然后按原类执行 logit 凸组合。它不是利用真实 nnU-Net softmax 置信度。MRI 在原类中按每个通道的空间最小/最大值规范化。

因为 g∈[0,1]，两源同为前景/背景时输出二值类别不变，所以推理只需在两源分歧的外接 ROI 及过渡带计算 adapter，使用重叠 patch 平均。距离场在完整体积上生成再裁剪，避免先裁剪导致边界距离变化。ROI 之外保留原 mask。对两源共同的漏分，此 adapter 没有纠正能力；需要自动提示阶段先产生包含漏分的新候选。

## 已验证

[验证记录](../verification/atlas_adapter_cpu.json)：

1. pinned 原类/损失加载成功，四模态合成数据执行两轮训练和反向传播。
2. 推理 probability 与 gate 都有限且在 [0,1]。
3. 两源一致的体素保持原二值标签；两输入完全相同时输出保持一致。
4. split=validation 拒绝；把 validation case_id 冒称 train 也拒绝。
5. 推理文件携带 GT 字段拒绝。

这些是代码与隔离协议验证，没有运行真实患者训练，不能当作 Dice 提升证据。

