# val80 / test100 初始预测和数据核查（2026-11-05）

本次仅核查已有数据、清单、NIfTI文件头和既有评价记录；没有运行患者推理、训练或环境安装。运行命令由用户自行执行。

## 1. 已有完整 val80 初始预测，可用于快速可行性试验

自动模型：`nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300`。

| 用途 | 实际位置 |
|---|---|
| authoritative fold0 split | `/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json` |
| val80 影像清单 | `/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/manifests/val80_full.json` |
| val80 MRI | `/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/imagesTr` |
| val80 GT | `/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTr` |
| val80 现有全模态预测 | `/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/validation_15m/predictions/mask_15` |
| test100 MRI / GT | 同一raw根目录下 `imagesTs` / `labelsTs` |
| test100 影像清单 | `/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/manifests/test100_full.json` |
| test100 现有全模态预测 | 同一模型fold0下 `test100_15_modalities/predictions/mask_15` |

`imagesTr`/`labelsTr`总共有400例，包含train320和val80。不能把整个文件夹都当成验证集；必须按 `splits_final.json[0]['val']` 选80例。现有val清单与该集合一致，train/val/test互不重叠。val预测目录有80个NIfTI，test预测目录有100个。

模态后缀为 `0000=T1,0001=T1ce,0002=T2,0003=FLAIR`。内部标签为 `0=BG,1=ED,2=NCR,3=ET`；NCR是坏死/非增强核心合并目标，不是单独的纯NET。区域定义为WT={1,2,3}、TC={2,3}、ET={3}。

## 2. 现有 val 与 test 的 checkpoint 来源不完全相同

现有 `validation_15m/manifest.json` 的信息是：

- `protocol=controlled_preprocessed`；
- `provenance.stage_epoch=299`；
- 没有保存checkpoint文件名与权重SHA。

现有 `test100_15_modalities/manifest.json` 明确记录：

- `protocol=available_files`；
- `checkpoint_best.pth`；
- SHA256：`9d2c28bfdca458e3ab6e619f25c1ccfb27465ea1d073320333abab12fad5810c`。

双方均记录TTA开启、mirror_axes=[0,1,2]、tile_step=0.5。但不能据此把已有val预测称为已经核实来自best权重。

快速可行性试验可以复用现有val预测，逐例以它自身作为0提示基线；这不需要重训或补概率。若要让val选择协议和最终test使用严格相同的自动分割checkpoint及raw输入预处理流程，建议先按下一节补跑**best的val80全模态预测**，只跑mask15，不需再跑15组合。

## 3. 可选：用原训练环境补 best 的 val80 全模态预测

这是用户自行执行的预测命令；本次没有执行。它复用原LegacyV2环境，不要在新的nnInteractive环境里加载原训练树。

```bash
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
LEGACY_MODEL=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres
BEST_VAL_OUT=/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/legacy_best_val80_mask15
CUDA_VISIBLE_DEVICES=2 /database2/chujingyi_env/lightmunet/bin/python \
  scripts/brats2021_audit_v2/evaluate_generalist_15_modalities.py \
  --dataset 137 --trainer nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300 \
  --model-folder "$LEGACY_MODEL" --fold 0 --split val \
  --checkpoint checkpoint_best.pth --masks 15 \
  --manifest /data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021/manifests/val80_full.json \
  --gt /data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTr \
  --output "$BEST_VAL_OUT" --device cuda
```

完成后的预测目录为：

```text
/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/legacy_best_val80_mask15/predictions/mask_15
```

没有加入`--disable-tta`，保留原TTA；没有加入`--save-probabilities`，因为nnInteractive初始mask接口只需二值归属。硬标签常数不等于恢复概率，后续训练概率纠错器需另外导出真实概率。

## 4. 后续批量评估应保存的来源信息

1. split文件路径、SHA及明确80个病例ID；检查与train320/test100不交叉。
2. 初始预测NIfTI、MRI、GT的路径及几何一致性。
3. 初始预测评价manifest及checkpoint出处；没有SHA时明确记为未知，不推断成best。
4. 固定选择的纠错影像通道；Legacy的初始mask来自四模态，但nnInteractive每次只读一个选定MRI通道。
5. 点与框使用不同输出目录，各从相同初始预测重新开始；不能把点纠错结果作为框试验初始状态。
6. 0、1、3、5预算均计算同一评价队列，已提前停止的病例保留最后状态；实际操作数和工具调用数另报。

机器可读清单与文件头核查结果见同目录 `data_inventory.json`。后续运行脚本应在推理前重新检查文件与几何，不能把历史清单当作永远有效。
