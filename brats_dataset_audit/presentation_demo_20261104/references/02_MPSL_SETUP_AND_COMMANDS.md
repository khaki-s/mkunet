# MPSL／SAM＋CLIP：可执行准备流程与适配边界

日期：2026-11-04。下面命令用于**隔离环境中的作者源码准备、实际预训练 CLIP 加载检查和三阶段训练入口**。已验证 helper 的静态审查与补丁逻辑；没有执行下载、外部模型 GPU 前向或三阶段训练。完整 MPSL 不等于下载一个 SAM checkpoint；还需要阶段1、TPP和PSM训练权重。最快的 BraTS 演示优先使用本次主目录 nnInteractive＋Qwen demo。

## 1. 新环境和源码

MPSL 旧环境与当前 Qwen／nnInteractive 依赖跨度较大，单独建环境更便于复现。作者 environment.yml 含旧 CPU torch mutex 等不便直接迁移的配置；以下是根据源码 import 准备的兼容候选环境，仍须在本机 GPU 驱动上检查，不能声称已完成训练复现。

```bash
conda create -n mpsl_demo python=3.10 -y
conda activate mpsl_demo
python -m pip install --upgrade pip
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 scipy==1.12.0 scikit-image==0.22.0 \
  monai==1.3.2 transformers==4.39.3 huggingface_hub==0.24.7 \
  timm==0.9.12 einops==0.6.1 opencv-python-headless==4.9.0.80 \
  tensorboardX==2.6.2.2 tensorboard scikit-learn matplotlib seaborn pillow tqdm python-dateutil

mkdir -p /data02/chujingyi/external
git clone https://github.com/kmu-ee-ailab/mpsl-vessel-seg.git \
  /data02/chujingyi/external/mpsl-vessel-seg
cd /data02/chujingyi/external/mpsl-vessel-seg
git checkout 463bff759a8065093317a584d6384d518bef7f39
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

若该环境已存在，不要重复覆盖，先 `conda activate mpsl_demo`。若目录已克隆，进入原目录核对 `git status`，不要重复 clone。torch CUDA 12.1 wheel 需要兼容的宿主 NVIDIA 驱动；驱动不兼容时按官方 PyTorch 安装矩阵选择版本，而不是修改 nnUNet 原环境。

## 2. 需要哪些权重

| 文件／目录 | 用途 | 是否就是完整MPSL |
|---|---|---|
| `sam_vit_l_0b3195.pth` | 原SAM ViT-L编码器／prompt与decoder初始参数 | 否 |
| `sam_vit_l_maskdecoder.pth` | 原SAM decoder子字典，用于作者HQ decoder初始化 | 否；不是训练好的HQ／PSM |
| `clip-vit-base-patch32/` | tokenizer＋config＋真正的512维CLIP文本预训练参数 | 否 |
| 阶段1 checkpoint | 血管编辑／或适配后BraTS纠错能力 | 必须训练或取得匹配权重 |
| 阶段2 TPP checkpoint | 操作类别预测器 | 必须训练或取得匹配权重 |
| 阶段3 final checkpoint | HQ＋PSM＋TPP等完整模型状态 | 才能完整推理 |

作者README明确给出SAM及maskdecoder初始权重、预处理血管数据链接；本次未找到可确认的最终TPP＋PSM公开下载项。[作者下载页](https://github.com/kmu-ee-ailab/mpsl-vessel-seg#-dataset--pretrained-weights)

下载命令由你执行：

```bash
conda activate mpsl_demo
mkdir -p /data02/chujingyi/model/mpsl
curl -L --fail --output /data02/chujingyi/model/mpsl/sam_vit_l_0b3195.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth

huggingface-cli download openai/clip-vit-base-patch32 \
  --local-dir /data02/chujingyi/model/mpsl/clip-vit-base-patch32
```

CLIP从 [官方模型卡](https://huggingface.co/openai/clip-vit-base-patch32) 下载完整目录；只有 tokenizer.json、vocab.json 或 config.json 不足以得到预训练权重。SAM权重来源是 [官方SAM仓库](https://github.com/facebookresearch/segment-anything#model-checkpoints)。

## 3. 先审查，再明示修复复制的作者库

helper 默认只读；运行：

```bash
python /data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/references/mpsl_source_helper.py \
  --repo /data02/chujingyi/external/mpsl-vessel-seg
```

从 SAM 提取作者所需的 mask decoder 初始权重，并检查 CLIP 确实能够加载：

```bash
python /data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/references/mpsl_source_helper.py \
  --repo /data02/chujingyi/external/mpsl-vessel-seg \
  --sam-checkpoint /data02/chujingyi/model/mpsl/sam_vit_l_0b3195.pth \
  --decoder-output /data02/chujingyi/model/mpsl/sam_vit_l_maskdecoder.pth \
  --clip-dir /data02/chujingyi/model/mpsl/clip-vit-base-patch32 \
  --preflight-weights
```

预期 CLIP 输出 `[2,512]` 且 finite=true；这仅证明文本编码器加载，不证明MPSL可分割脑肿瘤。输出文件已存在时 helper 拒绝覆盖，再次检查应去掉 `--decoder-output`。

若选择本次“明确使用预训练CLIP＋CLI控制轮数”的适配版本，执行一次：

```bash
python /data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/references/mpsl_source_helper.py \
  --repo /data02/chujingyi/external/mpsl-vessel-seg \
  --fix-cli-epochs --use-pretrained-clip
```

它只改 `train.py` 的轮数引用和 `text_encoder.py` 的CLIP加载，保存 `.before_demo_20261104` 备份、`demo_adaptation_20261104.json`。它不把全部源码改造成“已严格复现论文”：例如论文与代码阶段1冻结、TPP损失、学习率调度仍有差异，详见核查报告。对于已有最终checkpoint，须确认它内部CLIP权重来源，不能随意把训练时使用的文本编码器替换掉。

## 4. 作者血管数据上的三阶段命令

以下以作者公开 CHASE 预处理数据为例。必须先从作者下载页取得数据，目录至少包含：
`chase/train/{Image,Mask,Thick,Thin,Branching,disconn_thick,disconn_thin,res_pred}` 和训练阶段所用的对应val目录。`Test_CHASEDataset` 另读取 `val/inference_results_pp` 初始预测和 `val/optic` 视盘掩码；训练中的 `res_pred` 不能直接冒充评估目录。这不是将 BraTS NIfTI 直接放进该目录即可运行。

```bash
conda activate mpsl_demo
cd /data02/chujingyi/external/mpsl-vessel-seg
MPSL_DATA=/data02/chujingyi/data/mpsl/chase
MPSL_SAM=/data02/chujingyi/model/mpsl/sam_vit_l_0b3195.pth
MPSL_DEC=/data02/chujingyi/model/mpsl/sam_vit_l_maskdecoder.pth
MPSL_CLIP=/data02/chujingyi/model/mpsl/clip-vit-base-patch32

test -d "$MPSL_DATA/train/Image"
python train.py --train_stage train_backbone --encoder vit_l --model-type vit_l \
  --exp_name chase_stage1 --gpu_device 0 --epoch 100 --b 1 --lr 1e-5 \
  --image_size 1024 --out_size 256 --dataset chase --data_path "$MPSL_DATA" \
  --sam_ckpt "$MPSL_SAM" --decoder_path "$MPSL_DEC" --clip_ckpt "$MPSL_CLIP"
```

训练完成后，使用实际保存的路径赋值。下面 `read` 会要求输入文件路径，而非保留不可执行的占位符：

```bash
read -r -p '输入stage1 checkpoint绝对路径: ' MPSL_STAGE1
test -f "$MPSL_STAGE1"

python train.py --train_stage train_tpp --encoder vit_l --model-type vit_l \
  --exp_name chase_stage2 --gpu_device 0 --epoch 100 --b 1 --lr 1e-5 \
  --image_size 1024 --out_size 256 --dataset chase --data_path "$MPSL_DATA" \
  --sam_ckpt "$MPSL_SAM" --decoder_path "$MPSL_DEC" --clip_ckpt "$MPSL_CLIP" \
  --weights "$MPSL_STAGE1" --num_cls 5

read -r -p '输入stage2 TPP checkpoint绝对路径: ' MPSL_TPP
test -f "$MPSL_TPP"

python train.py --train_stage train_psm --encoder vit_l --model-type vit_l \
  --exp_name chase_stage3 --gpu_device 0 --epoch 100 --b 1 --lr 1e-5 \
  --image_size 1024 --out_size 256 --dataset chase --data_path "$MPSL_DATA" \
  --sam_ckpt "$MPSL_SAM" --decoder_path "$MPSL_DEC" --clip_ckpt "$MPSL_CLIP" \
  --weights "$MPSL_STAGE1" --tpp_weights "$MPSL_TPP" --num_cls 5 --num_clicks 10
```

作者 eval（有GT、模拟用户点击）：

```bash
read -r -p '输入stage3完整checkpoint绝对路径: ' MPSL_FINAL
test -f "$MPSL_FINAL"
python eval.py --eval --encoder vit_l --model-type vit_l --exp_name chase_eval \
  --gpu_device 0 --b 1 --image_size 1024 --out_size 256 \
  --dataset chase --data_path "$MPSL_DATA" --weights "$MPSL_FINAL" \
  --sam_ckpt "$MPSL_SAM" --decoder_path "$MPSL_DEC" --clip_ckpt "$MPSL_CLIP" \
  --num_cls 5 --num_clicks 10
```

这些命令只忠实连接已核查的CLI。它们未经本机完整训练验证；不得把尚未运行的阶段写成实验成功。原库 `--eval` 不是无GT交互界面。

## 5. 转成你的 BraTS 任务需要改什么

不能直接套用“变细／连通血管”合成器。最小适配为：train320得到LegacyV2初始预测，按病例划分构建ET切片／ROI，输入T1ce图像、当前ETmask、正负点和“补ET／去除ET”操作，GT为ET二值标签；val80选择模型；test100冻结评价。

这仍是二维适配，不能声称保留3D多模态能力；要原生3D先使用nnInteractive方案。当前MPSL repo没有本项目BraTS Dataset适配或训练好的BraTS TPP／PSM，本次没有伪造一个“下载SAM后立即获得MPSL纠错能力”的命令。

如果仅希望快速看效果，现成nnInteractive后端已能接收三维点／框；Qwen解析文本后生成结构化动作即可。MPSL路线应作为后续可训练文本条件纠错器的研究对照。

