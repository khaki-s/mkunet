# val80：GT 模拟点／框纠正 ED、ET、NCR 的可执行实验

**最新执行入口：用户已配置 `/database2/chujingyi_env/nninteractive`，不需要重复创建环境。按 [逐条执行命令_不使用sh_20261105.txt](逐条执行命令_不使用sh_20261105.txt) 逐条复制命令；解释见 [逐条执行教程_20261105.md](逐条执行教程_20261105.md)。下文的 `.sh` 是此前交付的可选封装，不再作为默认操作方式。**

**当前不是 val80 训练。320 train／80 val／100 test 保持原划分；0/1/3/5 是提示次数，不是 epoch。80×4=320 条评价轨迹也不是原 train320 病例。若要训练交互模型，应使用 train320 更新参数、val80 验证，另走训练路线。**

日期：2026-11-05。**本版不使用 Qwen，不训练模型，不更新五专家或 nnInteractive 的权重。**

你自行执行完整实验。本轮已按授权完成实际权重 GPU 检查及原 val80 中两个固定病例的点／框推理；没有启动完整 val80/test100，没有训练、安装或下载。旧协议出现明显退步，已修复提示顺序并新增局部保护候选协议。请优先阅读 [为什么提示后下降与修复方案_20261105.md](为什么提示后下降与修复方案_20261105.md) 和新版逐条命令中“候选V2”部分，先做 pilot。

**后续更新：80例初始预测汇总和 `manifests/val80.json` 均已完成；当前总脚本已删除自动导出/等待，直接复用这些输入。新增 `--kind point_box` 或总脚本 `--with-point-box`，作为独立的每轮一框一点实验。** 详见 [点框共同输入与三种实验](点框共同输入与三种实验_20261105.md)。下文旧分步 shell 记录保留作历史说明，当前执行以新版命令文本及 `run_val80_all.sh` 为准。

## 1. 这次实验回答什么

以 `nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300` 的全模态自动预测作为第 0 步，用已有 nnInteractive 权重和有限点／框提示做局部修正，检查是否能稳定改善分割。

```text
固定的五专家自动预测 + 选定的原始 MRI
                  ↓
当前预测与 GT 比较 → 模拟一个有限的点或框
                  ↓
nnInteractive 接收 MRI、当前目标区域 mask、点或框
                  ↓
局部区域修正 + WT/TC/ET 层级约束 → 新的多类预测
                  ↓
重新计算当前错误，选择下一次提示，最多 5 次
```

**GT 不会作为图像、密集错误图或完整真值 mask 输入 nnInteractive，也不会直接复制 GT 到预测。** GT 只用于生成有限的提示和计算指标。这属于 **GT-oracle 模拟交互评价**，不能写成无提示自动分割的成绩。

先在 val80 选择协议和观察可行性；固定协议后再执行 test100。本阶段不需要 train320，因为没有训练任何参数。如果后续要微调纠错器，才使用 train320 生成交互训练样本，val80 调参，test100 保持最终评价用途。

## 2. 实验条件与预算

每种提示类型都跑以下 4 个独立条件，**每个条件重新从同一个原始预测开始**：

| `target` | 模拟器关注的错误 | 如何停止 |
|---|---|---|
| `ED` | ED 的 FN/FP | 当前 ED 无错误 |
| `ET` | ET 的 FN/FP | 当前 ET 无错误 |
| `NCR` | NCR 的 FN/FP | 当前 NCR 无错误 |
| `joint` | ED、ET、NCR 全部候选错误 | 三类均无错误 |

报告预算为 **0、1、3、5**。`joint` 的 5 次是三类合计 5 次，不是每类 5 次，也不是一轮默默运行三个提示。联合模式优先处理当前最大的错误连通域，可能将较多预算分配给 ED；三个单类条件可分别观察 ET/NCR 是否具有可修正性。

一次新提示只触发一次 nnInteractive 预测。重放历史提示不额外算一次新人工操作，但记录实际工具调用。所有预算来自同一条顺序轨迹：先第 1 次，再第 2、3 次，再第 4、5 次，不能按 GT 挑最好的一轮作为结果。

每步用**最新预测**重新找当前 FN/FP 最大的 6 连通域，在内部距离最大的体素处选点；并列时用病例、类别、步数绑定的固定种子。没有错误就提前停止，剩余预算沿用最后结果，仍保留该病例参与统计。不会用 GT 检查退步后偷偷回滚。

点、框分别输出两个独立实验。框使用一个原生体素轴 `axis=2` 的 **2D 切片矩形**，不是整个三维 GT 包围盒；不同时发送隐藏的点。GT 参与框的定位和边界生成，框包含的信息比单点更多，不能将相同数字预算视为同等标注信息量。

## 3. ED、NCR 如何接入只输出二值区域的 nnInteractive

你的内部标签：`0=BG, 1=ED, 2=NCR, 3=ET`；NCR 是坏死／非增强核心合并标签。

| 原预测 → 模拟器提供的正确类别 | 实际发送给二值模型的提示 | 主要作用 |
|---|---|---|
| BG → ED | WT 正点 | 补肿瘤外层 |
| ED → NCR | TC 正点 | 将水肿中的核心漏分补回 |
| NCR → ED | TC 负点 | 去掉多分核心，保留 WT |
| NCR → ET | ET 正点 | 补增强肿瘤 |
| ET → NCR | ET 负点 | 去掉增强区域，保留核心 |
| ET → ED | TC 负点 | 去掉多分的核心及其 ET 子区域 |
| 任意肿瘤 → BG | WT 负点 | 去掉背景中的假阳性 |

这是**类别改判驱动的层级区域提示协议**，并非 nnInteractive 天然有 ED/NCR 三类头。模拟器知道选中位置的 GT 类别，再转换为一个 WT/TC/ET 正负提示；这比没有类别去向信息的任意“ED 负点”更明确，论文报告中要写清楚。

修正器只看选定的一个 MRI 通道。第一版固定 **T1ce**，三个目标共用同一通道，便于先建立简单的基线。初始自动分割仍来自完整四模态五专家模型。不能声称 nnInteractive 同时融合了四种 MRI；如果 val80 表明 ED 更适合 FLAIR，可再建立一个新的验证协议，而不是测试集上临时换通道。

点提示开启已有的显式点约束，并维持 `ET ⊆ TC ⊆ WT`。结果记录同时保存约束前、后的点满足率，因此点击处满足约束不能单独证明神经网络泛化改善。框只作定位提示，不把框内体素一律当成某类真值。负框会保守缩小到不包含对应目标区域的 GT 阳性体素，可能退化成窄框；记录保存框面积和是否退化。

## 4. 环境与本地权重

原始自动预测继续使用：

```text
/database2/chujingyi_env/lightmunet/bin/python
```

nnInteractive 使用独立环境，避免它需要的官方 nnUNet 与你的旧训练代码冲突。已有可用的 `brats_prompt_demo` 环境时，可以直接复用，不需再次安装：

```bash
export BRATS_NNI_PYTHON=/data02/chujingyi/envs/brats_prompt_demo/bin/python
```

如果还没有可用环境，执行一次：

```bash
cd /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105
bash setup_nninteractive_env.sh
export BRATS_NNI_PYTHON=/database2/chujingyi_env/nninteractive/bin/python
```

脚本创建 Python 3.11、PyTorch 2.7.1/cu118、nnInteractive 2.6.0 的环境，安装其官方依赖；没有 Qwen、Transformers 或 LLM 权重要求。不要在这个环境执行旧仓库的 `pip install -e /data02/chujingyi/nnUNet`。完整包版本会写入 `installed_environment.txt`，val/test 运行时也会核对关键版本。

本地权重使用已下载目录：

```text
/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0/
├── dataset.json
├── plans.json
└── fold_0/checkpoint_final.pth
```

`nnInteractive==2.6.0` 是软件版本，`nnInteractive_v1.0` 是已有模型目录名，不是要求重新下载一个 2.6 权重。若你的实际目录变化，修改 `protocol.json` 的 `model_folder`，并在正式 val80 之前确定好。

## 5. 按顺序执行：先 val80 的点实验

### 5.1 设置 GPU

```bash
cd /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105
export BRATS_GPU=3
export BRATS_NNI_PYTHON=/database2/chujingyi_env/nninteractive/bin/python
```

这里物理 GPU 2 在程序中映射为 `cuda:0`。如果复用旧 demo 环境，替换上面的 Python 路径即可。以下命令应在同一个 shell 中执行，以保留环境变量。

### 5.2 用 best 权重补 val80 自动初始预测

```bash
bash 00_export_best_val80.sh
```

这是**推理，不是重新训练**。只跑全模态 `mask_15`，不重新跑 15 个缺失组合，也不需要保存概率图。nnInteractive 官方接口允许以当前硬 mask 初始化；本实现由硬标签构造 ±4.59512 的内部状态，这不是恢复了原模型的校准概率。

为什么需要这一步：现有 `validation_15m` 只记录末轮 `stage_epoch=299`，没有保存 checkpoint 文件名和 SHA；现有 test100 明确来自 `checkpoint_best.pth`。正式比较采用同一个 best 权重、同样 raw 输入预处理和 TTA。来源核查见 [DATA_INVENTORY.md](DATA_INVENTORY.md)。

新输出：`legacy_best_val80_mask15/predictions/mask_15/病例.nii.gz`。已有自动分割结果和模型文件不会被覆盖。

### 5.3 检查环境、准备 val80 清单

```bash
bash 01_prepare_val80.sh
```

这一步检查 nnInteractive 官方接口、GPU、权重文件；按 `splits_final.json[0]['val']` 严格选择 80 例，校验预测来源并计算影像、GT、预测的 SHA256。读取文件并计算 SHA 需要一定时间。整个 `labelsTr` 有 400 例，脚本不会把 train320 混入 val80。

生成 `manifests/val80.json`。每次推理读取病例时再次核对哈希和 MRI／GT／预测几何；不偷偷重采样不匹配的 GT。

### 5.4 先跑 2 例，检查接口和显存

```bash
bash 02_pilot_points.sh
```

该检查只用排序后的前 2 个 val 病例，运行四个独立目标条件。结果在 `runs/pilot2_points/`；标记为 pilot，不能拿它冻结 test 协议，也不能作为 val80 的平均提升报告。

先检查：

- `run.json` 的 `status` 是否为 `complete`；
- `summary.json` 中是否有 failed/missing；
- `predictions/joint/budget_0/` 与 `budget_5/` 的可视化是否符合预期；
- `records/joint/病例.json` 的提示坐标、类别变换、ROI 和实际操作数。

### 5.5 正式 val80 点实验

```bash
bash 03_val80_points.sh
```

输出：`runs/val80_points/`。80 例 × 4 个目标条件，共 320 条轨迹；每条最多 5 个新提示。模型在进程内加载一次并复用；每条轨迹重新初始化当前 mask，不串接前一个目标的修正结果。

## 6. 点实验完成后，单独跑框

```bash
bash 04_val80_boxes.sh
```

输出：`runs/val80_boxes/`。从同一批原始五专家预测重新开始，绝不读取 `val80_points` 的修正预测。框预算与点预算分开统计；框的 `anchor` 仅为模拟器来源记录，不是发给模型的隐藏点击。

之前同目标、完全位于当前 ROI 内的框会原样重放；跨 ROI 的旧框不截断重放。旧预测本身保留在当前 mask 中。每次新框仅运行一次模型预测。

## 7. 结果看哪些文件

每个 run 的结构：

```text
run.json                         # split、病例、配置、权重/代码/输入来源、运行状态
summary.json                     # coverage + 汇总指标 + 耗时
region_summary.csv               # 4目标 × 4预算 × 5区域
timing_summary.csv               # 实际操作数、耗时、WT/TC退步
per_case_metrics.csv             # 每个病例/目标/预算/区域的配对变化
records/ED/病例.json              # 每次提示与类别转换、逐轮指标
records/ET/病例.json
records/NCR/病例.json
records/joint/病例.json
predictions/joint/budget_0/病例.nii.gz
predictions/joint/budget_1/病例.nii.gz
predictions/joint/budget_3/病例.nii.gz
predictions/joint/budget_5/病例.nii.gz
...其他目标同样保存
```

重点读取 `target=joint` 的 ED/ET/NCR 改善及 WT/TC 变化，再用单类条件分析错误原因。

`region_summary.csv` 重要字段：

| 字段 | 意义 |
|---|---|
| `dice_mean` | 当前预算的有效病例平均 Dice，0～1 |
| `mean_delta_pp` | 同一批可配对病例相对 0 提示的平均变化，单位百分点 |
| `paired_n` | 同时有基线与当前有效 Dice 的病例数 |
| `improved_fraction` / `degraded_fraction` | 改善／退步病例比例，0～1 |
| `gt_positive_*` | 固定 GT 阳性病例子集的配对指标 |
| `gt_empty_fp_*` | GT 空区域病例的假阳性变化 |
| `n_expected`, `n_complete`, `n_failed`, `n_missing` | 不能忽略的评价覆盖率 |

`timing_summary.csv` 包含 `WT_retreat_fraction`、`TC_retreat_fraction`、`WT_or_TC_retreat_fraction`，以及累计时延的 mean/median/p95。`cumulative_inference_seconds` 包括修正模型调用和 session 合并；`cumulative_selection_seconds` 是 GT 模拟器选提示；`cumulative_interaction_seconds` 是这一轮的选提示+修正流程，**不是人类真实标注时间**。模型加载时间单独记录，病例磁盘读取与结果保存不算进提示推理时延。

默认以绝对 Dice 差 `1e-6` 区分改善/不变/退步；这是数值统计阈值，不代表临床显著差异。不要只看平均 Dice：平均升高但很多病例退步，也不能称为稳定。

**空区域的统计**：GT 与预测同时为空时 Dice 为 `null`，不强行写成 1 或 0；固定 GT 阳性病例单独报告。对于 GT 空的 NCR/ET，要看 FP 体积是否增加／消失。否则分母变化可能使均值产生误导。

建议汇报表按以下格式从 CSV 填入：

| 提示类型/条件 | 预算 | ED Dice/Δpp | ET Dice/Δpp | NCR Dice/Δpp | WT退步率 | TC退步率 | 改善/退步比例 | 实际提示数 | 秒/例 |
|---|---:|---|---|---|---|---|---|---|---|
| point/joint | 0/1/3/5 | 实际结果 | 实际结果 | 实际结果 | 实际结果 | 实际结果 | 分区域报告 | 实际结果 | 实际结果 |
| box/joint | 0/1/3/5 | 单独报告 | 单独报告 | 单独报告 | 单独报告 | 单独报告 | 分区域报告 | 实际结果 | 实际结果 |

## 8. val80 固定协议后，才执行 test100

先查看完整 val80 的结果，决定是否保留当前配置。若需要改 MRI 通道或 ROI，只在 val80 新建实验，使用新的输出目录，不覆盖已有 run。不要看 test100 结果再反复挑设置。

冻结点协议，再跑 test100 点实验：

```bash
bash 05_freeze_protocol.sh point
bash 06_test100.sh point
```

框单独冻结与测试：

```bash
bash 05_freeze_protocol.sh box
bash 06_test100.sh box
```

`freeze` 要求完整 val80、4 个目标条件全部完成、初始 checkpoint 来源明确；pilot 或缺失病例不能冻结。锁保存初始模型 SHA、预测设置、nnInteractive 权重 SHA、代码版本和协议。test 使用现有的 `test100_15_modalities/predictions/mask_15`；如果它与新 val 初始 checkpoint 或推理设置不一致，程序会拒绝，不能默默混用。

**test100 的 GT 可用于这里预先固定的模拟点击与最终打分，但不能用于模型训练、选超参数、逐例选择最好方案。** 报告应命名为“固定协议下 GT 模拟点／框交互结果”。真正没有 GT 的应用场景，由人工提供位置与类别提示。

这次脚本只评估全模态初始预测。它没有宣称覆盖 test100×15 缺失模态的交互性能；如果后续扩展，必须同时明确纠错阶段哪些 MRI 可用，不能给缺失模态模型额外提供隐藏模态。

## 9. 恢复、直接命令与排错

编号脚本已经加 `--resume`。中断后重复相同脚本：成功的病例/目标跳过，失败或未完成的轨迹从原始预测重跑。每个条件完成后保存 JSON，每个病例完成后更新统计。程序退出失败会将 run 标记为 incomplete，不把剩余子集伪装成完整 val80。

配置、模型、源文件或代码变化会拒绝混合续跑。需要新建目录，不能修改 `run.json` 绕过检查。不同进程不要同时写同一个输出目录。

等价的直接点实验命令（不依赖 shell 函数）：

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3 \
  /database2/chujingyi_env/nninteractive/bin/python \
  /data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/evaluate_regions.py run \
  --manifest /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/manifests/val80.json \
  --protocol /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/protocol.json \
  --kind point --device cuda:0 --resume --save-predictions budgets \
  --output /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/runs/val80_points
```

仅重建汇总、不加载模型：

```bash
env PYTHONPATH= PYTHONNOUSERSITE=1 \
  /database2/chujingyi_env/nninteractive/bin/python \
  /data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/evaluate_regions.py summarize \
  --run /data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105/runs/val80_points
```

后台运行示例（先完成环境和清单）：

```bash
mkdir -p logs
nohup bash 03_val80_points.sh > logs/val80_points.log 2>&1 &
```

故障检查：

- `No module named nnInteractive`：确认 `BRATS_NNI_PYTHON` 指向独立环境。
- 导入 legacy nnunetv2：不要在纠错环境安装旧仓库 editable 包；编号脚本已清空 PYTHONPATH，但无法修复已安装的错误包。
- 缺 `checkpoint_final.pth`：检查 `protocol.json/model_folder`，不是去下载 Qwen。
- CUDA OOM：先确认 GPU 空闲，用 2 例 pilot 排查；若改变 ROI，使用新输出并重新跑完整 val80 后再冻结。
- `Resume identity mismatch`：保持已运行协议不变，或新开实验目录；不要混合两种设置。
- `GT/MRI geometry` 错误：核对是否为同一 raw 病例与内部标签格式，不能直接把另一空间的 mask 当提示。

## 10. 代码文件

- `nnunetv2/utilities/brats2021_audit_v2/interactive/prompt_sampling.py`：当前错误驱动的点／框模拟器。
- `.../interaction_metrics.py`：配对统计、空区域与失败覆盖率。
- `.../evaluation_manifest.py`：split、输入来源、模型与代码哈希、协议锁。
- `.../evaluation.py`：多轮轨迹、预算快照、批量恢复、结果导出。
- `.../backends.py`：调用现有官方 nnInteractive 类；新增可选历史框重放，旧 demo 默认行为保留。
- `scripts/brats2021_audit_v2/interactive/evaluate_regions.py`：命令行入口及官方依赖隔离。

模型结构、训练类、旧消融权重和原始预测未修改。验证范围见 [VERIFICATION.md](VERIFICATION.md)；代码测试通过不等于已经证实 val80 的 Dice 提升，真实效果由上述实验产生。
