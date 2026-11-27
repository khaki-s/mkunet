# 旧代码保留、入口整理与实验可复现性

日期：2026-10-20（北京时间）。范围：`/data02/chujingyi/nnUNet` 与 Dataset137 已有结果；仅复制源码、读取结果元数据，不移动或删除训练结果、checkpoint、患者数据。

## 1. 结论：现在不能删除 `utilities/brats2021_audit`

这个目录仍是有效的运行依赖，并非整个被 V2 替代的废弃目录。删除后至少会中断：

| 当前入口 | 仍依赖的旧实现 | 影响 |
|---|---|---|
| `nnUNetTrainer_BraTSAudit200.py:2` | `brats2021_audit.trainer.BraTSAuditTrainer300` | Baseline300、ExclusiveLoss300 等公共 trainer 无法导入 |
| 同一注册文件 `:62` | `brats2021_audit.semantic_trainer.BraTSSemanticMoETrainer300` | SemanticMoELoss300 与 Uniform 对照无法导入 |
| `nnUNetTrainer_BraTSModalityAgent300.py:2` | `brats2021_audit.agent_trainer.BraTSModalityAgentTrainer300` | ModDrop、SemanticMissing、Agent V1 公共 trainer 无法导入 |
| `scripts/brats2021_audit/evaluate_15_modalities.py:11–13` | 旧 evaluator / predictor / mask utilities | 用户当前的 test100×15 命令失效 |
| `scripts/brats2021_audit_v2/evaluate_15_modalities.py:11–13` | **同样仍导入旧包** | 文件夹名字是 V2，不代表实现全部来自 V2 |
| 两套 `predict_missing_modalities.py`、两套 `plot_agent_contributions.py` | 旧 predictor / evaluator / mask utilities | 历史推理、绘图入口失效 |
| `brats2021_audit_v2/preflight.py:19–23` | 旧 blocks / network / sampling | 部分 V2 预检查也仍需要旧包 |

完整 AST 导入证据保存在 [legacy_imports.json](retention/legacy_imports.json)，包括具体文件、行号和导入模块；共识别 24 条显式旧包导入，其中 21 条位于旧包外。

另外，nnU-Net 推理不是“只有权重文件就够了”。`nnunetv2/inference/predict_from_raw_data.py` 从 checkpoint 读取 `trainer_name`，再通过公共注册寻找类、调用其 `build_network_architecture`，最后加载 state dict。保留 checkpoint 而删除其注册类或依赖实现，不能保证重新推理和复现实验。

## 2. 既有实验应保留的结构

新方法应继续使用新包和新公共 trainer 名称，旧类不改名、不批量替换导入路径。

| 实验族 | 公共类举例 | 实际实现位置 | 保留用途 |
|---|---|---|---|
| 基础 UNet / ExclusiveLoss | `BraTSAuditBaseline300`、`BraTSExclusiveLoss300`（类名前均有 `nnUNetTrainer_`） | 旧 `brats2021_audit/{trainer,network,blocks}.py` | 完整模态基线、损失消融 |
| SemanticMoE | `BraTSSemanticMoELoss300` | 旧 `brats2021_audit/semantic_*.py` | 四模态语义专家历史对照 |
| ModDrop / SemanticMissing / Agent V1 | `BraTSModDrop300`、`BraTSModDropLoss300`、`BraTSSemanticMissing300`、`BraTSAgentCommLoss300` | 旧 `brats2021_audit/agent_*.py` | 缺失模态训练及旧通信对照 |
| 四专家 V2 | `BraTSAgentLocalV2Loss300`、`BraTSAgentCommV2Loss300` | `brats2021_audit_v2/agent_v2/`，同时依赖 V2 `agent_v1/`、`baseline/` 等 | Local/Comm 控制实验 |
| 五专家 V2 | `BraTSAgentGeneralistLegacyLocalV2Loss300`、`BraTSAgentGeneralistLegacyV2Loss300` | `brats2021_audit_v2/agent_v2/generalist/` 及其继承链 | 当前已经跑出的五专家 Local/Comm |
| 本轮新增特征注入 | 新类名，见本轮主文档 | 独立新增实现 | 与上述五专家精确对照 |
| 本轮交互修正 | 独立修正器与会话接口 | 独立新增实现 | 固定自动模型后研究提示修正 |

注意：V2 根目录一些扁平模块是兼容导入层。它们文件很小，不表示可以删除。历史脚本、公共类名、导入路径都是复现接口的一部分。

已有结果与注册类的逐项对应见 [models_and_outputs.csv](retention/models_and_outputs.csv)，注册类定义、继承和 class options 见 [public_trainer_registry.json](retention/public_trainer_registry.json)。本轮扫描到了 13 个 BraTS 实验结果目录，全部保留。

### 200 轮历史类的额外缺口

当前结果目录仍有 `BraTSExclusiveLoss200`、`BraTSHard200`、`BraTSModGateLoss200`，而现有工作树中的同名公共类已经不在注册文件中。这是本次清理前就存在的历史命名缺口。

已找到并保留证据：

- [原 200 轮注册备份](/data02/chujingyi/brats_dataset_audit/moe_loss_code_20260917/nnUNetTrainer_BraTSAudit200.py.before) 中含这三个类。
- [原 200 轮 trainer](/data02/chujingyi/brats_dataset_audit/gateloss_followup_20260916/trainer_before_diagnostics.py) 的 SHA256 与这些结果的 `audit_experiment.json` 中 `trainer.py` 指纹完全相同。
- 本轮复制了可核实的源码与指纹至 [historical_200_evidence](retention/historical_200_evidence/hash_matches.json)。其中未匹配的文件明确标记，不能把部分源码恢复称为完整训练环境恢复。

本轮没有将这些历史类随意 alias 到 300 轮类；那会让名字与训练预算不一致。历史结果、备份与日志都继续保留，后续如果需要重跑 200 轮实验，应在独立历史源码环境恢复并核对完整指纹。

## 3. 本轮真正修复的整理问题

`scripts/brats2021_audit_v2/compare_test100_agent_runs.py` 原先导入：

```python
from nnunetv2.utilities.brats2021_audit.evaluation.comparison import main
```

旧包下没有 `evaluation/comparison.py`，实际实现位于 V2。本轮改为：

```python
from nnunetv2.utilities.brats2021_audit_v2.evaluation.comparison import main
```

它是只读结果比较入口的路径修复，不改变任何训练、预测、Dice 或 HD95 计算。使用原环境运行 `--help` 验证成功，同时直接导入 `main` 和 `load_run` 成功；新旧源码比较确认只改了这一条 import。证据见 [compare_entry_verification.json](retention/compare_entry_verification.json)。没有因此启动正式评估。

其余旧评估入口本轮不批量迁移。上一次五专家兼容修复所在的旧 `agent_evaluate.py` 继续保留。旧评估目录的 manifest 与 source fingerprint 必须保持真实性，不能为了续跑去修改 manifest 或关闭检查。

## 4. 源码快照与版本边界

本轮已复制一份新增架构之前的现有源码：

```text
retention/
  source_before_upgrade/          # 原 nnunetv2 源码与 audit 两套脚本；复制，不是移动
  source_sha256.json              # 每文件 SHA256
  snapshot_metadata.json          # 原仓库 commit、范围、文件数与字节数
  saved_training_hashes/          # 已有 V2 结果记录的训练期源码指纹
  saved_training_hash_comparison.json
  historical_200_evidence/
```

快照包含 **366 个文件、2,059,342 字节**，排除本轮新增的 `feature_injection`、`interactive` 包及新 trainer 注册文件，包含旧类依赖的共享 nnU-Net 源码。没有复制 checkpoint、图像或标签。复制过程逐文件验证目标 SHA256。

**这份快照记录的是 2026-10-20 开始改造时的工作树，不自动等同于每个历史实验训练时的代码。** 四专家训练早于五专家包加入；期间也有 epoch 汇总与评估 bug 修复。逐项差异以 [saved_training_hash_comparison.json](retention/saved_training_hash_comparison.json) 为准。

本次核对的实际结果：

| 已跑模型 | 训练期记录文件与快照逐项一致 | 额外模块 |
|---|---:|---|
| GeneralistLegacyLocalV2（五专家 Local） | **64/64** | 无额外 V2 Python 模块 |
| GeneralistLegacyV2（五专家 Comm） | **64/64** | 无额外 V2 Python 模块 |
| AgentLocalV2（四专家 Local） | 49/57 | 另有训练之后加入的 6 个 Generalist 模块 |
| AgentCommV2（四专家 Comm） | 49/57 | 同上 |

因此，两份当前五专家模型保存的 V2 源码指纹及注册文件与本次快照完全对应；四专家旧合同则不能声称完全恢复。对四专家的 8 项变化，报告逐项列出保存/当前散列，保留后续历史定位依据。

V2 trainer 当前会对 `brats2021_audit_v2/**/*.py` 整包计算指纹。因此即使只是增加独立新模块，也可能改变旧类续训 `--c` 的实现合同。需要续训历史实验时，应在符合保存合同的独立源码环境操作；不能删除 checkpoint 合同、伪造散列或无条件放行。已完成模型的重新推理与严格续训是不同流程，不能混为一谈。

源码快照不是完整的软件环境快照；Python、PyTorch、CUDA、第三方依赖仍应采用原环境，并保留各实验保存的版本信息。

## 5. 清理策略及导航

本轮没有删除任何旧架构文件、旧 trainer、已跑实验目录或备份。已完成的是：

1. 将“当前新开发”和“历史消融保留”在新文档中明确区分。
2. 建立可查的导入依赖、公开类和结果目录索引。
3. 复制带散列的源码快照，保留已有运行代码。
4. 修复一个确实失效的 V2 结果比较入口。

今后若要物理移走旧包，必须先把所有依赖入口、checkpoint 类查找及正式推理回归验证全部完成，再在独立环境迁移。当前没有必要为了缩短文件列表承担这一迁移成本。新代码单独建包、新实验单独命名，已能实现架构清晰与消融保留。
